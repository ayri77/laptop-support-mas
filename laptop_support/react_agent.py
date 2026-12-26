"""ReAct-цикл, спільний для агентів MAS: модель → guard → інструменти → знову модель.

Агенти відрізняються лише інструментами й системним промптом.
"""

import time
import warnings
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest

from guardrails import RUSSIAN_TEXT, WRONG_LANGUAGE, output_guardrail, tool_guardrail
from hitl import PROPOSED, RISKY_TOOLS, propose
from laptop_support.safety import STOP_REASONS, guard
from trajectory_logger import guard_step, record_step

# LangGraph радить не вказувати durability у графі без бази, але без нього падає — див. run_react_agent.
warnings.filterwarnings("ignore", message="`durability` has no effect")


class ReactState(MessagesState):
    """Внутрішній стан одного агента: своя переписка (messages) і дані для guard."""

    steps: int  # скільки разів уже питали модель
    started_at: float  # початок роботи агента, з time.monotonic()
    stop_reason: str | None  # чому зупинив guard: loop, timeout, step_limit; None — модель відповіла сама


def after_guard(state: ReactState) -> str:
    """Умовне ребро після guard: "tools" або END."""
    if state["stop_reason"]:
        return END
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


# Виконує виклик інструмента й повертає його результат. Її дає нам ToolNode.
Execute = Callable[[ToolCallRequest], Awaitable[ToolMessage]]


def make_access_check(agent_name: str) -> Callable[[ToolCallRequest, Execute], Awaitable[ToolMessage]]:
    """Перевірка прав агента. ToolNode викликає її замість кожного виклику інструмента."""

    async def check_access(request: ToolCallRequest, execute: Execute) -> ToolMessage:
        """Заборонено — відмовити моделі. Ризиково — запропонувати людині, якщо пояснення українською. Решту — виконати.

        Персональні дані у відповіді інструмента модель бачить уже мітками: чого не знає, того не видасть.
        """
        call = request.tool_call
        if not tool_guardrail(agent_name, call["name"]):
            reason = f"Використання інструмента {call['name']} для агента {agent_name} заборонено"
            record_step(guard_step(agent_name, reason))
            return ToolMessage(reason, name=call["name"], tool_call_id=call["id"], status="error")
        if call["name"] in RISKY_TOOLS:
            reason = call["args"].get("reason", "")
            if RUSSIAN_TEXT.search(reason):
                record_step(guard_step(agent_name, f"Пояснення не українською: {reason}"))
                return ToolMessage(WRONG_LANGUAGE, name=call["name"], tool_call_id=call["id"], status="error")
            propose(call)
            return ToolMessage(PROPOSED, name=call["name"], tool_call_id=call["id"])
        answer = await execute(request)
        text, found = output_guardrail(answer.text)
        if found:
            record_step(guard_step(agent_name, f"Приховано в даних: {', '.join(found)}"))
            return answer.model_copy(update={"content": text})
        else:
            return answer

    return check_access


def build_react_agent(
    llm: BaseChatModel, tools: list[BaseTool], system_prompt: str, agent_name: str
) -> CompiledStateGraph:
    """Зібрати цикл агента. Системний промпт іде лише в запит до моделі, у стан не потрапляє.

    agent_name — за ним перевіряються права на інструменти (TOOL_PERMISSIONS).
    """
    llm_with_tools = llm.bind_tools(tools)

    async def call_model(state: ReactState) -> dict:
        messages = [SystemMessage(system_prompt), *state["messages"]]
        return {"messages": [await llm_with_tools.ainvoke(messages)], "steps": state["steps"] + 1}

    builder = StateGraph(ReactState)
    builder.add_node("model", call_model)
    builder.add_node("guard", guard)
    builder.add_node("tools", ToolNode(tools, awrap_tool_call=make_access_check(agent_name)))
    builder.add_edge(START, "model")
    builder.add_edge("model", "guard")
    builder.add_conditional_edges("guard", after_guard, ["tools", END])
    builder.add_edge("tools", "model")
    # Кроки всередині циклу в базу не пишемо: після обриву агент починає своє завдання заново. Інакше він
    # продовжив би зі старим started_at, і після довгої перерви guard одразу зупинив би його через тайм-аут.
    return builder.compile(checkpointer=False, name="react")


async def run_react_agent(agent: CompiledStateGraph, task: str) -> str:
    """Запустити цикл на завданні й повернути підсумок: відповідь моделі або причину зупинки від guard."""
    final = await agent.ainvoke(
        {
            "messages": [HumanMessage(task)],
            "steps": 0,
            "started_at": time.monotonic(),
            "stop_reason": None,
        },
        # без цього великий граф передав би сюди свій режим "sync", а LangGraph падає на ньому в графі без бази
        durability="async",
    )
    if final["stop_reason"]:
        return STOP_REASONS[final["stop_reason"]]
    return final["messages"][-1].text

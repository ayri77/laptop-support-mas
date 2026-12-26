"""Мультиагентна система підтримки ноутбука: супервізор і чотири агенти в одному графі LangGraph.

Агенти не викликають один одного: кожен повертає керування супервізору, а той обирає наступного.
"""

import operator
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.prompts import load_mcp_prompt
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from mcp import ClientSession
from pydantic import BaseModel, Field

from guardrails import TOOL_PERMISSIONS, RateLimiter, clean_text, input_guardrail, output_guardrail
from hitl import undecided
from laptop_support import config
from laptop_support.optimizer import (
    Plan,
    ReplanDecision,
    build_optimizer,
    make_executor,
    make_planner,
    make_replanner,
    new_task,
    optimizer_summary,
)
from laptop_support.prompts import (
    DIAGNOSTICIAN_PROMPT,
    EXECUTOR_PROMPT,
    GENERAL_PROMPT,
    PLANNER_PROMPT,
    REPLANNER_PROMPT,
    RESEARCHER_PROMPT,
    SUPERVISOR_PROMPT,
    tools_menu,
)
from laptop_support.react_agent import build_react_agent, run_react_agent
from trajectory_logger import guard_step, logged


class MASState(TypedDict):
    """Спільний стан графа. Перелік полів задає завдання, pending_actions і decided_actions додано нами.

    Annotated з функцією означає: нове значення додається до старого. Без неї — замінює старе.
    """

    messages: Annotated[list[AnyMessage], add_messages]  # розмова з користувачем: питання й фінальні відповіді
    current_agent: str  # кого обрав супервізор
    results: list[str]  # підсумки агентів у цьому питанні: "агент: що з'ясував або зробив"
    step_count: int  # скільки агентів уже викликано в цьому питанні; ліміт перевіряє код
    completed: bool  # фінальну відповідь дано й перевірено
    plan: list[str]  # план оптимізатора (крок 2.4)
    current_step: int  # крок цього плану (2.4)
    trajectory: Annotated[list[dict], operator.add]  # журнал кроків усіх агентів (2.6)
    pending_approval: bool  # чекаємо на рішення людини про pending_actions
    pending_actions: list[dict]  # ризикові дії, які запропонував агент: виклики інструментів з name, args та id
    decided_actions: list[dict]  # дії, про які людина в цьому питанні вже вирішила: удруге не питаємо


class RouteDecision(BaseModel):
    """Рішення супервізора: хто працює далі або що роботу завершено."""

    action: Literal["diagnostician", "optimizer", "researcher", "general", "finish"] = Field(
        description=(
            "Хто працює далі. "
            "diagnostician: знайти причину проблеми за замірами та знімками ноутбука; "
            "optimizer: скласти план і вимкнути зайве в автозапуску; "
            "researcher: знайти пораду або пояснення в базі знань; "
            "general: привітання та питання не про ноутбук; "
            "finish: на питання вже є повна відповідь"
        )
    )
    reasoning: str = Field(description="Коротко, одним реченням: чому обрано саме цю дію")


def new_state(question: str) -> MASState:
    """Стан на початку нового питання: питання в messages, решта полів скинута."""
    return {
        "messages": [HumanMessage(question)],
        "current_agent": "",
        "results": [],
        "step_count": 0,
        "completed": False,
        "plan": [],
        "current_step": 0,
        "trajectory": [],
        "pending_approval": False,
        "pending_actions": [],
        "decided_actions": [],
    }


# ============================== Вхідна перевірка ==============================


def make_input_guard(limiter: RateLimiter):
    """Створити перший вузол графа. limiter один на весь граф: він пам'ятає запити всіх розмов."""

    async def input_guard(state: MASState, config: RunnableConfig) -> dict:
        """Перевірити частоту запитів і саме питання до будь-якого виклику моделі.

        Питання пропущено — замінити його очищеним. Відхилено — одразу дати відмову як відповідь.
        config тут — налаштування запуску від LangGraph (їх створює thread), а не наш модуль config.
        """
        session_id = config["configurable"].get("thread_id")
        question = state["messages"][-1]
        # спершу частота: атаки теж рахуються, інакше слова для обходу можна було б підбирати без кінця
        passed, text = limiter.check(session_id)
        if passed:
            passed, text = input_guardrail(question.text)
        # тепер text — або очищене питання, або текст відмови від тієї перевірки, яка не пропустила
        if not passed:
            return {
                "messages": [AIMessage(text)],
                "completed": True,
                "trajectory": [guard_step("input_guard", text)],
            }
        # той самий id: add_messages замінить питання, а не додасть друге
        return {"messages": [HumanMessage(text, id=question.id)]}

    return input_guard


def after_input_guard(state: MASState) -> str:
    """Умовне ребро після перевірки: END, якщо відмову вже дано, інакше supervisor."""
    return END if state["completed"] else "supervisor"


# ============================== Супервізор ==============================

# Хто саме вирішує: модель (make_decide), а в тестах — готові рішення.
Decide = Callable[[MASState], Awaitable[RouteDecision]]


def make_decide(llm: BaseChatModel) -> Decide:
    """Рішення супервізора від моделі. Інструментів вона не отримує: лише обирає агента."""
    router = llm.with_structured_output(RouteDecision)

    async def decide(state: MASState) -> RouteDecision:
        """Обрати, хто працює далі, за питанням і підсумками агентів."""
        return await router.ainvoke([SystemMessage(SUPERVISOR_PROMPT), HumanMessage(agent_task(state))])

    return decide


def make_supervisor(decide: Decide):
    """Створити вузол супервізора: він питає рішення в decide і стежить за межею викликів."""

    async def supervisor(state: MASState) -> dict:
        """Обрати, хто працює далі. Повертає лише ті поля стану, які змінилися."""
        if state["step_count"] >= config.MAX_AGENT_CALLS:
            return {"current_agent": "finish"}
        decision = await decide(state)
        if decision.action == "finish":
            return {"current_agent": "finish"}
        return {"current_agent": decision.action, "step_count": state["step_count"] + 1}

    return supervisor


def route(state: MASState) -> str:
    """Умовне ребро після супервізора: назва вузла, куди йти далі."""
    return state["current_agent"]


# ============================== Агенти ==============================

# Вузол графа: отримує стан, повертає лише змінені поля.
Node = Callable[[MASState], Awaitable[dict]]


def pick_tools(tools: list[BaseTool], names: tuple[str, ...]) -> list[BaseTool]:
    """Вибрати інструменти за назвами. Якщо якогось немає — ValueError з його назвою."""
    by_name = {tool.name: tool for tool in tools}
    for name in names:
        if name not in by_name:
            raise ValueError(f"Не знайдено інструмент {name}")
    return [by_name[name] for name in names]


def agent_task(state: MASState) -> str:
    """Завдання для агента: останнє питання користувача і підсумки агентів, які вже працювали."""
    question = state["messages"][-1].text
    if not state["results"]:
        return question
    results = "\n".join(f"- {result}" for result in state["results"])
    return f"{question}\n\nІнші агенти вже з'ясували або зробили:\n{results}"


def make_agent_node(name: str, agent: CompiledStateGraph) -> Node:
    """Загорнути ReAct-цикл агента у вузол великого графа.

    Уся переписка агента лишається всередині; у спільний стан іде один рядок підсумку.
    """

    async def node(state: MASState) -> dict:
        """Запустити цикл на завданні з agent_task і дописати підсумок у results."""
        summary = await run_react_agent(agent, agent_task(state))
        return {"results": [*state["results"], f"{name}: {summary}"]}

    return node


def make_diagnostician(llm: BaseChatModel, tools: list[BaseTool], data_summary: str) -> Node:
    """Діагност: ReAct-цикл зі своїми інструментами, промптом і зведенням, за які дні є дані."""
    prompt = DIAGNOSTICIAN_PROMPT.format(data_summary=data_summary, now=f"{config.now():%Y-%m-%d %H:%M}")
    agent = build_react_agent(llm, pick_tools(tools, TOOL_PERMISSIONS["diagnostician"]), prompt, "diagnostician")
    return make_agent_node("diagnostician", agent)


def make_researcher(llm: BaseChatModel, tools: list[BaseTool]) -> Node:
    """Довідковий агент: сам обирає, що шукати в базі знань, і за потреби шукає ще раз."""
    agent = build_react_agent(llm, pick_tools(tools, TOOL_PERMISSIONS["researcher"]), RESEARCHER_PROMPT, "researcher")
    return make_agent_node("researcher", agent)


def make_general(llm: BaseChatModel) -> Node:
    """Агент загальних запитів: одна відповідь моделі, без інструментів і циклу."""

    async def node(state: MASState) -> dict:
        """Спитати модель і дописати її відповідь у results."""
        answer = await llm.ainvoke([SystemMessage(GENERAL_PROMPT), HumanMessage(agent_task(state))])
        return {"results": [*state["results"], f"general: {answer.text}"]}

    return node


def make_optimizer_node(optimizer: CompiledStateGraph) -> Node:
    """Загорнути підграф оптимізатора у вузол великого графа."""

    async def node(state: MASState) -> dict:
        """Запустити підграф на завданні з agent_task.

        У спільний стан ідуть підсумок, план, номер кроку і дії, про які треба спитати людину. Супервізор може
        викликати оптимізатор ще раз, і той знову запропонує те саме: про вирішене людину вдруге не питаємо.
        """
        final = await optimizer.ainvoke(new_task(agent_task(state)))
        pending = undecided(final["proposed"], state["decided_actions"])
        summary = optimizer_summary(final)
        repeated = [call["args"]["name"] for call in final["proposed"] if call not in pending]
        if repeated:
            summary += f"\nПро {', '.join(repeated)} користувач уже вирішив, удруге не питаємо."
        return {
            "results": [*state["results"], f"optimizer: {summary}"],
            "plan": final["plan"],
            "current_step": final["current_step"],
            "pending_actions": pending,
            "pending_approval": bool(pending),
        }

    return node


def make_optimizer(llm: BaseChatModel, tools: list[BaseTool], protected: str) -> Node:
    """Оптимізатор: Plan-and-Execute. protected — текст ресурсу laptop://protected-startup."""
    own_tools = pick_tools(tools, TOOL_PERMISSIONS["optimizer"])
    now = f"{config.now():%Y-%m-%d %H:%M}"
    menu = tools_menu(own_tools)
    # with_structured_output: модель відповідає не текстом, а готовим об'єктом Plan чи ReplanDecision
    planner = make_planner(
        llm.with_structured_output(Plan), PLANNER_PROMPT.format(tools=menu, protected=protected, now=now)
    )
    executor = make_executor(build_react_agent(llm, own_tools, EXECUTOR_PROMPT.format(now=now), "optimizer"))
    replanner = make_replanner(
        llm.with_structured_output(ReplanDecision),
        REPLANNER_PROMPT.format(tools=menu, protected=protected, now=now),
    )
    return make_optimizer_node(build_optimizer(planner, executor, replanner))


# ============================== Рішення людини ==============================


def after_agent(state: MASState) -> str:
    """Умовне ребро після агента і після approval_gate: "approval_gate", поки є нерозглянуті дії, інакше supervisor."""
    return "approval_gate" if state["pending_approval"] else "supervisor"


# ============================== Відповідь користувачеві ==============================


def make_finish(llm: BaseChatModel, session: ClientSession) -> Node:
    """Вузол finish: зводить підсумки агентів в одну відповідь за шаблоном laptop_report з MCP-сервера."""

    async def finish(state: MASState) -> dict:
        """Взяти шаблон, спитати модель і повернути відповідь. Завершеним питання позначить output_guard."""
        arguments = {"question": state["messages"][-1].text, "findings": "\n".join(state["results"])}
        report_task = await load_mcp_prompt(session, "laptop_report", arguments=arguments)
        answer = await llm.ainvoke(report_task)
        # лише текст: блоки міркувань, які повертає Responses API, у розмові не потрібні
        return {"messages": [AIMessage(answer.text)]}

    return finish


# ============================== Перевірка відповіді ==============================


async def output_guard(state: MASState) -> dict:
    """Останній вузол графа: сховати персональні дані у відповіді й позначити питання завершеним.

    Якщо щось сховано, у журнал іде запис із назвами типів, але без самих даних.
    """
    answer = state["messages"][-1]
    text, found = output_guardrail(answer.text)
    # відповідь повертаємо завжди: хто стежить за оновленнями графа (демо), бере її звідси вже перевіреною
    update = {"messages": [AIMessage(text, id=answer.id)], "completed": True}
    if found:
        update["trajectory"] = [guard_step("output_guard", f"Приховано: {', '.join(found)}")]
    return update


# ============================== Граф ==============================


def build_graph(
    decide: Decide,
    agents: dict[str, Node],
    approval_gate: Node,
    finish: Node,
    checkpointer: BaseCheckpointSaver | None = None,
    limiter: RateLimiter | None = None,
) -> CompiledStateGraph:
    """Зібрати граф: «зірка» з супервізором у центрі, на вході й на виході — перевірки.

    agents — назва вузла і сам вузол; назви ті самі, що в RouteDecision.action.
    approval_gate — вузол, який питає людину про ризикові дії агентів; щоб граф міг зупинитися, потрібен checkpointer.
    finish — вузол, який пише відповідь; користувач бачить її після output_guard.
    checkpointer — куди зберігати стан після кожного вузла; None — не зберігати.
    limiter — межа частоти запитів; None — типова з config.
    """
    builder = StateGraph(MASState)
    # обидві перевірки без logged: моделі там немає, а запис у журнал вузол додає сам
    builder.add_node("input_guard", make_input_guard(limiter or RateLimiter()))
    builder.add_node("output_guard", output_guard)
    builder.add_node("approval_gate", logged("approval_gate", approval_gate))
    builder.add_node("supervisor", logged("supervisor", make_supervisor(decide)))
    builder.add_node("finish", logged("finish", finish))
    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", after_input_guard, ["supervisor", END])
    for name, agent in agents.items():
        builder.add_node(name, logged(name, agent))
        builder.add_conditional_edges(name, after_agent, ["approval_gate", "supervisor"])
    builder.add_conditional_edges("approval_gate", after_agent, ["approval_gate", "supervisor"])
    # Список можливих шляхів: без нього LangGraph вважає, що route може повести в будь-який вузол.
    builder.add_conditional_edges("supervisor", route, [*agents, "finish"])
    builder.add_edge("finish", "output_guard")
    builder.add_edge("output_guard", END)
    return builder.compile(checkpointer=checkpointer)


# ============================== Розмови й відновлення ==============================


def thread(thread_id: str) -> dict:
    """Налаштування запуску: за цим ім'ям розмови LangGraph знаходить стан у базі."""
    return {"configurable": {"thread_id": thread_id}}


async def graph_input(graph: CompiledStateGraph, thread_id: str, question: str) -> MASState | None:
    """Що передати графу: None — продовжити перерване питання, new_state — почати нове."""
    saved = await graph.aget_state(thread(thread_id))
    # next порожній, якщо питання вже завершено або розмови ще не було; тоді й messages може не бути
    # у базі питання може бути вже очищеним (після input_guard), тож очищуємо обидва
    if saved.next and clean_text(saved.values["messages"][-1].text) == clean_text(question):
        return None
    return new_state(question)

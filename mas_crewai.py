"""Та сама система у CrewAI (Завдання 2): менеджер, ті самі чотири агенти, той самий MCP-сервер.

Правила захисту, промпти й інструменти — спільні з LangGraph-версією. Тут лише те, як їх підключено до CrewAI.

Спільного стану, як MASState, у CrewAI немає. Тому пам'ять одного питання тримаємо самі, у Session, а всі
перевірки стоять в обгортці навколо кожного інструмента.

Працює в окремому оточенні crewai_env/. Живий запуск — demo_crewai.py.
"""

import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any

from pydantic import BaseModel

# До імпорту crewai: інакше фреймворк надсилає власну телеметрію розробникам CrewAI.
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Process, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_listener import EventListener
from crewai.events.types.llm_events import LLMCallCompletedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.mcp import MCPServerStdio
from crewai.tools import BaseTool

from guardrails import RUSSIAN_TEXT, WRONG_LANGUAGE, input_guardrail, output_guardrail, tool_guardrail
from hitl import APPROVED, EDITED, REJECTED, RISKY_TOOLS, approval_request, undecided
from laptop_support import config
from laptop_support.knowledge import search_knowledge
from laptop_support.llm import load_api_key
from laptop_support.mcp_client import laptop_session
from laptop_support.prompts import (
    CREW_EXPECTED_OUTPUT,
    CREW_GOALS,
    CREW_MANAGER_PROMPT,
    CREW_OPTIMIZER_PROMPT,
    CREW_TASK,
    DIAGNOSTICIAN_PROMPT,
    GENERAL_PROMPT,
    RESEARCHER_PROMPT,
)
from trajectory_logger import approval_step, guard_step

# Без цього CrewAI друкує рамку про кожне підключення до сервера й попередження про приблизний підрахунок токенів;
# у нашій таблиці токени точні, зі звітів моделі.
EventListener().formatter.verbose = False
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

# Звернень менеджера до моделі: стільки доручень, скільки дозволено супервізору, і ще одне на відповідь.
MANAGER_MAX_ITER = config.MAX_AGENT_CALLS + 1

# Відповідь моделі, якщо вона просить дію, про яку людина в цьому питанні вже вирішила.
ALREADY_DECIDED = "Про цей елемент користувач уже вирішив, удруге не питаємо. Цей виклик нічого не змінив."


@dataclass
class Session:
    """Пам'ять одного питання. Один об'єкт на всіх агентів: його бачить кожна обгортка інструмента."""

    # Спитати людину: отримує approval_request(...), повертає рішення {"action": ...}, як ask_person у демо.
    ask: Callable[[dict], dict]
    decided: list[dict] = field(default_factory=list)  # дії, про які людина вже вирішила
    steps: list[dict] = field(default_factory=list)  # журнал: ті самі записи, що в trajectory
    # CrewAI виконує кілька викликів інструментів одночасно, у потоках. Без черги людина побачила б два питання разом.
    lock: Lock = field(default_factory=Lock)


# ============================== Перевірки навколо інструмента ==============================


# Справді виконує інструмент: отримує аргументи, повертає його відповідь текстом.
Execute = Callable[[dict], str]


def approved_call(agent: str, call: dict, session: Session, execute: Execute) -> str:
    """Ризиковий виклик: спитати людину і виконати дію лише за її згодою. Повертає текст для моделі.

    Двійник approval_gate, але без паузи в базі: програма просто чекає на session.ask, і обрив губить запит.
    """
    reason = call["args"].get("reason", "")
    if RUSSIAN_TEXT.search(reason):
        session.steps.append(guard_step(agent, f"Пояснення не українською: {reason}"))
        return WRONG_LANGUAGE
    if not undecided([call], session.decided):
        return ALREADY_DECIDED
    decision = session.ask(approval_request(call))
    session.steps.append(approval_step(call, decision))
    session.decided.append(call)

    action = decision.get("action")
    if action == "approve":
        text = f"{APPROVED} {execute(call['args'])}"
    elif action == "edit":
        old = call["args"]["name"]
        call = {**call, "args": {**call["args"], **decision["args"]}}
        session.decided.append(call)  # вирішено і про стару назву, і про нову
        text = f"{EDITED.format(old=old, new=call['args']['name'])} {execute(call['args'])}"
    else:  # reject, а також незрозуміла відповідь: виконуємо лише те, на що є явна згода
        text = REJECTED
        if decision.get("reason"):
            text += f" Причина: {decision['reason']}"

    return text


def guarded_call(agent: str, call: dict, session: Session, execute: Execute) -> str:
    """Один виклик інструмента з усіма перевірками — двійник check_access. Повертає текст для моделі.

    Записи йдуть просто в session.steps: record_step пише лише всередині вузлів LangGraph.
    """
    if not tool_guardrail(agent, call["name"]):
        reason = f"Використання інструмента {call['name']} для агента {agent} заборонено"
        session.steps.append(guard_step(agent, reason))
        return reason
    if call["name"] in RISKY_TOOLS:
        return approved_call(agent, call, session, execute)
    # персональні дані модель бачить уже мітками: чого не знає, того не видасть
    text, found = output_guardrail(execute(call["args"]))
    if found:
        session.steps.append(guard_step(agent, f"Приховано в даних: {', '.join(found)}"))
    return text


# ============================== Інструменти ==============================


@dataclass(frozen=True)
class ToolSpec:
    """Інструмент, незалежно від того, звідки він: з MCP-сервера чи з бази знань."""

    name: str
    description: str
    args_schema: type[BaseModel]
    execute: Execute


def journaled(agent: str, spec: ToolSpec, session: Session) -> Execute:
    """Той самий spec.execute, але кожне виконання записано в session.steps, як робить StepRecorder у LangGraph."""

    def execute(args: dict) -> str:
        """Виконати інструмент і дописати запис; виняток теж записати й пустити далі."""
        started, clock = datetime.now(config.timezone), time.monotonic()
        result = {}
        try:
            output = spec.execute(args)
            result = {"status": "success", "output": output}
            return output
        except Exception as error:
            result = {"error": repr(error)}
            raise
        finally:
            step = {
                "agent_name": agent,
                "node": agent,
                "timestamp": started.isoformat(timespec="seconds"),
                "duration_ms": round((time.monotonic() - clock) * 1000),
                "type": "tool",
                "tool": spec.name,
                "args": args,
            }
            session.steps.append({**step, **result})

    return execute


class GuardedTool(BaseTool):
    """Інструмент агента CrewAI. Назва, опис і схема — від справжнього, а виклик іде через guarded_call."""

    agent_name: str
    # Any: pydantic не перевіряє і не копіює ці об'єкти, тож session лишається спільною для всіх агентів
    session: Any
    execute: Any

    def _run(self, **kwargs: Any) -> str:
        """Викликає CrewAI, коли модель просить інструмент; kwargs — аргументи від моделі."""
        call = {"name": self.name, "args": kwargs}
        with self.session.lock:
            return guarded_call(self.agent_name, call, self.session, self.execute)


def guarded_tools(agent: str, tools: list[ToolSpec], session: Session) -> list[GuardedTool]:
    """Інструменти, дозволені агентові в TOOL_PERMISSIONS, кожен в обгортці."""
    wrapped = []
    for tool in tools:
        # агент навіть не знає про чужі інструменти; guarded_call перевіряє права ще раз, під час виклику
        if not tool_guardrail(agent, tool.name):
            continue
        wrapped.append(
            GuardedTool(
                name=tool.name,
                description=tool.description,
                args_schema=tool.args_schema,
                agent_name=agent,
                session=session,
                execute=journaled(agent, tool, session),
            )
        )
    return wrapped


# ============================== Агенти й менеджер ==============================


def agent_prompts(data_summary: str, protected: str) -> dict[str, str]:
    """Промпт кожного агента. Аргументи — тексти двох ресурсів MCP-сервера, як і в LangGraph-версії."""
    now = f"{config.now():%Y-%m-%d %H:%M}"
    return {
        "diagnostician": DIAGNOSTICIAN_PROMPT.format(data_summary=data_summary, now=now),
        "researcher": RESEARCHER_PROMPT,
        "optimizer": CREW_OPTIMIZER_PROMPT.format(protected=protected, now=now),
        "general": GENERAL_PROMPT,
    }


def make_agent(name: str, prompt: str, tools: list[ToolSpec], session: Session, llm: BaseLLM) -> Agent:
    """Один робочий агент зі своїми інструментами. Сам нікому нічого не доручає."""
    return Agent(
        role=name,
        goal=CREW_GOALS[name],
        backstory=prompt,
        tools=guarded_tools(name, tools, session),
        llm=llm,
        allow_delegation=False,
        max_iter=config.AGENT_MAX_STEPS,
    )


def build_crew(question: str, prompts: dict[str, str], tools: list[ToolSpec], session: Session, llm: BaseLLM) -> Crew:
    """Уся команда на одне питання: агенти з prompts, менеджер і завдання."""
    agents = [make_agent(name, prompt, tools, session, llm) for name, prompt in prompts.items()]
    manager = Agent(
        role="supervisor",
        goal=CREW_GOALS["supervisor"],
        backstory=CREW_MANAGER_PROMPT,
        llm=llm,
        allow_delegation=True,  # інструментів у менеджера немає: CrewAI дає йому лише «доручити» і «спитати»
        max_iter=MANAGER_MAX_ITER,
    )
    # агента не вказуємо: кому доручити роботу, вирішує менеджер
    task = Task(
        description=CREW_TASK.format(question=question),
        expected_output=CREW_EXPECTED_OUTPUT,
    )
    return Crew(
        agents=agents,
        tasks=[task],
        process=Process.hierarchical,
        manager_agent=manager,
    )


# ============================== Одне питання ==============================


def crew_model_step(event: LLMCallCompletedEvent) -> dict:
    """Запис про відповідь моделі — такий самий, як model_step у LangGraph-версії."""
    calls = event.response if isinstance(event.response, list) else []
    usage = event.usage or {}
    return {
        "agent_name": event.agent_role,
        "node": event.agent_role,
        "timestamp": event.timestamp.astimezone(config.timezone).isoformat(timespec="seconds"),
        "type": "model",
        "text": "" if calls else str(event.response),
        "calls": [{"tool": call["name"], "args": json.loads(call["arguments"])} for call in calls],
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


@contextmanager
def recorded_models(session: Session) -> Iterator[None]:
    """Поки триває блок with, кожна відповідь моделі потрапляє в session.steps."""
    # scoped_handlers заразом вимикає власні рамки CrewAI в консолі
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(LLMCallCompletedEvent)
        def record(source: Any, event: LLMCallCompletedEvent) -> None:
            session.steps.append(crew_model_step(event))

        try:
            yield
        finally:
            crewai_event_bus.flush()  # події йдуть у фоні: дочекатися останніх


def answer_question(
    question: str, prompts: dict[str, str], tools: list[ToolSpec], session: Session, llm: BaseLLM
) -> str:
    """Одне питання від входу до відповіді: перевірка питання → команда → перевірка відповіді."""
    passed, text = input_guardrail(question)
    if not passed:
        session.steps.append(guard_step("input_guard", text))
        return text

    crew = build_crew(text, prompts, tools, session, llm)  # text: питання вже очищене
    with recorded_models(session):
        result = crew.kickoff()

    answer, found = output_guardrail(result.raw)
    if found:
        session.steps.append(guard_step("output_guard", f"Приховано: {', '.join(found)}"))
    return answer


# ============================== Підключення ==============================


def make_crew_llm() -> BaseLLM:
    """Та сама модель і ті самі налаштування, що в make_llm, але класом CrewAI."""
    load_api_key()
    return LLM(
        model=f"openai/{os.getenv('OPENAI_MODEL') or config.LLM_MODEL}",
        api="responses",
        reasoning_effort=config.LLM_REASONING_EFFORT,
        timeout=config.LLM_TIMEOUT_S,
        max_retries=config.LLM_MAX_RETRIES,
    )


def mcp_spec(tool: BaseTool) -> ToolSpec:
    """Інструмент MCP від CrewAI → ToolSpec. У tool.name є ще й шлях до сервера, тому беремо original_tool_name."""
    return ToolSpec(tool.original_tool_name, tool.description, tool.args_schema, lambda args: str(tool.run(**args)))


def load_tools(llm: BaseLLM) -> list[ToolSpec]:
    """П'ять інструментів системи: чотири з MCP-сервера і пошук у базі знань.

    На відміну від LangGraph-версії, CrewAI запускає окремий процес сервера на кожен виклик.
    """
    server = MCPServerStdio(
        command=sys.executable,
        args=[str(config.PROJECT_DIR / "mcp_server.py")],
        env={"LAPTOP_ACTIONS_PATH": str(config.ACTIONS_PATH)},
    )
    # у CrewAI інструменти MCP видає агент, тож беремо тимчасового; розподіляє їх guarded_tools
    loader = Agent(role="tools", goal="tools", backstory="tools", llm=llm)
    knowledge = ToolSpec(
        search_knowledge.name,
        search_knowledge.description,
        search_knowledge.args_schema,
        # .func — сама функція, без обгортки LangChain
        lambda args: json.dumps(search_knowledge.func(**args), ensure_ascii=False),
    )
    return [*(mcp_spec(tool) for tool in loader.get_mcp_tools([server])), knowledge]


async def load_prompts() -> dict[str, str]:
    """Промпти агентів із текстами двох ресурсів MCP-сервера. Сам CrewAI ресурсів не читає."""
    async with laptop_session() as mcp:
        texts = []
        for uri in ("laptop://data-summary", "laptop://protected-startup"):
            texts.append((await mcp.read_resource(uri)).contents[0].text)
    return agent_prompts(*texts)

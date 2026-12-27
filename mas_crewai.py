"""Та сама система у CrewAI (Завдання 2): менеджер, ті самі чотири агенти, той самий MCP-сервер.

Правила захисту, промпти й інструменти — спільні з LangGraph-версією. Тут лише те, як їх підключено до CrewAI.

Спільного стану, як MASState, у CrewAI немає. Тому пам'ять одного питання тримаємо самі, у Session, а всі
перевірки стоять в обгортці навколо кожного інструмента.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from guardrails import RUSSIAN_TEXT, WRONG_LANGUAGE, output_guardrail, tool_guardrail
from hitl import APPROVED, EDITED, REJECTED, RISKY_TOOLS, approval_request, undecided
from trajectory_logger import approval_step, guard_step

# Відповідь моделі, якщо вона просить дію, про яку людина в цьому питанні вже вирішила.
ALREADY_DECIDED = "Про цей елемент користувач уже вирішив, удруге не питаємо. Цей виклик нічого не змінив."


@dataclass
class Session:
    """Пам'ять одного питання. Один об'єкт на всіх агентів: його бачить кожна обгортка інструмента."""

    # Спитати людину: отримує approval_request(...), повертає рішення {"action": ...}, як ask_person у демо.
    ask: Callable[[dict], dict]
    decided: list[dict] = field(default_factory=list)  # дії, про які людина вже вирішила
    steps: list[dict] = field(default_factory=list)  # журнал: ті самі записи, що в trajectory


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

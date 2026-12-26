"""Підтвердження людиною (HITL): ризикова дія чекає, поки користувач її погодить, відхилить або виправить.

Оптимізатор дію лише пропонує, а виконує її approval_gate — окремий вузол великого графа.
"""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from trajectory_logger import approval_step, record_step

RISKY_TOOLS = {"disable_startup_item"}  # змінюють систему, тож виконуються лише за згодою людини

# ============================== Пропозиція: агент просить дію, але не виконує ==============================

# Відповідь моделі замість результату інструмента.
PROPOSED = (
    "Зміну запропоновано користувачеві: він вирішить, коли план буде завершено. Її ще не виконано, "
    "повторювати виклик не потрібно."
)

# Куди складати пропозиції, поки працює агент. Без collect_proposals список не заданий, і propose впаде:
# краще помилка, ніж дія, про яку людину так і не спитали.
_proposed: ContextVar[list[dict]] = ContextVar("proposed")


@contextmanager
def collect_proposals() -> Iterator[list[dict]]:
    """Збирати запропоновані дії, поки триває блок with. Віддає список, який поповнюється сам."""
    proposed = []
    token = _proposed.set(proposed)
    try:
        yield proposed
    finally:
        _proposed.reset(token)


def propose(call: dict) -> None:
    """Відкласти виклик ризикового інструмента до рішення людини."""
    _proposed.get().append(call)


# ============================== Рішення людини ==============================

APPROVED = "Користувач погодив дію."
EDITED = "Користувач виправив дію і погодив її."
REJECTED = "Дію не погоджено, нічого не змінено."


def approval_request(call: dict) -> dict:
    """Що побачить людина під час паузи: який інструмент і з якими аргументами хоче викликати агент."""
    return {"message": "Підтвердити ризикову дію?", "tool": call["name"], "args": call["args"]}


def result_line(call: dict, text: str) -> str:
    """Рядок для results: яку дію розглянуто і чим це скінчилося."""
    return f"approval_gate: {call['name']} {call['args']} → {text}"


def make_approval_gate(tools: list[BaseTool]) -> Callable[[dict], Awaitable[dict]]:
    """Створити вузол, який питає людину. tools — інструменти, серед яких є ризикові."""
    by_name = {tool.name: tool for tool in tools}

    async def execute(call: dict) -> str:
        """Справді викликати інструмент і повернути його відповідь текстом."""
        message = await by_name[call["name"]].ainvoke(call)
        return message.text

    async def approval_gate(state: dict) -> dict:
        """Спитати людину про першу дію з pending_actions, виконати її або ні та прибрати з черги.

        Після відповіді LangGraph запускає вузол з початку, тож до interrupt() нічого не змінюємо й не записуємо.
        """
        call, *rest = state["pending_actions"]
        decision = interrupt(approval_request(call))
        record_step(approval_step(call, decision))

        action = decision.get("action")
        if action == "approve":
            text = f"{APPROVED} {await execute(call)}"
        elif action == "edit":
            call = {**call, "args": {**call["args"], **decision["args"]}}
            text = f"{EDITED} {await execute(call)}"
        else:  # reject, а також незрозуміла відповідь: виконуємо лише те, на що є явна згода
            text = f"{REJECTED} {decision.get('reason', '')}"

        return {
            "results": [*state["results"], result_line(call, text)],
            "pending_actions": rest,
            "pending_approval": bool(rest),
        }

    return approval_gate

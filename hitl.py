"""Підтвердження людиною (HITL): ризикова дія чекає, поки користувач її погодить, відхилить або виправить.

Оптимізатор дію лише пропонує, а виконує її approval_gate — окремий вузол великого графа.

Демо трьох відповідей (approve, reject, edit), без моделі: uv run python hitl.py
"""

import asyncio
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from laptop_support import config
from laptop_support.laptop_source import SnapshotSource
from laptop_support.mcp_client import laptop_session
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


def target(call: dict) -> tuple[str, str]:
    """Що саме змінює дія: інструмент і назва елемента. reason не рахується: модель щоразу формулює його інакше."""
    return call["name"], call["args"]["name"].casefold()


def add_proposals(earlier: list[dict], new: list[dict]) -> list[dict]:
    """Об'єднати пропозиції без повторів: про один елемент людину питаємо раз. Обидва списки лишаються як були."""
    result = earlier.copy()
    seen = {target(call) for call in earlier}
    for call in new:
        if target(call) not in seen:
            seen.add(target(call))
            result.append(call)
    return result


def undecided(proposed: list[dict], decided: list[dict]) -> list[dict]:
    """Лишити пропозиції, про які людина в цьому питанні ще не вирішувала. Обидва списки лишаються як були."""
    seen = {target(call) for call in decided}
    return [call for call in proposed if target(call) not in seen]


# ============================== Рішення людини ==============================

APPROVED = "Користувач погодив дію."
EDITED = "Користувач виправив дію: замість «{old}» погодив «{new}»."  # підставляють через .format
REJECTED = "Користувач не погодив дію, нічого не змінено."


def approval_request(call: dict) -> dict:
    """Що побачить людина під час паузи: який інструмент і з якими аргументами хоче викликати агент."""
    return {"message": "Підтвердити ризикову дію?", "tool": call["name"], "args": call["args"]}


def parse_decision(text: str) -> dict | None:
    """Відповідь людини з консолі → рішення для approval_gate. None — не зрозуміли, треба перепитати.

    так | ні [причина] | зміни <інша назва>, можна і "зміни на <інша назва>"
    """
    word, _, rest = text.strip().partition(" ")
    rest = rest.strip()
    match word.lower():
        case "так" | "yes" | "y":
            return {"action": "approve"}
        case "ні" | "no" | "n":
            return {"action": "reject", "reason": rest}
        case "зміни" | "edit" if rest:
            return {"action": "edit", "args": {"name": rest.removeprefix("на ").strip()}}
    return None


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
        decided = [*state["decided_actions"], call]

        action = decision.get("action")
        if action == "approve":
            text = f"{APPROVED} {await execute(call)}"
        elif action == "edit":
            old = call["args"]["name"]
            call = {**call, "args": {**call["args"], **decision["args"]}}
            decided.append(call)  # вирішено і про стару назву, і про нову
            text = f"{EDITED.format(old=old, new=call['args']['name'])} {await execute(call)}"
        else:  # reject, а також незрозуміла відповідь: виконуємо лише те, на що є явна згода
            text = REJECTED
            if decision.get("reason"):
                text += f" Причина: {decision['reason']}"

        return {
            "results": [*state["results"], result_line(call, text)],
            "pending_actions": rest,
            "pending_approval": bool(rest),
            "decided_actions": decided,
        }

    return approval_gate


# ============================== Демо: три відповіді без моделі ==============================

SCENARIOS = {
    "approve": {"action": "approve"},
    "reject": {"action": "reject", "reason": "граю щовечора"},
    "edit": {"action": "edit", "args": {"name": "Docker Desktop"}},
    "edit: захищений елемент": {"action": "edit", "args": {"name": "SecurityHealth"}},
}


async def demo() -> None:
    """Щоразу запропоновано вимкнути Steam, а людина відповідає по-різному. Інструмент справжній, з MCP-сервера."""
    # імпорт тут, а не вгорі: mas_langgraph сам залежить від цього модуля
    from mas_langgraph import MASState, new_state, thread

    args = {"name": "Steam", "reason": "Лаунчер ігор, після входу одразу не потрібен."}
    call = {"name": "disable_startup_item", "args": args, "id": "demo", "type": "tool_call"}
    for name, decision in SCENARIOS.items():
        print(f"\n=== {name} ===")
        with TemporaryDirectory() as folder:  # свій файл дій: actions.json проєкту не змінюється
            config.ACTIONS_PATH = Path(folder) / "actions.json"
            async with laptop_session() as session:
                builder = StateGraph(MASState)
                builder.add_node("approval_gate", make_approval_gate(await load_mcp_tools(session)))
                builder.add_edge(START, "approval_gate")
                builder.add_edge("approval_gate", END)
                graph = builder.compile(checkpointer=InMemorySaver())  # без checkpointer пауза неможлива

                proposed = {"pending_approval": True, "pending_actions": [call]}
                state = await graph.ainvoke({**new_state("Вимкни зайве"), **proposed}, thread(name))
                print("пауза:  ", state["__interrupt__"][0].value)
                print("людина: ", decision)
                state = await graph.ainvoke(Command(resume=decision), thread(name))
                print("підсумок:", state["results"][0])
            print("вимкнено насправді:", [action["name"] for action in SnapshotSource().actions()] or "нічого")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(demo())

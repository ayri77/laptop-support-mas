"""Живий прогін MAS: хід роботи агентів і відповідь у консолі.

Запуск: uv run python demo_mas.py researcher. Потрібен ключ OpenAI у .env; модель викликається по-справжньому.
Поки супервізора на моделі немає (крок 2.5), агента обирає аргумент запуску.
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools

from knowledge import search_knowledge
from llm import make_llm
from mas_langgraph import (
    MASState,
    RouteDecision,
    build_graph,
    make_diagnostician,
    make_researcher,
    new_state,
)
from mcp_client import laptop_session

# агент → питання, на якому його показуємо
QUESTIONS = {
    "diagnostician": (
        "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. У чому причина?"
    ),
    "researcher": "Чи безпечно вимкнути в автозапуску Steam і OneDrive? Що після цього зміниться?",
}


def fixed_route(name: str):
    """Тимчасове рішення супервізора: агент name, потім finish."""

    async def decide(state: MASState) -> RouteDecision:
        action = "finish" if state["step_count"] else name
        return RouteDecision(action=action, reasoning="агента задано аргументом запуску")

    return decide


async def finish(state: MASState) -> dict:
    """Тимчасова відповідь: підсумки агентів як є."""
    return {"messages": [AIMessage("\n".join(state["results"]))], "completed": True}


def describe(update: dict) -> list[str]:
    """Рядки для консолі про одне оновлення: вибір супервізора, виклики інструментів, відповідь."""
    lines = []
    if update.get("current_agent"):
        lines.append(f"[supervisor] -> {update['current_agent']}")
    for message in update.get("messages", []):
        match message:
            case ToolMessage():
                lines.append(f"    <- {message.name}: {message.status}, {len(message.text)} символів")
            case AIMessage(tool_calls=[_, *_]):
                lines.extend(f"    -> {call['name']}({call['args']})" for call in message.tool_calls)
    if update.get("stop_reason"):
        lines.append(f"    зупинив guard: {update['stop_reason']}")
    if update.get("completed"):
        lines.append(f"\nВІДПОВІДЬ:\n{update['messages'][-1].text}")
    return lines


async def main(name: str) -> None:
    """Поставити питання агентові name і показати кожен крок, також усередині агента."""
    question = QUESTIONS[name]
    llm = make_llm()
    async with laptop_session() as session:
        tools = [*await load_mcp_tools(session), search_knowledge]
        [summary] = await get_mcp_resource(session, "laptop://data-summary")
        agents = {
            "diagnostician": make_diagnostician(llm, tools, summary.as_string()),
            "researcher": make_researcher(llm, tools),
        }
        graph = build_graph(fixed_route(name), agents, finish)

        print(f"ПИТАННЯ: {question}\n")
        tokens = 0
        # subgraphs=True: показувати й кроки ReAct-циклу всередині агента, а не лише вузли великого графа
        async for _, chunk in graph.astream(new_state(question), stream_mode="updates", subgraphs=True):
            for update in chunk.values():
                update = update or {}  # guard без зупинки нічого не змінює
                for line in describe(update):
                    print(line)
                usage = [getattr(message, "usage_metadata", None) or {} for message in update.get("messages", [])]
                tokens += sum(item.get("total_tokens", 0) for item in usage)
        print(f"\nТокенів: {tokens}")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2 or sys.argv[1] not in QUESTIONS:
        sys.exit(f"Вкажи агента: {', '.join(QUESTIONS)}")
    asyncio.run(main(sys.argv[1]))

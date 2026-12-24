"""Живий прогін MAS: хід роботи агентів і відповідь у консолі.

Запуск: uv run python demo_mas.py. Потрібен ключ OpenAI у .env; модель викликається по-справжньому.
Поки готовий один агент, маршрут задано списком ROUTE; на кроці 2.5 його обиратиме супервізор на моделі.
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools

from llm import make_llm
from mas_langgraph import MASState, RouteDecision, build_graph, make_diagnostician, new_state
from mcp_client import laptop_session

ROUTE = ["diagnostician", "finish"]

QUESTION = (
    "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. У чому причина?"
)


async def decide(state: MASState) -> RouteDecision:
    """Тимчасове рішення супервізора: наступний за списком ROUTE."""
    return RouteDecision(action=ROUTE[state["step_count"]], reasoning="маршрут задано в ROUTE")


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


async def main() -> None:
    """Поставити QUESTION і показати кожен крок, також усередині агентів."""
    llm = make_llm()
    async with laptop_session() as session:
        tools = await load_mcp_tools(session)
        [summary] = await get_mcp_resource(session, "laptop://data-summary")
        graph = build_graph(decide, {"diagnostician": make_diagnostician(llm, tools, summary.as_string())}, finish)

        print(f"ПИТАННЯ: {QUESTION}\n")
        tokens = 0
        # subgraphs=True: показувати й кроки ReAct-циклу всередині агента, а не лише вузли великого графа
        async for _, chunk in graph.astream(new_state(QUESTION), stream_mode="updates", subgraphs=True):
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
    asyncio.run(main())

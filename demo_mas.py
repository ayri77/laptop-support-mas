"""Живий прогін MAS: хід роботи агентів і відповідь у консолі.

Запуск: uv run python demo_mas.py both. Потрібен ключ OpenAI у .env; модель викликається по-справжньому.
Аргумент — назва готового питання з QUESTIONS або власне питання в лапках.
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools

import config
from knowledge import search_knowledge
from llm import make_llm
from mas_langgraph import (
    build_graph,
    make_decide,
    make_diagnostician,
    make_finish,
    make_general,
    make_optimizer,
    make_researcher,
    new_state,
)
from mcp_client import laptop_session
from trajectory_logger import run_record, save_trajectory, tokens_by

# Готові питання. Назва — кого на ньому очікуємо побачити; обирає агента все одно супервізор.
QUESTIONS = {
    "diagnostician": (
        "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. У чому причина?"
    ),
    "researcher": "Чи безпечно вимкнути в автозапуску Steam і OneDrive? Що після цього зміниться?",
    "optimizer": "Ноутбук довго завантажується. Вимкни в автозапуску зайве.",
    "general": "Привіт! Що ти вмієш?",
    "both": (
        "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. "
        "Знайди причину і вимкни в автозапуску зайве."
    ),
}


def hold_back(tool: BaseTool) -> BaseTool:
    """Тимчасова заміна ризикового інструмента, поки немає підтвердження людиною (крок 3.5).

    Для моделі назва, опис і параметри ті самі, але дія не виконується.
    """

    async def refuse(**kwargs) -> dict:
        return {
            "status": "not_confirmed",
            "messages": ["Користувач ще не підтвердив цю дію: нічого не змінено. Повторювати виклик не потрібно"],
        }

    return StructuredTool(name=tool.name, description=tool.description, args_schema=tool.args_schema, coroutine=refuse)


def describe(update: dict) -> list[str]:
    """Рядки для консолі про одне оновлення: вибір супервізора, план, виклики інструментів, відповідь."""
    lines = []
    # goal є лише в оновленні planner, replans — лише в replanner: інакше план друкувався б ще раз у кінці
    if "goal" in update or "replans" in update:
        lines.append(f"  план: {update['goal']}" if "goal" in update else "  план змінено:")
        lines.extend(f"    {number}. {step}" for number, step in enumerate(update["plan"], start=1))
    if "step_results" in update:
        lines.append(f"  крок {update['current_step']} виконано")
    if "results" in update:
        lines.append(f"  підсумок {update['results'][-1]}")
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


def print_tokens(steps: list[dict]) -> None:
    """Таблиця: скільки викликів моделі й токенів витратив кожен вузол."""
    table = tokens_by("node", steps)
    print(f"\n{'вузол':<32}{'викликів':>9}{'вхідних':>10}{'вихідних':>10}")
    for node, row in table.items():
        print(f"{node:<32}{row['calls']:>9}{row['input_tokens']:>10}{row['output_tokens']:>10}")
    totals = [sum(row[key] for row in table.values()) for key in ("calls", "input_tokens", "output_tokens")]
    print(f"{'разом':<32}{totals[0]:>9}{totals[1]:>10}{totals[2]:>10}")


async def main(question: str) -> None:
    """Поставити системі питання і показати кожен крок, також усередині агентів."""
    llm = make_llm()
    async with laptop_session() as session:
        laptop_tools = await load_mcp_tools(session)
        tools = [hold_back(tool) if tool.name == "disable_startup_item" else tool for tool in laptop_tools]
        tools.append(search_knowledge)
        [summary] = await get_mcp_resource(session, "laptop://data-summary")
        [protected] = await get_mcp_resource(session, "laptop://protected-startup")
        agents = {
            "diagnostician": make_diagnostician(llm, tools, summary.as_string()),
            "researcher": make_researcher(llm, tools),
            "optimizer": make_optimizer(llm, tools, protected.as_string()),
            "general": make_general(llm),
        }
        graph = build_graph(make_decide(llm), agents, make_finish(llm, session))

        print(f"ПИТАННЯ: {question}\n")
        steps = []
        # subgraphs=True: показувати й кроки ReAct-циклу всередині агента, а не лише вузли великого графа
        async for _, chunk in graph.astream(new_state(question), stream_mode="updates", subgraphs=True):
            for update in chunk.values():
                update = update or {}  # guard без зупинки нічого не змінює
                steps.extend(update.get("trajectory", []))
                for line in describe(update):
                    print(line)

    save_trajectory([run_record(question, steps)], config.TRAJECTORY_PATH)
    print_tokens(steps)


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit(f"Вкажи одне питання: своє в лапках або готове ({', '.join(QUESTIONS)})")
    asyncio.run(main(QUESTIONS.get(sys.argv[1], sys.argv[1])))

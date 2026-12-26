"""Демонстрація до Завдання 3: агент LangGraph відповідає на питання через MCP-сервер ноутбука.

Запуск: uv run python -m scripts.demo_mcp. Потрібен ключ OpenAI у .env; модель викликається по-справжньому.
Вивід зберігається у docs/demo_mcp_output.txt.
"""

import asyncio
import sys

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from laptop_support import config
from laptop_support.llm import make_llm
from laptop_support.mcp_client import laptop_session

OUTPUT_PATH = config.PROJECT_DIR / "docs" / "demo_mcp_output.txt"

# Дію демо не отримує: підтвердження людиною з'явиться лише на кроці 3.
RISKY_TOOLS = {"disable_startup_item"}

QUESTIONS = [
    "Порівняй середнє навантаження процесора 23 жовтня і 21 листопада, в обидва дні з 14:00 до 15:00.",
    "Що змінилося в драйверах і автозапуску між 9 і 16 листопада?",
]

SYSTEM_PROMPT = """\
Ти — технічний консультант користувача ноутбука. Відповідаєш лише на основі фактів, отриманих з
інструментів. Українською, коротко; завжди вкажи, за який період або на який момент дані.

{data_summary}

Поточна дата та час: {now}
"""

# Запобіжник від зациклення: стільки переходів між вузлами дозволено на одне питання.
RECURSION_LIMIT = 12


def build_agent(llm: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    """Найпростіший ReAct-граф: модель викликає інструменти, доки не дасть відповідь без викликів."""
    llm_with_tools = llm.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict:
        return {"messages": [await llm_with_tools.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition, ["tools", END])
    builder.add_edge("tools", "model")
    return builder.compile()


def describe(messages: list[AnyMessage]) -> str:
    """Хід розмови для людини: питання, виклики інструментів з розміром відповіді, відповідь, токени."""
    lines = []
    tokens = 0
    for message in messages:
        match message:
            case HumanMessage():
                lines.append(f"ПИТАННЯ: {message.text}")
            case ToolMessage():
                lines.append(f"  <- {message.name}: {message.status}, {len(message.text)} символів")
            case AIMessage():
                tokens += (message.usage_metadata or {}).get("total_tokens", 0)
                lines.extend(f"  -> {call['name']}({call['args']})" for call in message.tool_calls)
                if not message.tool_calls:
                    lines.append(f"ВІДПОВІДЬ: {message.text}")
    lines.append(f"Токенів: {tokens}")
    return "\n".join(lines)


async def main() -> None:
    """Поставити всі питання в одній сесії MCP; показати хід і зберегти його у файл."""
    async with laptop_session() as session:
        tools = [tool for tool in await load_mcp_tools(session) if tool.name not in RISKY_TOOLS]
        [summary] = await get_mcp_resource(session, "laptop://data-summary")
        system = SystemMessage(
            SYSTEM_PROMPT.format(data_summary=summary.as_string(), now=f"{config.now():%Y-%m-%d %H:%M}")
        )
        agent = build_agent(make_llm(), tools)

        parts = [f"Інструменти через MCP: {', '.join(tool.name for tool in tools)}"]
        for question in QUESTIONS:
            state = await agent.ainvoke(
                {"messages": [system, HumanMessage(question)]}, {"recursion_limit": RECURSION_LIMIT}
            )
            parts.append(describe(state["messages"]))

    text = "\n\n".join(parts) + "\n"
    print(text)
    OUTPUT_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())

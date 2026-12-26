"""Уся система в зборі: модель, MCP-сервер, агенти, граф і база стану. Звідси її беруть демо та evals."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from hitl import make_approval_gate
from laptop_support import config
from laptop_support.knowledge import search_knowledge
from laptop_support.llm import make_llm
from laptop_support.mcp_client import laptop_session
from mas_langgraph import (
    build_graph,
    make_decide,
    make_diagnostician,
    make_finish,
    make_general,
    make_optimizer,
    make_researcher,
)
from observability import flush_tracing, setup_tracing


@asynccontextmanager
async def open_mas() -> AsyncIterator[CompiledStateGraph]:
    """Уся система: MCP-сервер, база стану й граф. Після блоку with сервер зупинено, базу закрито, трейси надіслано."""
    llm = make_llm()
    if setup_tracing():
        print("Трасування LangSmith увімкнено")
    async with laptop_session() as session, AsyncSqliteSaver.from_conn_string(str(config.AGENT_STATE_PATH)) as saver:
        await saver.setup()  # таблиці: у новій базі їх ще немає
        laptop_tools = await load_mcp_tools(session)
        tools = [*laptop_tools, search_knowledge]
        [summary] = await get_mcp_resource(session, "laptop://data-summary")
        [protected] = await get_mcp_resource(session, "laptop://protected-startup")
        agents = {
            "diagnostician": make_diagnostician(llm, tools, summary.as_string()),
            "researcher": make_researcher(llm, tools),
            "optimizer": make_optimizer(llm, tools, protected.as_string()),
            "general": make_general(llm),
        }
        yield build_graph(make_decide(llm), agents, make_approval_gate(laptop_tools), make_finish(llm, session), saver)
    flush_tracing()

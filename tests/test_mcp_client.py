"""Специфікація підключення до MCP-сервера (крок 1.6а). Сервер справжній, окремим процесом; моделі й мережі немає."""

import asyncio
import json

from langchain_mcp_adapters.prompts import load_mcp_prompt
from langchain_mcp_adapters.resources import get_mcp_resource
from langchain_mcp_adapters.tools import load_mcp_tools

import tools_legacy
from laptop_support.laptop_source import SnapshotSource
from laptop_support.mcp_client import laptop_session


class TestLaptopSession:
    async def test_tools(self):
        async with laptop_session() as session:
            names = {tool.name for tool in await load_mcp_tools(session)}
        assert names == {"get_resource_metrics", "get_inventory", "compare_snapshots", "disable_startup_item"}

    async def test_resource_and_prompt(self):
        async with laptop_session() as session:
            [summary] = await get_mcp_resource(session, "laptop://data-summary")
            [message] = await load_mcp_prompt(
                session, "laptop_report", arguments={"question": "Чому гальмує?", "findings": "RAM 91 %"}
            )
        assert summary.as_string() == tools_legacy.data_summary(SnapshotSource())
        assert "Чому гальмує?" in message.content

    async def test_parallel_actions_are_kept(self):
        # модель може вимкнути кілька елементів одним повідомленням: жодна дія не має загубитися
        names = ["Steam", "Docker Desktop", "OneDrive"]
        async with laptop_session() as session:
            tools = {tool.name: tool for tool in await load_mcp_tools(session)}
            disable = tools["disable_startup_item"]
            answers = await asyncio.gather(*(disable.ainvoke({"name": n, "reason": "перевірка"}) for n in names))
        assert [json.loads(answer[0]["text"])["status"] for answer in answers] == ["disabled"] * len(names)
        assert sorted(action["name"] for action in SnapshotSource().actions()) == sorted(names)

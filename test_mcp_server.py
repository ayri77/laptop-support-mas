"""Тести MCP-сервера. Інструменти викликаємо так само, як клієнт: через mcp.call_tool."""

import json

import pytest

import mcp_server
import tools_legacy
from laptop_source import DataSourceError, SnapshotSource
from mcp_server import _run_tool, mcp
from tools_legacy import MetricsInput

HOUR = {"start": "2026-11-21 14:00:00", "end": "2026-11-21 15:00:00"}


async def call(name: str, arguments: dict) -> dict:
    """Викликати інструмент і розібрати його відповідь."""
    result = await mcp.call_tool(name, arguments)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


class TestRunTool:
    def test_passes_source_and_checked_arguments(self):
        def function(source, start, end, metrics):
            return {"source": source, "start": start.isoformat(), "metrics": metrics}

        result = _run_tool(MetricsInput, function, **HOUR, metrics=[" CPU ", "cpu"])
        assert result == {"source": mcp_server.SOURCE, "start": "2026-11-21T14:00:00+01:00", "metrics": ["cpu"]}

    def test_bad_arguments(self):
        def function(source, **arguments):
            pytest.fail("Функцію не можна викликати з хибними аргументами")

        result = _run_tool(MetricsInput, function, start=HOUR["end"], end=HOUR["start"], metrics=[])
        assert result == {"error": "end: start не може бути пізніше за end"}

    def test_no_data_source(self):
        def function(source, **arguments):
            raise DataSourceError("Файлу metrics.json немає")

        assert _run_tool(MetricsInput, function, **HOUR) == {"error": "Файлу metrics.json немає"}

    def test_bug_is_not_hidden(self):
        def function(source, **arguments):
            raise KeyError("cpu")

        with pytest.raises(KeyError):
            _run_tool(MetricsInput, function, **HOUR)


class TestGetResourceMetrics:
    async def test_registered(self):
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        tool = tools["get_resource_metrics"]
        assert tool.inputSchema["required"] == ["start", "end"]
        assert all("description" in field for field in tool.inputSchema["properties"].values())

    async def test_same_answer_as_function(self):
        params = MetricsInput(**HOUR, metrics=["cpu", "ram"])
        expected = tools_legacy.resource_metrics(SnapshotSource(), params.start, params.end, params.metrics)
        assert await call("get_resource_metrics", {**HOUR, "metrics": ["cpu", "ram"]}) == expected

    async def test_all_metrics_by_default(self):
        assert {"cpu", "ram", "disk"} <= set(await call("get_resource_metrics", HOUR))

    async def test_no_samples_is_not_an_error(self):
        result = await call("get_resource_metrics", {"start": "2026-10-21 14:00:00", "end": "2026-10-21 15:00:00"})
        assert result["messages"] == ["За цей період даних немає"]
        assert "error" not in result

    async def test_unknown_metric(self):
        result = await call("get_resource_metrics", {**HOUR, "metrics": ["gpu"]})
        assert result == {"error": "metrics: Невідомі метрики: gpu. Допустимі метрики: cpu, ram, disk"}

    async def test_missing_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_server, "SOURCE", SnapshotSource(metrics_path=tmp_path / "metrics.json"))
        result = await call("get_resource_metrics", HOUR)
        assert set(result) == {"error"}
        assert "metrics.json" in result["error"]

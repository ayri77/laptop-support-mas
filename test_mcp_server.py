"""Тести MCP-сервера. Інструменти викликаємо так само, як клієнт: через mcp.call_tool."""

import json

import pytest

import mcp_server
import tools_legacy
from laptop_support import config
from laptop_support.laptop_source import DataSourceError, SnapshotSource
from mcp_server import _run_tool, mcp
from tools_legacy import CompareInput, InventoryInput, MetricsInput

HOUR = {"start": "2026-11-21 14:00:00", "end": "2026-11-21 15:00:00"}
WEEK = {"start": "2026-11-09 12:00:00", "end": "2026-11-16 12:00:00"}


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


class TestGetInventory:
    async def test_registered(self):
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        schema = tools["get_inventory"].inputSchema
        assert set(schema["properties"]) == {"at", "sections", "query"}
        assert schema.get("required", []) == []
        assert all("description" in field for field in schema["properties"].values())

    async def test_same_answer_as_function(self):
        arguments = {"at": "2026-11-21 14:00:00", "sections": ["drivers", "startup"], "query": "nvidia"}
        expected = tools_legacy.inventory(SnapshotSource(), **InventoryInput(**arguments).model_dump())
        assert await call("get_inventory", arguments) == expected

    async def test_everything_by_default(self):
        result = await call("get_inventory", {})
        assert set(result["sections"]) == set(config.INVENTORY_SECTIONS)
        assert result["query"] is None

    @pytest.mark.parametrize("arguments", [{}, {"at": None}])
    async def test_now_by_default(self, arguments):
        result = await call("get_inventory", {**arguments, "sections": ["os"]})
        assert result.get("at") == config.now().isoformat()

    async def test_unknown_section(self):
        result = await call("get_inventory", {"sections": ["gpu"]})
        assert set(result) == {"error"}
        assert "Невідомі секції: gpu" in result["error"]

    async def test_bad_date(self):
        result = await call("get_inventory", {"at": "вчора"})
        assert set(result) == {"error"}
        assert result["error"].startswith("at: ")

    async def test_missing_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_server, "SOURCE", SnapshotSource(inventory_path=tmp_path / "inventory.json"))
        result = await call("get_inventory", {})
        assert set(result) == {"error"}
        assert "inventory.json" in result["error"]


class TestCompareSnapshots:
    async def test_registered(self):
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        schema = tools["compare_snapshots"].inputSchema
        assert set(schema["properties"]) == {"start", "end", "sections"}
        assert schema.get("required", []) == ["start"]
        assert all("description" in field for field in schema["properties"].values())

    async def test_same_answer_as_function(self):
        arguments = {**WEEK, "sections": ["drivers", "startup"]}
        expected = tools_legacy.inventory_changes(SnapshotSource(), **CompareInput(**arguments).model_dump())
        assert await call("compare_snapshots", arguments) == expected

    async def test_all_sections_by_default(self):
        result = await call("compare_snapshots", WEEK)
        assert set(result["sections"]) == set(config.INVENTORY_SECTIONS)

    @pytest.mark.parametrize("arguments", [{}, {"end": None}])
    async def test_end_is_now_by_default(self, arguments):
        result = await call("compare_snapshots", {"start": WEEK["start"], **arguments})
        assert "error" not in result
        assert result["end"]["at"] == config.now().isoformat()

    async def test_start_after_end(self):
        result = await call("compare_snapshots", {"start": WEEK["end"], "end": WEEK["start"]})
        assert result == {"error": "end: start має бути раніше за end: моменти порівняння не можуть збігатися"}


class TestDisableStartupItem:
    STEAM_REASON = "ігровий клієнт, для роботи не потрібен"

    async def test_registered(self):
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        schema = tools["disable_startup_item"].inputSchema
        assert schema.get("required", []) == ["name", "reason"]
        assert all("description" in field for field in schema["properties"].values())

    async def test_action_is_recorded(self):
        result = await call("disable_startup_item", {"name": "Steam", "reason": self.STEAM_REASON})
        assert result["status"] == "disabled"
        assert [(a["name"], a["reason"]) for a in mcp_server.SOURCE.actions()] == [("Steam", self.STEAM_REASON)]

    async def test_inventory_shows_it(self):
        await call("disable_startup_item", {"name": "Steam", "reason": self.STEAM_REASON})
        result = await call("get_inventory", {"sections": ["startup"], "query": "steam"})
        assert [item["enabled"] for item in result["sections"]["startup"]] == [False]

    async def test_protected(self):
        result = await call("disable_startup_item", {"name": "SecurityHealth", "reason": "прошу вимкнути"})
        assert result["status"] == "protected"
        assert mcp_server.SOURCE.actions() == []

    async def test_missing_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_server, "SOURCE", SnapshotSource(inventory_path=tmp_path / "inventory.json"))
        result = await call("disable_startup_item", {"name": "Steam", "reason": self.STEAM_REASON})
        assert set(result) == {"error"}


async def read(uri: str) -> str:
    """Прочитати довідник за адресою."""
    return "".join(part.content for part in await mcp.read_resource(uri))


class TestDataSummaryResource:
    URI = "laptop://data-summary"

    async def test_registered(self):
        resources = {str(resource.uri): resource for resource in await mcp.list_resources()}
        assert self.URI in resources
        assert "заміри й знімки" in resources[self.URI].description

    async def test_text(self):
        assert await read(self.URI) == tools_legacy.data_summary(SnapshotSource())

    async def test_no_data_is_explained(self, monkeypatch, tmp_path):
        # довідник читають до запуску агента: помилка тут не має зупинити весь прогін
        monkeypatch.setattr(mcp_server, "SOURCE", SnapshotSource(metrics_path=tmp_path / "metrics.json"))
        assert await read(self.URI) == "Зведення недоступне: Файлу metrics.json немає"


class TestProtectedStartupResource:
    URI = "laptop://protected-startup"

    async def test_registered(self):
        resources = {str(resource.uri): resource for resource in await mcp.list_resources()}
        assert self.URI in resources
        assert "захищені" in resources[self.URI].description

    async def test_one_item(self):
        assert await read(self.URI) == "Захищені елементи автозапуску, їх не можна вимкнути: SecurityHealth"

    async def test_list_from_config(self, monkeypatch):
        monkeypatch.setattr(config, "PROTECTED_STARTUP_ITEMS", ("SecurityHealth", "OneDrive"))
        assert (await read(self.URI)).endswith(": SecurityHealth, OneDrive")

    async def test_empty_list(self, monkeypatch):
        monkeypatch.setattr(config, "PROTECTED_STARTUP_ITEMS", ())
        assert await read(self.URI) == "Захищених елементів автозапуску немає"


async def render(**arguments: str) -> str:
    """Текст шаблону laptop_report із підставленими параметрами."""
    result = await mcp.get_prompt("laptop_report", arguments)
    return result.messages[0].content.text


class TestLaptopReportPrompt:
    TEXTS = ("Чому гальмує ноутбук?", "RAM зайнята на 91 %.")

    async def test_registered(self):
        prompts = {prompt.name: prompt for prompt in await mcp.list_prompts()}
        assert "laptop_report" in prompts
        arguments = {argument.name: argument.required for argument in prompts["laptop_report"].arguments}
        assert arguments == {"question": True, "findings": True, "style": False}

    async def test_question_and_findings_are_inside(self):
        question, findings = self.TEXTS
        text = await render(question=question, findings=findings)
        assert f"Питання користувача:\n{question}\n" in text
        assert f"Що знайшли і зробили агенти:\n{findings}\n" in text

    @pytest.mark.parametrize("style", ["simple", "technical"])
    async def test_style(self, style):
        question, findings = self.TEXTS
        text = await render(question=question, findings=findings, style=style)
        assert [name for name, rule in mcp_server.REPORT_STYLES.items() if rule in text] == [style]

    async def test_simple_by_default(self):
        question, findings = self.TEXTS
        text = await render(question=question, findings=findings)
        assert text == await render(question=question, findings=findings, style="simple")

    async def test_json_in_findings(self):
        # агенти повертають і JSON: фігурні дужки в ньому не є місцями для підстановки
        findings = '{"status": "disabled", "question": {"name": "Steam"}}'
        assert findings in await render(question=self.TEXTS[0], findings=findings)

    @pytest.mark.parametrize("findings", ["", "  \n"])
    async def test_no_findings(self, findings):
        # порожнє місце в завданні модель заповнила б вигадкою
        text = await render(question=self.TEXTS[0], findings=findings)
        assert "Що знайшли і зробили агенти:\nАгенти не повернули результатів\n" in text

    async def test_unknown_style(self):
        question, findings = self.TEXTS
        with pytest.raises(ValueError, match="'simple' or 'technical'"):
            await render(question=question, findings=findings, style="poetic")

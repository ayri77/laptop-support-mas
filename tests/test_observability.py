"""Трасування LangSmith: коли вмикається і що саме йде в сервіс. Мережі немає: замість неї підробне з'єднання."""

import json
import re
from unittest.mock import MagicMock

import langsmith
import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langsmith.utils import tracing_is_enabled

import observability
from laptop_support import config
from laptop_support.llm import ConfigError
from mas_langgraph import MASState, new_state, thread
from observability import flush_tracing, hide_personal_data, run_label, setup_tracing, traced


@pytest.fixture(autouse=True)
def reset_langsmith():
    """setup_tracing змінює налаштування всього процесу: після тесту повертаємо як було."""
    yield
    langsmith.configure(client=None, enabled=None, project_name=None)


@pytest.fixture
def sent(monkeypatch):
    """Усе, що клієнт LangSmith намагався надіслати, одним текстом."""
    session = MagicMock()

    def client(**kwargs):
        return langsmith.Client(**kwargs, session=session, auto_batch_tracing=False)

    monkeypatch.setattr(observability, "Client", client)

    def bodies() -> str:
        flush_tracing()
        found = [call.kwargs.get("data") for call in session.request.call_args_list]
        texts = [body.decode() if isinstance(body, bytes) else body for body in found if body]
        # ensure_ascii=False: щоб українські літери були літерами, а не кодами
        return "\n".join(json.dumps(json.loads(text), ensure_ascii=False) for text in texts)

    return bodies


@pytest.fixture
def tracing_on(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")


class TestHidePersonalData:
    def test_email(self):
        assert hide_personal_data("Власник: olena.demo@example.com") == "Власник: [EMAIL_REDACTED]"

    def test_ordinary_text(self):
        assert hide_personal_data("RAM 91 %") == "RAM 91 %"


class TestTraced:
    def test_label_has_name_and_time(self):
        assert re.fullmatch(r"both \d\d\.\d\d \d\d:\d\d:\d\d", run_label("both"))

    async def test_run_is_easy_to_find(self, tracing_on, sent):
        setup_tracing()

        async def agent(state: MASState) -> dict:
            return {"results": ["готово"]}

        graph = StateGraph(MASState).add_node("agent", agent).add_edge(START, "agent").compile()
        await graph.ainvoke(new_state("Привіт"), traced(thread("both"), "both 26.12 14:47:06", "demo", "both"))

        records = [json.loads(line) for line in sent().splitlines()]
        [root] = [one for one in records if one.get("name") and not one.get("parent_run_id") and "start_time" in one][
            :1
        ]
        assert root["name"] == "both 26.12 14:47:06"
        assert set(root["tags"]) == {"demo", "both"}  # порядок міток LangChain не зберігає
        assert root["extra"]["metadata"]["thread_id"] == "both 26.12 14:47:06"


class TestSetupTracing:
    @pytest.mark.parametrize("value", ["", "false"])
    def test_off(self, monkeypatch, value):
        monkeypatch.setenv("LANGSMITH_TRACING", value)
        assert setup_tracing() is False
        assert tracing_is_enabled() is False

    def test_off_means_off(self, monkeypatch):
        # стара змінна LangChain теж вмикає трасування, але без нашого клієнта: дані пішли б неприхованими
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        assert setup_tracing() is False
        assert tracing_is_enabled() is False

    def test_no_key(self, monkeypatch):
        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        with pytest.raises(ConfigError, match="LANGSMITH_API_KEY"):
            setup_tracing()

    def test_on(self, tracing_on, sent):
        assert setup_tracing() is True
        assert tracing_is_enabled() is True

    def test_settings_from_env_file(self, sent):
        config.ENV_PATH.write_text("LANGSMITH_TRACING=true\nLANGSMITH_API_KEY=test-key\n", encoding="utf-8")
        assert setup_tracing() is True

    @pytest.mark.parametrize(("name", "project"), [("", "laptop-support-mas"), ("мій", "мій")])
    async def test_project(self, tracing_on, sent, monkeypatch, name, project):
        monkeypatch.setenv("LANGSMITH_PROJECT", name)
        setup_tracing()
        await self.run_graph("Привіт")
        assert f'"session_name": "{project}"' in sent()

    async def test_personal_data_stays_here(self, tracing_on, sent):
        setup_tracing()
        final = await self.run_graph("Власник: olena.demo@example.com")
        assert "[EMAIL_REDACTED]" in sent()
        assert "olena" not in sent()
        assert "olena" in final["results"][0]  # у самій системі дані лишилися як були

    async def run_graph(self, text: str) -> dict:
        """Граф з одного вузла: text є і в питанні, і у відповіді, і в підсумку агента."""

        async def agent(state: MASState) -> dict:
            return {"messages": [AIMessage([{"type": "text", "text": text}])], "results": [text]}

        graph = StateGraph(MASState).add_node("agent", agent).add_edge(START, "agent").compile()
        return await graph.ainvoke(new_state(text))

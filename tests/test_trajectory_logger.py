"""Специфікація траєкторії (крок 2.6). Без моделі й мережі."""

import json
from datetime import datetime

import pytest
from fakes import EventModel, calls, double
from langchain_core.messages import AIMessage, ToolMessage

from mas_langgraph import RouteDecision, build_graph, make_agent_node, new_state
from react_agent import build_react_agent, run_react_agent
from trajectory_logger import logged, model_step, record_steps, tool_step

USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


class TestModelStep:
    def test_text_answer(self):
        assert model_step(AIMessage("Заважав Steam", usage_metadata=USAGE)) == {
            "type": "model",
            "text": "Заважав Steam",
            "calls": [],
            "usage": USAGE,
        }

    def test_tool_calls(self):
        # від виклику лишаємо назву й аргументи; службовий id у журналі не потрібен
        message = AIMessage(
            "",
            tool_calls=[
                {"name": "get_inventory", "args": {"sections": ["startup"]}, "id": "1"},
                {"name": "search_knowledge", "args": {"query": "Steam"}, "id": "2"},
            ],
        )
        assert model_step(message)["calls"] == [
            {"tool": "get_inventory", "args": {"sections": ["startup"]}},
            {"tool": "search_knowledge", "args": {"query": "Steam"}},
        ]

    def test_blocks_become_text(self):
        # Responses API повертає список блоків: у журналі має бути рядок
        message = AIMessage([{"type": "reasoning", "summary": []}, {"type": "text", "text": "Готово"}])
        assert model_step(message)["text"] == "Готово"

    def test_unknown_usage(self):
        assert model_step(AIMessage("Готово"))["usage"] is None

    def test_json_ready(self):
        json.dumps(model_step(AIMessage("Готово", usage_metadata=USAGE)))


class TestToolStep:
    def test_success(self):
        message = ToolMessage("знайдено 4 елементи", name="get_inventory", tool_call_id="1")
        assert tool_step(message, {"sections": ["startup"]}) == {
            "type": "tool",
            "tool": "get_inventory",
            "args": {"sections": ["startup"]},
            "status": "success",
            "output": "знайдено 4 елементи",
        }

    def test_error_status(self):
        message = ToolMessage("немає такої секції", name="get_inventory", tool_call_id="1", status="error")
        assert tool_step(message, {})["status"] == "error"

    def test_blocks_become_text(self):
        # інструменти MCP повертають список блоків
        message = ToolMessage([{"type": "text", "text": "готово"}], name="get_inventory", tool_call_id="1")
        assert tool_step(message, {})["output"] == "готово"


def react_agent():
    """Справжній ReAct-цикл: модель викликає double, а потім відповідає."""
    return build_react_agent(EventModel(responses=[calls(2), AIMessage("буде 4")]), [double], "промпт")


class TestRecordSteps:
    async def test_model_and_tool_calls_in_order(self):
        with record_steps("diagnostician") as steps:
            await run_react_agent(react_agent(), "подвой 2")
        assert [(step["type"], step["node"]) for step in steps] == [
            ("model", "model"),
            ("tool", "tools"),
            ("model", "model"),
        ]
        assert {step["agent_name"] for step in steps} == {"diagnostician"}
        assert (steps[1]["tool"], steps[1]["args"], steps[1]["output"]) == ("double", {"x": 2}, "4")

    async def test_time(self):
        with record_steps("diagnostician") as steps:
            await run_react_agent(react_agent(), "подвой 2")
        for step in steps:
            assert datetime.fromisoformat(step["timestamp"]).tzinfo is not None
            assert step["duration_ms"] >= 0

    async def test_nothing_recorded_after_block(self):
        with record_steps("diagnostician") as steps:
            pass
        await run_react_agent(react_agent(), "подвой 2")
        assert steps == []

    async def test_model_error_is_recorded(self):
        class BrokenModel(EventModel):
            def _generate(self, *args, **kwargs):
                raise RuntimeError("немає зв'язку")

        with record_steps("diagnostician") as steps, pytest.raises(RuntimeError):
            await BrokenModel(responses=[]).ainvoke("питання")
        assert (steps[0]["type"], steps[0]["error"]) == ("model", 'RuntimeError("немає зв\'язку")')


class TestLogged:
    async def test_adds_trajectory_to_update(self):
        node = make_agent_node("diagnostician", react_agent())
        update = await logged("diagnostician", node)(new_state("подвой 2"))
        assert update["results"] == ["diagnostician: буде 4"]
        assert [step["type"] for step in update["trajectory"]] == ["model", "tool", "model"]
        assert {step["agent_name"] for step in update["trajectory"]} == {"diagnostician"}

    async def test_node_gets_state(self):
        seen = []

        async def node(state):
            seen.append(state)
            return {}

        state = new_state("питання")
        assert await logged("general", node)(state) == {"trajectory": []}
        assert seen == [state]


class TestGraphTrajectory:
    async def test_every_node_is_logged(self):
        """Супервізор, агент і finish: усі кроки в одному журналі, по порядку."""
        router = EventModel(responses=[AIMessage("diagnostician"), AIMessage("finish")])
        writer = EventModel(responses=[AIMessage("Буде 4")])

        async def decide(state):
            return RouteDecision(action=(await router.ainvoke("куди?")).text, reasoning="тому що")

        async def finish(state):
            return {"messages": [await writer.ainvoke("відповідь")], "completed": True}

        agents = {"diagnostician": make_agent_node("diagnostician", react_agent())}
        final = await build_graph(decide, agents, finish).ainvoke(new_state("подвой 2"))
        assert [(step["agent_name"], step["node"]) for step in final["trajectory"]] == [
            ("supervisor", "supervisor"),
            ("diagnostician", "diagnostician/model"),
            ("diagnostician", "diagnostician/tools"),
            ("diagnostician", "diagnostician/model"),
            ("supervisor", "supervisor"),
            ("finish", "finish"),
        ]

"""Специфікація ReAct-циклу агентів (крок 2.2). Замість моделі — сценарій готових відповідей."""

import time

import pytest
from fakes import ScriptedModel, calls, double
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END

import config
from react_agent import ReactState, after_guard, build_react_agent


def start(**changes) -> ReactState:
    """Стан на початку роботи агента."""
    return {
        "messages": [HumanMessage("питання")],
        "steps": 0,
        "started_at": time.monotonic(),
        "stop_reason": None,
        **changes,
    }


class TestAfterGuard:
    def test_tool_calls_go_to_tools(self):
        assert after_guard(start(messages=[HumanMessage("питання"), calls(1)])) == "tools"

    def test_answer_ends(self):
        assert after_guard(start(messages=[HumanMessage("питання"), AIMessage("готово")])) == END

    @pytest.mark.parametrize("reason", ["loop", "timeout", "step_limit"])
    def test_stop_wins_over_tool_calls(self, reason):
        assert after_guard(start(messages=[HumanMessage("питання"), calls(1)], stop_reason=reason)) == END


class TestBuildReactAgent:
    async def run(self, *answers, **changes):
        model = ScriptedModel(*answers)
        state = await build_react_agent(model, [double], "Ти діагност").ainvoke(start(**changes))
        return model, state

    async def test_model_knows_tools(self):
        model, _ = await self.run(AIMessage("готово"))
        assert model.bound == ["double"]

    async def test_answer_without_tools(self):
        _, state = await self.run(AIMessage("готово"))
        assert [m.text for m in state["messages"]] == ["питання", "готово"]
        assert (state["steps"], state["stop_reason"]) == (1, None)

    async def test_tool_result_returns_to_model(self):
        model, state = await self.run(calls(21), AIMessage("42"))
        assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
        assert model.seen[1][-1].content == "42"
        assert state["steps"] == 2

    async def test_system_prompt_only_in_request(self):
        # модель бачить промпт у кожному запиті рівно один раз, а в стані його немає
        model, state = await self.run(calls(1), AIMessage("готово"))
        for request in model.seen:
            assert request[0] == SystemMessage("Ти діагност")
            assert sum(isinstance(m, SystemMessage) for m in request) == 1
        assert not any(isinstance(m, SystemMessage) for m in state["messages"])

    async def test_loop_is_stopped(self):
        # другий такий самий виклик уже не виконується, модель більше не питаємо
        model, state = await self.run(calls(1), calls(1), AIMessage("зайва відповідь"))
        assert state["stop_reason"] == "loop"
        assert len(model.seen) == 2
        assert sum(isinstance(m, ToolMessage) for m in state["messages"]) == 1

    async def test_timeout(self):
        _, state = await self.run(calls(1), started_at=time.monotonic() - config.AGENT_TIMEOUT_S - 1)
        assert state["stop_reason"] == "timeout"

    async def test_step_limit_before_langgraph_limit(self):
        # справжня межа з config: зупиняє guard, а не помилка GraphRecursionError
        model, state = await self.run(*(calls(n) for n in range(config.AGENT_MAX_STEPS + 1)))
        assert state["stop_reason"] == "step_limit"
        assert state["steps"] == len(model.seen) == config.AGENT_MAX_STEPS

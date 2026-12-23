"""Специфікація графа для демонстрації (крок 1.6в). Замість моделі — сценарій готових відповідей."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from demo_mcp import build_agent


@tool
async def double(x: int) -> int:
    """Подвоїти число."""
    return x * 2


class ScriptedModel:
    """Повертає заготовлені відповіді по черзі й запам'ятовує, що їй передали."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bound = []
        self.seen = []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        return self.answers.pop(0)


def calls(*numbers) -> AIMessage:
    """Відповідь моделі з викликами double для кожного числа."""
    return AIMessage("", tool_calls=[{"name": "double", "args": {"x": n}, "id": f"id-{n}"} for n in numbers])


class TestBuildAgent:
    async def run(self, *answers):
        model = ScriptedModel(*answers)
        state = await build_agent(model, [double]).ainvoke({"messages": [HumanMessage("питання")]})
        return model, state["messages"]

    async def test_model_knows_tools(self):
        model, _ = await self.run(AIMessage("готово"))
        assert model.bound == ["double"]

    async def test_answer_without_tools(self):
        model, messages = await self.run(AIMessage("готово"))
        assert [m.text for m in messages] == ["питання", "готово"]
        assert len(model.seen) == 1

    async def test_tool_result_returns_to_model(self):
        model, messages = await self.run(calls(21), AIMessage("42"))
        assert [type(m) for m in messages] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
        assert model.seen[1][-1].content == "42"

    async def test_several_rounds(self):
        model, messages = await self.run(calls(1, 2), calls(3), AIMessage("готово"))
        assert [m.content for m in messages if isinstance(m, ToolMessage)] == ["2", "4", "6"]
        assert len(model.seen) == 3

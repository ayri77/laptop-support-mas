"""Специфікація каркаса MAS (крок 2.1). Без моделі й мережі."""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from mas_langgraph import MASState, RouteDecision, new_state


class TestRouteDecision:
    @pytest.mark.parametrize("action", ["diagnostician", "optimizer", "researcher", "general", "finish"])
    def test_allowed_actions(self, action):
        decision = RouteDecision(action=action, reasoning="тому що")
        assert (decision.action, decision.reasoning) == (action, "тому що")

    @pytest.mark.parametrize("action", ["billing", "supervisor", "", None])
    def test_unknown_action(self, action):
        with pytest.raises(ValidationError):
            RouteDecision(action=action, reasoning="тому що")

    @pytest.mark.parametrize("fields", [{"action": "general"}, {"reasoning": "тому що"}])
    def test_both_fields_required(self, fields):
        with pytest.raises(ValidationError):
            RouteDecision(**fields)

    def test_model_sees_descriptions(self):
        # описи полів потрапляють у схему, яку отримує модель
        properties = RouteDecision.model_json_schema()["properties"]
        assert set(properties) == {"action", "reasoning"}
        assert all(properties[name].get("description") for name in properties)


class TestNewState:
    def test_question_is_first_message(self):
        [message] = new_state("Чому гальмує?")["messages"]
        assert isinstance(message, HumanMessage)
        assert message.text == "Чому гальмує?"

    def test_other_fields_are_reset(self):
        state = new_state("питання")
        del state["messages"]
        assert state == {
            "current_agent": "",
            "results": [],
            "step_count": 0,
            "completed": False,
            "plan": [],
            "current_step": 0,
            "trajectory": [],
            "pending_approval": False,
        }

    def test_lists_are_not_shared(self):
        new_state("перше")["results"].append("зайве")
        assert new_state("друге")["results"] == []

    async def test_second_question_in_same_thread(self):
        # розмова й журнал накопичуються, а підсумки агентів для нового питання починаються з нуля
        def agent(state: MASState) -> dict:
            return {"results": [*state["results"], "general: ок"], "trajectory": [{"agent_name": "general"}]}

        builder = StateGraph(MASState)
        builder.add_node("agent", agent)
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        thread = {"configurable": {"thread_id": "1"}}

        await graph.ainvoke(new_state("перше"), thread)
        state = await graph.ainvoke(new_state("друге"), thread)
        assert [m.text for m in state["messages"]] == ["перше", "друге"]
        assert state["results"] == ["general: ок"]
        assert len(state["trajectory"]) == 2

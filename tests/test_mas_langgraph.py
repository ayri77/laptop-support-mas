"""Специфікація каркаса MAS (крок 2.1). Без моделі й мережі."""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

import config
from mas_langgraph import MASState, RouteDecision, make_supervisor, new_state, route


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


class Decisions:
    """Замість моделі: віддає одну й ту саму дію і запам'ятовує, який стан їй показали."""

    def __init__(self, action: str):
        self.action = action
        self.seen: list[MASState] = []

    async def __call__(self, state: MASState) -> RouteDecision:
        self.seen.append(state)
        return RouteDecision(action=self.action, reasoning="тому що")


def state_after(step_count: int) -> MASState:
    """Стан, у якому вже викликано step_count агентів."""
    return {**new_state("Чому гальмує?"), "step_count": step_count}


class TestSupervisor:
    @pytest.mark.parametrize("action", ["diagnostician", "optimizer", "researcher", "general"])
    async def test_agent_chosen(self, action):
        update = await make_supervisor(Decisions(action))(state_after(0))
        assert update["current_agent"] == action
        assert update["step_count"] == 1

    async def test_counter_grows_from_state(self):
        update = await make_supervisor(Decisions("optimizer"))(state_after(2))
        assert update["step_count"] == 3

    async def test_finish_is_not_an_agent_call(self):
        # finish — не агент, лічильник лишається як був
        update = await make_supervisor(Decisions("finish"))(state_after(2))
        assert update["current_agent"] == "finish"
        assert update.get("step_count", 2) == 2

    async def test_decide_sees_whole_state(self):
        decide = Decisions("general")
        state = state_after(1)
        await make_supervisor(decide)(state)
        assert decide.seen == [state]

    async def test_last_allowed_call(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_AGENT_CALLS", 3)
        update = await make_supervisor(Decisions("general"))(state_after(2))
        assert update["current_agent"] == "general"
        assert update["step_count"] == 3

    @pytest.mark.parametrize("step_count", [3, 4])
    async def test_limit_finishes_without_asking(self, monkeypatch, step_count):
        # межу вичерпано: модель не питаємо взагалі, це зайві токени
        monkeypatch.setattr(config, "MAX_AGENT_CALLS", 3)
        decide = Decisions("diagnostician")
        update = await make_supervisor(decide)(state_after(step_count))
        assert update["current_agent"] == "finish"
        assert update.get("step_count", step_count) == step_count
        assert decide.seen == []

    async def test_state_not_changed_in_place(self):
        # стан оновлює LangGraph за тим, що повернув вузол
        state = state_after(1)
        await make_supervisor(Decisions("general"))(state)
        assert state == {**state_after(1), "messages": state["messages"]}


class TestRoute:
    @pytest.mark.parametrize("name", ["diagnostician", "optimizer", "researcher", "general", "finish"])
    def test_follows_supervisor(self, name):
        assert route({**new_state("Чому гальмує?"), "current_agent": name}) == name

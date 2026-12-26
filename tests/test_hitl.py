"""Підтвердження людиною: пауза, три відповіді, черга з кількох дій. Без моделі й MCP-сервера."""

import pytest
from langchain_core.tools import tool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from hitl import (
    APPROVED,
    REJECTED,
    add_proposals,
    collect_proposals,
    make_approval_gate,
    parse_decision,
    propose,
    undecided,
)
from laptop_support.laptop_source import SnapshotSource
from laptop_support.mcp_client import laptop_session
from mas_langgraph import MASState, new_state, thread
from trajectory_logger import logged

T1 = thread("t1")


def action(name: str) -> dict:
    """Запропонована дія в тому вигляді, в якому виклик інструмента приходить від моделі."""
    args = {"name": name, "reason": "зайве"}
    return {"name": "disable_startup_item", "args": args, "id": f"id-{name}", "type": "tool_call"}


class TestProposals:
    def test_collected_in_order(self):
        with collect_proposals() as proposed:
            propose(action("Steam"))
            propose(action("Docker Desktop"))
        assert proposed == [action("Steam"), action("Docker Desktop")]

    def test_nobody_collects(self):
        # дія, про яку ніхто не спитає людину, не має зникнути мовчки
        with pytest.raises(LookupError):
            propose(action("Steam"))


class TestAddProposals:
    def names(self, calls: list[dict]) -> list[str]:
        return [call["args"]["name"] for call in calls]

    def test_different_items(self):
        assert self.names(add_proposals([action("Steam")], [action("OneDrive")])) == ["Steam", "OneDrive"]

    def test_repeated_in_a_later_step(self):
        # справжній випадок 26.12: на кроці 4 модель ще раз запропонувала Steam, лише з іншим поясненням
        again = action("Steam")
        again["args"]["reason"] = "можна запускати вручну"
        result = add_proposals([action("Steam")], [again, action("Docker Desktop")])
        assert self.names(result) == ["Steam", "Docker Desktop"]
        assert result[0]["args"]["reason"] == "зайве"  # лишається перша пропозиція

    def test_repeated_in_one_step(self):
        assert self.names(add_proposals([], [action("Steam"), action("Steam")])) == ["Steam"]

    def test_letter_case_does_not_matter(self):
        assert self.names(add_proposals([action("Steam")], [action("steam")])) == ["Steam"]

    def test_nothing_new(self):
        assert self.names(add_proposals([action("Steam")], [])) == ["Steam"]

    def test_lists_are_not_changed(self):
        earlier, new = [action("Steam")], [action("OneDrive")]
        add_proposals(earlier, new)
        assert (self.names(earlier), self.names(new)) == (["Steam"], ["OneDrive"])


class TestUndecided:
    def names(self, *names: str) -> list[dict]:
        return [action(name) for name in names]

    def test_decided_is_removed(self):
        assert undecided(self.names("Steam", "OneDrive"), self.names("Steam")) == self.names("OneDrive")

    def test_other_reason_and_letter_case(self):
        # модель щоразу пише інше пояснення, а назву може написати з малої літери
        again = action("steam")
        again["args"]["reason"] = "можна запускати вручну"
        assert undecided([again], self.names("Steam")) == []

    def test_nothing_decided(self):
        assert undecided(self.names("Steam", "OneDrive"), []) == self.names("Steam", "OneDrive")

    def test_lists_are_not_changed(self):
        proposed, decided = self.names("Steam"), self.names("Steam")
        undecided(proposed, decided)
        assert (proposed, decided) == (self.names("Steam"), self.names("Steam"))


class TestParseDecision:
    @pytest.mark.parametrize(
        ("text", "decision"),
        [
            ("так", {"action": "approve"}),
            (" Так ", {"action": "approve"}),
            ("ні", {"action": "reject", "reason": ""}),
            ("ні граю щовечора", {"action": "reject", "reason": "граю щовечора"}),
            ("зміни Docker Desktop", {"action": "edit", "args": {"name": "Docker Desktop"}}),
            ("зміни на OneDrive", {"action": "edit", "args": {"name": "OneDrive"}}),
        ],
    )
    def test_clear_answer(self, text, decision):
        assert parse_decision(text) == decision

    @pytest.mark.parametrize("text", ["", "може", "зміни", "такий"])
    def test_unclear_answer(self, text):
        assert parse_decision(text) is None


class TestRealTool:
    async def test_edited_args_reach_the_server(self):
        """Справжній disable_startup_item з MCP-сервера: виклик із черги він приймає як є."""
        async with laptop_session() as session:
            builder = StateGraph(MASState)
            builder.add_node(
                "approval_gate", logged("approval_gate", make_approval_gate(await load_mcp_tools(session)))
            )
            graph = builder.add_edge(START, "approval_gate").compile(checkpointer=InMemorySaver())
            proposed = {"pending_approval": True, "pending_actions": [action("Steam")]}
            await graph.ainvoke({**new_state("Вимкни зайве"), **proposed}, T1)
            decision = {"action": "edit", "args": {"name": "Docker Desktop"}}
            state = await graph.ainvoke(Command(resume=decision), T1)
        assert "disabled" in state["results"][0]
        assert [done["name"] for done in SnapshotSource().actions()] == ["Docker Desktop"]


class TestApprovalGate:
    @pytest.fixture
    def disabled(self) -> list[str]:
        """Що справді вимкнено."""
        return []

    @pytest.fixture
    def graph(self, disabled):
        """Граф з одного вузла: повторює його, поки в черзі є дії."""

        @tool
        async def disable_startup_item(name: str, reason: str) -> str:
            """Вимкнути елемент автозапуску."""
            disabled.append(name)
            return f"{name} disabled, reason: {reason}"

        builder = StateGraph(MASState)
        builder.add_node("approval_gate", logged("approval_gate", make_approval_gate([disable_startup_item])))
        builder.add_edge(START, "approval_gate")
        builder.add_conditional_edges(
            "approval_gate",
            lambda state: "approval_gate" if state["pending_approval"] else END,
            ["approval_gate", END],
        )
        return builder.compile(checkpointer=InMemorySaver())

    async def start(self, graph, *names: str) -> dict:
        """Дійти до першої паузи з такими діями в черзі."""
        proposed = {"pending_approval": True, "pending_actions": [action(name) for name in names]}
        return await graph.ainvoke({**new_state("Вимкни зайве"), "results": ["optimizer: план"], **proposed}, T1)

    async def answer(self, graph, **decision) -> dict:
        """Відповісти на паузу й працювати до наступної або до кінця."""
        return await graph.ainvoke(Command(resume=decision), T1)

    async def test_pause(self, graph, disabled):
        state = await self.start(graph, "Steam")
        [pause] = state["__interrupt__"]
        assert (pause.value["tool"], pause.value["args"]["name"]) == ("disable_startup_item", "Steam")
        assert disabled == []

    async def test_approve(self, graph, disabled):
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="approve")
        assert disabled == ["Steam"]
        assert state["results"][0] == "optimizer: план"
        assert APPROVED in state["results"][1]
        assert "Steam disabled" in state["results"][1]

    async def test_reject(self, graph, disabled):
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="reject", reason="граю щовечора")
        assert disabled == []
        assert REJECTED in state["results"][1]
        assert "Причина: граю щовечора" in state["results"][1]

    async def test_reject_without_reason(self, graph, disabled):
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="reject")
        assert disabled == []
        assert REJECTED in state["results"][1]
        assert "Причина" not in state["results"][1]

    async def test_edit(self, graph, disabled):
        # людина змінила лише name, тож reason лишається від агента
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="edit", args={"name": "Docker Desktop"})
        assert disabled == ["Docker Desktop"]
        # супервізор і finish бачать лише цей рядок: без старої назви вони вважали, що Steam ще чекає рішення
        assert "замість «Steam» погодив «Docker Desktop»" in state["results"][1]
        assert "Docker Desktop disabled, reason: зайве" in state["results"][1]

    @pytest.mark.parametrize("decision", [{"action": "aprove"}, {"action": ""}, {"comment": "так"}])
    async def test_unclear_answer_is_not_consent(self, graph, disabled, decision):
        await self.start(graph, "Steam")
        state = await self.answer(graph, **decision)
        assert disabled == []
        assert REJECTED in state["results"][1]

    async def test_queue_is_empty_after_answer(self, graph):
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="approve")
        assert state["pending_actions"] == []
        assert state["pending_approval"] is False

    @pytest.mark.parametrize("decision", [{"action": "approve"}, {"action": "reject"}])
    async def test_decision_is_remembered(self, graph, decision):
        await self.start(graph, "Steam", "OneDrive")
        state = await self.answer(graph, **decision)
        assert state["decided_actions"] == [action("Steam")]
        state = await self.answer(graph, **decision)
        assert state["decided_actions"] == [action("Steam"), action("OneDrive")]

    async def test_edit_decides_both(self, graph):
        # вирішено і про те, що пропонував агент, і про те, що людина вписала замість нього
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="edit", args={"name": "Skype"})
        assert [call["args"]["name"] for call in state["decided_actions"]] == ["Steam", "Skype"]

    async def test_each_action_is_asked_separately(self, graph, disabled):
        await self.start(graph, "Steam", "Docker Desktop")
        state = await self.answer(graph, action="reject")
        assert state["__interrupt__"][0].value["args"]["name"] == "Docker Desktop"
        state = await self.answer(graph, action="approve")
        assert disabled == ["Docker Desktop"]
        assert len(state["results"]) == 3  # план і по рядку на кожну дію

    async def test_decision_is_in_trajectory(self, graph):
        await self.start(graph, "Steam")
        state = await self.answer(graph, action="approve")
        assert [step["type"] for step in state["trajectory"]] == ["approval", "tool"]
        assert state["trajectory"][0]["decision"] == {"action": "approve"}

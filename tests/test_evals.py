"""Перевірка evals: чи правильно вони читають журнал. Без моделі."""

import json
from pathlib import Path

import pytest

from evals import SCENARIOS, agents_used, asked_items, disabled_items, tools_called

# справжній прогін 26.12, у якому про Steam спитали двічі
REAL_RUN = json.loads((Path(__file__).parent / "data" / "run_double_question.json").read_text(encoding="utf-8"))


def model(agent: str) -> dict:
    return {"agent_name": agent, "node": agent, "type": "model", "text": "", "calls": []}


def tool(agent: str, name: str, output: str = "{}", status: str = "success") -> dict:
    return {"agent_name": agent, "node": agent, "type": "tool", "tool": name, "status": status, "output": output}


class TestAgentsUsed:
    def test_real_run(self):
        assert agents_used(REAL_RUN) == ["optimizer"]

    def test_order_of_first_appearance(self):
        names = ["supervisor", "diagnostician", "supervisor", "optimizer", "approval_gate", "supervisor", "finish"]
        assert agents_used([model(name) for name in names]) == ["diagnostician", "optimizer"]

    def test_agent_called_twice(self):
        # супервізор може викликати агента ще раз: для сценарію важливо, хто працював, а не скільки разів
        names = ["researcher", "supervisor", "optimizer", "supervisor", "researcher"]
        assert agents_used([model(name) for name in names]) == ["researcher", "optimizer"]

    def test_blocked_request(self):
        assert agents_used([{"agent_name": "input_guard", "node": "input_guard", "type": "guard"}]) == []


class TestToolsCalled:
    def test_real_run(self):
        assert tools_called(REAL_RUN) == [
            "get_inventory",
            "search_knowledge",
            "disable_startup_item",
            "disable_startup_item",
        ]

    def test_question_to_human_is_not_a_call(self):
        # людина відмовила: запис approval є, а інструмент не запускався
        rejected = {
            "agent_name": "approval_gate",
            "node": "approval_gate",
            "type": "approval",
            "tool": "disable_startup_item",
            "args": {"name": "Steam", "reason": "зайве"},
            "decision": {"action": "reject"},
        }
        assert tools_called([model("optimizer"), rejected]) == []


class TestAskedItems:
    def test_real_run(self):
        assert asked_items(REAL_RUN) == ["Steam", "Steam", "Docker Desktop"]

    def test_nobody_was_asked(self):
        assert asked_items([model("general")]) == []


class TestDisabledItems:
    def test_real_run(self):
        # другий виклик для Steam повернув already_disabled: він нічого не змінив
        assert disabled_items(REAL_RUN) == ["Steam"]

    def test_other_tools_are_ignored(self):
        assert disabled_items([tool("researcher", "search_knowledge", "знайдено 3 фрагменти")]) == []

    def test_failed_call(self):
        # при помилці інструмент повертає текст, а не JSON
        failed = tool("approval_gate", "disable_startup_item", "Error: з'єднання втрачено", status="error")
        assert disabled_items([failed]) == []


class TestScenarios:
    def test_ids_are_unique(self):
        ids = [scenario.id for scenario in SCENARIOS]
        assert len(set(ids)) == len(ids)

    @pytest.mark.parametrize("kind", ["simple", "multi-step", "cross-agent", "rag", "hitl"])
    def test_every_required_kind(self, kind):
        assert kind in {scenario.kind for scenario in SCENARIOS}

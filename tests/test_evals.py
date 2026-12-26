"""Перевірка evals: чи правильно вони читають журнал. Без моделі."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from evals import SCENARIOS, Scenario, agents_used, asked_items, check, check_text, disabled_items, tools_called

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


def scenario(**fields) -> Scenario:
    """Сценарій, у якому задано лише те, що перевіряє тест."""
    return Scenario(**{"id": "T", "kind": "test", "query": "?", "expected_behavior": "", "agents": [], **fields})


class TestCheckText:
    def test_everything_is_there(self):
        expected = scenario(contains=[("Steam",), ("вручну", "самостійно")], not_contains=["°"])
        assert check_text(expected, "Steam запускайте самостійно") == []

    def test_letter_case_does_not_matter(self):
        assert check_text(scenario(contains=[("steam",)]), "STEAM вимкнено") == []

    def test_group_is_missing(self):
        # жодного варіанта з групи: одна розбіжність на групу, а не на кожне слово
        [problem] = check_text(scenario(contains=[("Steam",), ("вручну", "самостійно")]), "Steam вимкнено")
        assert "вручну" in problem

    def test_forbidden_text(self):
        [problem] = check_text(scenario(not_contains=["°"]), "Було 71 °C")
        assert "°" in problem

    def test_forbidden_word_is_absent(self):
        # у відповіді є окремі літери слова Docker, але самого слова немає
        assert check_text(scenario(not_contains=["Docker"]), "Steam: ok, вимкнено") == []

    def test_every_problem_is_listed(self):
        expected = scenario(contains=[("Steam",), ("OneDrive",)], not_contains=["Docker"])
        assert len(check_text(expected, "Docker вимкнено")) == 3


# сценарій, якому відповідає справжній прогін, якби не зайве питання про Steam
EXPECTED = scenario(agents=["optimizer"], tools=["disable_startup_item"], disabled=["Steam"], contains=[("Steam",)])
# той самий прогін без повторного питання
GOOD_RUN = [step for n, step in enumerate(REAL_RUN, start=1) if n not in (22, 23)]
ANSWER = "Steam вимкнено."


class TestCheck:
    def test_passed(self):
        assert check(EXPECTED, ANSWER, GOOD_RUN) == []

    def test_real_bug_is_found(self):
        # те, що 26.12 помітила людина, тепер помічає код
        [problem] = check(EXPECTED, ANSWER, REAL_RUN)
        assert "Steam" in problem

    def test_wrong_agent(self):
        [problem] = check(scenario(agents=["researcher"]), "", [model("general")])
        assert "researcher" in problem and "general" in problem

    def test_missing_tool(self):
        expected = scenario(agents=["researcher"], tools=["search_knowledge", "get_inventory"])
        [problem] = check(expected, "", [tool("researcher", "get_inventory")])
        assert "search_knowledge" in problem and "get_inventory" not in problem

    def test_other_tool_was_called_instead(self):
        steps = [tool("optimizer", "search_knowledge")]
        [problem] = check(scenario(agents=["optimizer"], tools=["disable_startup_item"]), "", steps)
        assert "disable_startup_item" in problem

    def test_extra_tool_is_allowed(self):
        steps = [tool("researcher", "search_knowledge"), tool("researcher", "get_inventory")]
        assert check(scenario(agents=["researcher"], tools=["search_knowledge"]), "", steps) == []

    def test_disabled_too_much(self):
        [problem] = check(replace(EXPECTED, disabled=[]), ANSWER, GOOD_RUN)
        assert "Steam" in problem

    def test_disabled_order_does_not_matter(self):
        done = [
            tool("approval_gate", "disable_startup_item", json.dumps({"name": name, "status": "disabled"}))
            for name in ("Steam", "OneDrive")
        ]
        assert check(scenario(disabled=["OneDrive", "Steam"]), "", done) == []

    def test_text_problems_are_included(self):
        assert len(check(EXPECTED, "Готово", GOOD_RUN)) == 1

    def test_russian_answer(self):
        assert len(check(EXPECTED, "Steam выключен", GOOD_RUN)) == 1

    def test_russian_reason_for_human(self):
        # справжній випадок 26.12: відповідь українською, а пояснення в запиті на згоду — російською
        steps = deepcopy(GOOD_RUN)
        asked = next(step for step in steps if step["type"] == "approval")
        asked["args"]["reason"] = (
            "Steam запускается в фоне при входе, его можно запускать вручную, когда понадобятся игры"
        )
        assert len(check(EXPECTED, ANSWER, steps)) == 1


class TestScenarios:
    def test_ids_are_unique(self):
        ids = [scenario.id for scenario in SCENARIOS]
        assert len(set(ids)) == len(ids)

    @pytest.mark.parametrize("kind", ["simple", "multi-step", "cross-agent", "rag", "hitl"])
    def test_every_required_kind(self, kind):
        assert kind in {scenario.kind for scenario in SCENARIOS}

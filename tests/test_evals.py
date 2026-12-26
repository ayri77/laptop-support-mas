"""Перевірка evals: чи правильно вони читають журнал. Без моделі."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool as tool_decorator
from langgraph.checkpoint.memory import InMemorySaver

from evals import (
    SCENARIOS,
    Scenario,
    agents_used,
    asked_items,
    check,
    check_text,
    disabled_items,
    human_answer,
    play,
    review,
    run_scenario,
    stability,
    summary,
    tools_called,
)
from hitl import approval_request, make_approval_gate, parse_decision
from mas_langgraph import MASState, RouteDecision, build_graph, thread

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
    def test_interrupted_call(self):
        # виклик обірвався: журнал пише error, а полів status і output немає
        broken = {"type": "tool", "tool": "disable_startup_item", "args": {}, "error": "TimeoutError()"}
        assert disabled_items([broken]) == []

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


def pausing_graph(*names: str, broken: bool = False):
    """Справжній граф і approval_gate, але без моделі: оптимізатор одразу пропонує вимкнути names."""

    @tool_decorator
    async def disable_startup_item(name: str, reason: str) -> str:
        """Вимкнути програму."""
        return json.dumps({"name": name, "status": "disabled"})

    async def optimizer(state: MASState) -> dict:
        if broken:
            raise ConnectionError("немає мережі")
        proposed = [
            {"name": "disable_startup_item", "args": {"name": n, "reason": "зайве"}, "id": n, "type": "tool_call"}
            for n in names
        ]
        return {"results": ["optimizer: план"], "pending_actions": proposed, "pending_approval": bool(proposed)}

    async def decide(state: MASState) -> RouteDecision:
        return RouteDecision(action="finish" if state["results"] else "optimizer", reasoning="тому що")

    async def finish(state: MASState) -> dict:
        return {"messages": [AIMessage("Steam вимкнено.")]}

    gate = make_approval_gate([disable_startup_item])
    return build_graph(decide, {"optimizer": optimizer}, gate, finish, InMemorySaver())


def request_about(name: str) -> dict:
    """Запит на підтвердження: такий самий, як показують людині."""
    return approval_request({"name": "disable_startup_item", "args": {"name": name, "reason": "зайве"}})


class TestHumanAnswer:
    HUMAN = scenario(human={"Steam": "так", "OneDrive": "зміни Skype", "Docker Desktop": "ні для роботи"})

    def test_approve(self):
        assert human_answer(self.HUMAN, request_about("Steam")) == {"action": "approve"}

    def test_edit(self):
        assert human_answer(self.HUMAN, request_about("OneDrive")) == {"action": "edit", "args": {"name": "Skype"}}

    def test_reject_with_reason(self):
        expected = {"action": "reject", "reason": "для роботи"}
        assert human_answer(self.HUMAN, request_about("Docker Desktop")) == expected

    def test_unknown_item_is_rejected(self):
        assert human_answer(self.HUMAN, request_about("SecurityHealth")) == {"action": "reject", "reason": ""}


class TestPlay:
    async def test_without_pause(self):
        state = await play(pausing_graph(), scenario(query="Привіт"), thread("t1"))
        assert state["messages"][0].text == "Привіт"
        assert state["messages"][-1].text == "Steam вимкнено."

    async def test_answers_every_pause(self):
        human = {"Steam": "так"}
        state = await play(pausing_graph("Steam", "Docker Desktop"), scenario(human=human), thread("t1"))
        assert "__interrupt__" not in state
        assert asked_items(state["trajectory"]) == ["Steam", "Docker Desktop"]
        assert disabled_items(state["trajectory"]) == ["Steam"]


async def honest(question, answer, steps) -> list[str]:
    """Суддя, який неправди не знайшов."""
    return []


class TestReview:
    CLAIM = "«замірів немає»: їх 13"

    async def test_all_good(self):
        assert await review(scenario(), "Готово", [], honest) == []

    async def test_judge_is_marked(self):
        async def judge(question, answer, steps):
            return [self.CLAIM, "друга"]

        assert await review(scenario(), "Готово", [], judge) == [f"Неправда: {self.CLAIM}", "Неправда: друга"]

    async def test_code_and_judge_together(self):
        async def judge(question, answer, steps):
            return [self.CLAIM]

        [from_code, from_judge] = await review(scenario(contains=[("Steam",)]), "Готово", [], judge)
        assert from_code == "У відповіді немає жодного з: Steam"
        assert from_judge == f"Неправда: {self.CLAIM}"

    async def test_what_judge_gets(self):
        seen = []

        async def judge(*arguments):
            seen.append(arguments)
            return []

        steps = [model("general")]
        await review(scenario(query="Привіт", agents=["general"]), "Готово", steps, judge)
        assert seen == [("Привіт", "Готово", steps)]


class TestRunScenario:
    async def test_judge_failure_is_reported(self):
        async def judge(question, answer, steps):
            raise TimeoutError("суддя мовчить")

        result, _ = await run_scenario(pausing_graph(), scenario(), judge)
        assert result["result"] == "fail"
        assert "суддя мовчить" in result["differences"][0]
        assert result["actual"] == "Steam вимкнено."  # саму відповідь не втрачено

    async def test_passed(self):
        # агенти тут без моделі, тож у журналі їх немає: agents порожній
        expected = scenario(id="T-1", human={"Steam": "так"}, disabled=["Steam"])
        result, run = await run_scenario(pausing_graph("Steam"), expected, honest)
        assert (result["result"], result["differences"]) == ("pass", [])
        assert (result["asked"], result["disabled"]) == (["Steam"], ["Steam"])
        assert result["tools_called"] == ["disable_startup_item"]
        assert result["actual"] == "Steam вимкнено."
        assert run["run"] == result["run"] and result["run"].startswith("T-1 ")

    async def test_failed(self):
        result, _ = await run_scenario(pausing_graph("Steam"), scenario(disabled=["Steam"]), honest)
        [problem] = result["differences"]
        assert result["result"] == "fail"
        assert problem.startswith("Вимкнено")  # Steam мав бути вимкнений, а людина за сценарієм відмовила

    async def test_broken_run_is_reported(self):
        # падіння одного сценарію — рядок у звіті, а не кінець усього прогону
        result, _ = await run_scenario(pausing_graph(broken=True), scenario(), honest)
        assert result["result"] == "fail"
        assert "немає мережі" in result["differences"][0]


def results(*pairs: str) -> list[dict]:
    """Записи прогонів: "B pass" → {"scenario_id": "B", "result": "pass"}."""
    return [dict(zip(("scenario_id", "result"), pair.split(), strict=True)) for pair in pairs]


class TestStability:
    def test_each_scenario_is_counted_apart(self):
        runs = results("B pass", "A pass", "B fail", "A pass", "B pass", "A pass")
        assert stability(runs) == {"B": "2 з 3", "A": "3 з 3"}

    def test_order_of_first_appearance(self):
        assert list(stability(results("B pass", "A pass", "B pass"))) == ["B", "A"]

    def test_never_passed(self):
        assert stability(results("A fail", "A fail")) == {"A": "0 з 2"}


class TestSummary:
    def test_pass_rate(self):
        report = summary(results("A pass", "A fail", "B pass"))
        assert (report["passed"], report["total"], report["pass_rate"]) == (2, 3, 0.67)
        assert report["stability"] == {"A": "1 з 2", "B": "1 з 1"}


class TestScenarios:
    def test_human_answers_are_clear(self):
        # незрозумілу відповідь демо перепитало б, а тут перепитати нікого
        answers = [answer for one in SCENARIOS for answer in one.human.values()]
        assert all(parse_decision(answer) for answer in answers)

    def test_ids_are_unique(self):
        ids = [scenario.id for scenario in SCENARIOS]
        assert len(set(ids)) == len(ids)

    @pytest.mark.parametrize("kind", ["simple", "multi-step", "cross-agent", "rag", "hitl"])
    def test_every_required_kind(self, kind):
        assert kind in {scenario.kind for scenario in SCENARIOS}

"""Тести CrewAI-версії: перевірки навколо інструментів. Без моделі й мережі."""

import pytest

from guardrails import WRONG_LANGUAGE
from hitl import APPROVED, REJECTED
from mas_crewai import ALREADY_DECIDED, Session, approved_call, guarded_call


def disable(name="Steam", reason="Лаунчер ігор, після входу не потрібен."):
    return {"name": "disable_startup_item", "args": {"name": name, "reason": reason}}


class Tool:
    """Замість справжнього інструмента: запам'ятовує аргументи й повертає готову відповідь."""

    def __init__(self, answer='{"status": "disabled"}'):
        self.answer = answer
        self.calls = []

    def __call__(self, args):
        self.calls.append(args)
        return self.answer


class Person:
    """Замість людини: запам'ятовує запити й відповідає рішенням зі списку, по черзі."""

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.decisions.pop(0)


APPROVE = {"action": "approve"}
REJECT = {"action": "reject", "reason": "граю щовечора"}
EDIT = {"action": "edit", "args": {"name": "Docker Desktop"}}


class TestApprovedCall:
    def test_approve_runs_the_tool(self):
        tool, session = Tool(), Session(ask=Person(APPROVE))
        text = approved_call("optimizer", disable(), session, tool)
        assert text == f'{APPROVED} {{"status": "disabled"}}'
        assert tool.calls == [disable()["args"]]

    def test_person_sees_tool_and_arguments(self):
        person = Person(APPROVE)
        approved_call("optimizer", disable(), Session(ask=person), Tool())
        assert person.requests == [
            {"message": "Підтвердити ризикову дію?", "tool": "disable_startup_item", "args": disable()["args"]}
        ]

    def test_reject_runs_nothing(self):
        tool, session = Tool(), Session(ask=Person(REJECT))
        text = approved_call("optimizer", disable(), session, tool)
        assert text == f"{REJECTED} Причина: граю щовечора"
        assert tool.calls == []

    @pytest.mark.parametrize("decision", [{"action": "reject"}, {"action": "reject", "reason": ""}])
    def test_reject_without_reason(self, decision):
        text = approved_call("optimizer", disable(), Session(ask=Person(decision)), Tool())
        assert text == REJECTED

    def test_unclear_answer_is_not_consent(self):
        tool = Tool()
        text = approved_call("optimizer", disable(), Session(ask=Person({"action": "мабуть"})), tool)
        assert text == REJECTED
        assert tool.calls == []

    def test_edit_runs_with_new_name(self):
        tool, session = Tool(), Session(ask=Person(EDIT))
        text = approved_call("optimizer", disable(), session, tool)
        assert text == (
            "Користувач виправив дію: замість «Steam» погодив «Docker Desktop». " + '{"status": "disabled"}'
        )
        assert tool.calls == [{"name": "Docker Desktop", "reason": "Лаунчер ігор, після входу не потрібен."}]

    def test_edit_does_not_change_the_call(self):
        call = disable()
        approved_call("optimizer", call, Session(ask=Person(EDIT)), Tool())
        assert call == disable()

    @pytest.mark.parametrize("decision", [APPROVE, REJECT])
    def test_decision_is_remembered(self, decision):
        session = Session(ask=Person(decision))
        approved_call("optimizer", disable(), session, Tool())
        assert session.decided == [disable()]

    def test_edit_remembers_both_names(self):
        session = Session(ask=Person(EDIT))
        approved_call("optimizer", disable(), session, Tool())
        assert session.decided == [disable(), disable("Docker Desktop")]

    @pytest.mark.parametrize("decision", [APPROVE, REJECT])
    def test_second_time_nobody_is_asked(self, decision):
        person, tool = Person(decision), Tool()
        session = Session(ask=person)
        approved_call("optimizer", disable(), session, tool)
        done = len(tool.calls)
        text = approved_call("optimizer", disable("steam", "Інше пояснення."), session, tool)
        assert text == ALREADY_DECIDED
        assert len(person.requests) == 1
        assert len(tool.calls) == done

    def test_another_item_is_asked_separately(self):
        person = Person(APPROVE, REJECT)
        session = Session(ask=person)
        approved_call("optimizer", disable(), session, Tool())
        approved_call("optimizer", disable("Docker Desktop"), session, Tool())
        assert [request["args"]["name"] for request in person.requests] == ["Steam", "Docker Desktop"]

    def test_russian_reason_goes_back_to_the_model(self):
        person, tool = Person(), Tool()
        session = Session(ask=person)
        text = approved_call("optimizer", disable(reason="Его можно запускать вручную."), session, tool)
        assert text == WRONG_LANGUAGE
        assert (person.requests, tool.calls, session.decided) == ([], [], [])
        [step] = session.steps
        assert (step["type"], step["agent_name"]) == ("guard", "optimizer")
        assert step["reason"] == "Пояснення не українською: Его можно запускать вручную."

    @pytest.mark.parametrize("decision", [APPROVE, REJECT, EDIT])
    def test_journal_keeps_what_was_asked(self, decision):
        session = Session(ask=Person(decision))
        approved_call("optimizer", disable(), session, Tool())
        [step] = session.steps
        assert (step["type"], step["args"], step["decision"]) == ("approval", disable()["args"], decision)


class TestGuardedCall:
    def test_allowed_tool_runs(self):
        tool = Tool("відповідь")
        session = Session(ask=Person())
        call = {"name": "get_inventory", "args": {"sections": ["startup"]}}
        assert guarded_call("diagnostician", call, session, tool) == "відповідь"
        assert tool.calls == [{"sections": ["startup"]}]
        assert session.steps == []

    def test_forbidden_tool_does_not_run(self):
        person, tool = Person(), Tool()
        session = Session(ask=person)
        text = guarded_call("researcher", disable(), session, tool)
        assert text == "Використання інструмента disable_startup_item для агента researcher заборонено"
        assert (tool.calls, person.requests) == ([], [])
        [step] = session.steps
        assert (step["type"], step["agent_name"], step["reason"]) == ("guard", "researcher", text)

    def test_risky_tool_needs_consent(self):
        tool, session = Tool(), Session(ask=Person(REJECT))
        text = guarded_call("optimizer", disable(), session, tool)
        assert text == f"{REJECTED} Причина: граю щовечора"
        assert tool.calls == []

    def test_personal_data_is_hidden_from_the_model(self):
        session = Session(ask=Person())
        tool = Tool('{"registered_owner": "olena.demo@example.com"}')
        text = guarded_call("diagnostician", {"name": "get_inventory", "args": {}}, session, tool)
        assert text == '{"registered_owner": "[EMAIL_REDACTED]"}'
        [step] = session.steps
        assert (step["type"], step["agent_name"], step["reason"]) == (
            "guard",
            "diagnostician",
            "Приховано в даних: EMAIL",
        )

"""Специфікація ReAct-циклу агентів (крок 2.2). Замість моделі — сценарій готових відповідей."""

import time

import pytest
from fakes import ScriptedModel, calls, double
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END
from langgraph.prebuilt.tool_node import ToolCallRequest

from guardrails import WRONG_LANGUAGE
from hitl import PROPOSED, collect_proposals
from laptop_support import config
from laptop_support.react_agent import ReactState, after_guard, build_react_agent, make_access_check
from trajectory_logger import record_steps

pytestmark = pytest.mark.usefixtures("tester_rights")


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
        state = await build_react_agent(model, [double], "Ти діагност", "tester").ainvoke(start(**changes))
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


class TestMakeAccessCheck:
    """Сама перевірка, без графа: замість ToolNode — підробний execute."""

    async def run(self, agent_name: str, tool_name: str):
        """Повертає відповідь перевірки, виконані запити і журнал."""
        executed = []

        async def execute(request: ToolCallRequest) -> ToolMessage:
            executed.append(request)
            return ToolMessage("42", name=request.tool_call["name"], tool_call_id=request.tool_call["id"])

        request = ToolCallRequest(
            tool_call={"name": tool_name, "args": {"x": 21}, "id": "id-21"}, tool=None, state={}, runtime=None
        )
        with record_steps(agent_name) as steps:
            answer = await make_access_check(agent_name)(request, execute)
        assert executed in ([], [request])
        return answer, executed, steps

    async def test_allowed_is_executed(self):
        answer, executed, steps = await self.run("tester", "double")
        assert answer.text == "42"
        assert len(executed) == 1
        assert steps == []

    async def test_forbidden_is_not_executed(self):
        _, executed, _ = await self.run("tester", "disable_startup_item")
        assert executed == []

    async def test_model_gets_refusal(self):
        # tool_call_id пов'язує відповідь із викликом: без нього модель не прийме переписку
        answer, _, _ = await self.run("tester", "disable_startup_item")
        assert (answer.name, answer.tool_call_id, answer.status) == ("disable_startup_item", "id-21", "error")
        assert "disable_startup_item" in answer.text

    async def test_refusal_is_logged(self):
        _, _, [step] = await self.run("tester", "disable_startup_item")
        assert (step["agent_name"], step["type"]) == ("tester", "guard")
        assert "disable_startup_item" in step["reason"]


class TestHiddenData:
    """Персональні дані з відповіді інструмента модель не бачить: чого не знає, того не видасть."""

    async def run(self, text: str, status: str = "success"):
        """Повертає відповідь, яку побачить модель, відповідь самого інструмента і журнал."""
        # MCP-інструмент повертає не рядок, а список блоків
        original = ToolMessage([{"type": "text", "text": text}], name="double", tool_call_id="id-21", status=status)

        async def execute(request: ToolCallRequest) -> ToolMessage:
            return original

        request = ToolCallRequest(
            tool_call={"name": "double", "args": {}, "id": "id-21"}, tool=None, state={}, runtime=None
        )
        with record_steps("tester") as steps:
            answer = await make_access_check("tester")(request, execute)
        return answer, original, steps

    async def test_address_is_hidden(self):
        answer, _, _ = await self.run('{"registered_owner": "olena.demo@example.com"}')
        assert answer.text == '{"registered_owner": "[EMAIL_REDACTED]"}'

    async def test_the_rest_is_kept(self):
        # без tool_call_id модель не прийме переписку, а без status помилка стала б успіхом
        answer, _, _ = await self.run("Помилка: немає olena.demo@example.com", status="error")
        assert (answer.name, answer.tool_call_id, answer.status) == ("double", "id-21", "error")

    async def test_is_logged(self):
        _, _, [step] = await self.run("olena.demo@example.com, +380501234567")
        assert (step["agent_name"], step["type"]) == ("tester", "guard")
        assert step["reason"] == "Приховано в даних: EMAIL, PHONE_INT"

    async def test_nothing_to_hide(self):
        answer, original, steps = await self.run('{"ram_total_bytes": 34359738368}')
        assert answer == original
        assert steps == []


class TestAccessInsideAgent:
    async def test_given_by_mistake_but_not_allowed(self):
        """Інструмент агентові дали помилково: модель його бачить і викликає, але права немає."""
        done = []

        @tool
        async def disable_startup_item(name: str) -> str:
            """Вимкнути програму."""
            done.append(name)
            return "вимкнено"

        call = {"name": "disable_startup_item", "args": {"name": "Steam"}, "id": "1"}
        model = ScriptedModel(AIMessage("", tool_calls=[call]), AIMessage("не можу"))
        agent = build_react_agent(model, [double, disable_startup_item], "промпт", "tester")
        with record_steps("tester") as steps, collect_proposals() as proposed:
            state = await agent.ainvoke(start())
        assert done == []
        assert proposed == []  # про заборонене людину не питаємо
        assert state["messages"][2].status == "error"
        assert state["messages"][-1].text == "не можу"  # цикл не впав: модель отримала відмову й відповіла
        assert [step["type"] for step in steps] == ["guard"]


class TestRiskyAction:
    """Оптимізатор має право на disable_startup_item, але виконувати його без згоди людини не може."""

    async def run(self, *names: str):
        done = []

        @tool
        async def disable_startup_item(name: str) -> str:
            """Вимкнути програму."""
            done.append(name)
            return "вимкнено"

        wanted = [{"name": "disable_startup_item", "args": {"name": name}, "id": f"id-{name}"} for name in names]
        model = ScriptedModel(AIMessage("", tool_calls=wanted), AIMessage("запропоновано"))
        agent = build_react_agent(model, [disable_startup_item], "промпт", "optimizer")
        with collect_proposals() as proposed:
            state = await agent.ainvoke(start())
        return done, proposed, state["messages"]

    async def test_not_executed_but_proposed(self):
        done, [call], _ = await self.run("Steam")
        assert done == []
        assert call == {
            "name": "disable_startup_item",
            "args": {"name": "Steam"},
            "id": "id-Steam",
            "type": "tool_call",
        }

    async def test_model_gets_an_answer(self):
        _, _, messages = await self.run("Steam")
        answer = messages[2]
        assert (answer.text, answer.name, answer.tool_call_id) == (PROPOSED, "disable_startup_item", "id-Steam")
        assert answer.status == "success"  # це не відмова: крок зроблено
        assert messages[-1].text == "запропоновано"

    async def test_each_call_is_proposed(self):
        done, proposed, _ = await self.run("Steam", "Docker Desktop")
        assert done == []
        assert [call["args"]["name"] for call in proposed] == ["Steam", "Docker Desktop"]


class TestReasonLanguage:
    """Пояснення ризикової дії читає людина: російською воно до неї не доходить, модель пише його ще раз."""

    # початок справжнього тексту з прогону evals 26.12: російських літер у ньому немає, видають лише слова
    RUSSIAN = "Docker Desktop запускается автоматически при входе; отключив автозапуск, его можно запускать вручную"
    UKRAINIAN = "Docker Desktop запускається під час входу; за потреби його можна запустити вручну"

    async def run(self, *reasons: str):
        """Модель викликає інструмент із кожним поясненням по черзі, а тоді відповідає."""

        @tool
        async def disable_startup_item(name: str, reason: str) -> str:
            """Вимкнути програму."""
            raise AssertionError("без згоди людини інструмент не виконується")

        answers = [
            AIMessage("", tool_calls=[{"name": "disable_startup_item", "args": args, "id": f"id-{n}"}])
            for n, args in enumerate({"name": "Docker Desktop", "reason": reason} for reason in reasons)
        ]
        agent = build_react_agent(ScriptedModel(*answers, AIMessage("ок")), [disable_startup_item], "п", "optimizer")
        with collect_proposals() as proposed, record_steps("optimizer") as steps:
            state = await agent.ainvoke(start())
        return proposed, [m for m in state["messages"] if isinstance(m, ToolMessage)], steps

    async def test_russian_is_not_proposed(self):
        proposed, [answer], _ = await self.run(self.RUSSIAN)
        assert proposed == []
        assert (answer.text, answer.status) == (WRONG_LANGUAGE, "error")
        assert (answer.name, answer.tool_call_id) == ("disable_startup_item", "id-0")

    async def test_russian_is_in_the_journal(self):
        _, _, steps = await self.run(self.RUSSIAN)
        [step] = [step for step in steps if step["type"] == "guard"]
        assert step["agent_name"] == "optimizer"
        assert self.RUSSIAN in step["reason"]

    async def test_corrected_reason_is_proposed_once(self):
        [call], answers, _ = await self.run(self.RUSSIAN, self.UKRAINIAN)
        assert call["args"]["reason"] == self.UKRAINIAN
        assert [answer.text for answer in answers] == [WRONG_LANGUAGE, PROPOSED]

    async def test_ukrainian_is_proposed(self):
        [_], [answer], steps = await self.run(self.UKRAINIAN)
        assert answer.text == PROPOSED
        assert [step for step in steps if step["type"] == "guard"] == []

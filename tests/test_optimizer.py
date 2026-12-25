"""Специфікація оптимізатора (крок 2.4). Замість моделі — сценарій готових відповідей."""

import pytest
from fakes import ScriptedModel, calls, double
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END
from pydantic import ValidationError

from optimizer import OptimizerState, Plan, after_planner, done_steps, make_executor, make_planner, step_task
from react_agent import build_react_agent
from safety import STOP_REASONS


def start(**changes) -> OptimizerState:
    """Стан оптимізатора на початку роботи."""
    return {
        "task": "Вимкни зайве",
        "goal": "",
        "plan": [],
        "current_step": 0,
        "step_results": [],
        "replans": 0,
        **changes,
    }


class TestPlan:
    def test_both_fields_required(self):
        with pytest.raises(ValidationError):
            Plan(goal="мета")


class TestPlanner:
    async def run(self, plan: Plan):
        model = ScriptedModel(plan)
        return model, await make_planner(model, "Ти планувальник")(start())

    async def test_plan_goes_to_state(self):
        _, update = await self.run(Plan(goal="менше автозапуску", steps=["глянути", "вимкнути"]))
        assert update == {"goal": "менше автозапуску", "plan": ["глянути", "вимкнути"]}

    async def test_model_sees_prompt_and_task(self):
        model, _ = await self.run(Plan(goal="мета", steps=[]))
        assert model.seen == [[SystemMessage("Ти планувальник"), HumanMessage("Вимкни зайве")]]


class TestAfterPlanner:
    def test_plan_goes_to_executor(self):
        assert after_planner(start(plan=["глянути"])) == "executor"

    def test_empty_plan_ends(self):
        assert after_planner(start(plan=[])) == END


PLAN = ["глянути автозапуск", "перевірити Steam", "вимкнути Steam"]


class TestDoneSteps:
    def test_nothing_done(self):
        assert done_steps(start(plan=PLAN)) == ""

    def test_only_done_steps(self):
        state = start(plan=PLAN, current_step=2, step_results=["є Steam", "вимикати безпечно"])
        assert done_steps(state) == "1. глянути автозапуск → є Steam\n2. перевірити Steam → вимикати безпечно"


class TestExecutor:
    async def run(self, *answers, **changes):
        """Справжній ReAct-цикл із підробною моделлю; повертає модель і оновлення стану."""
        model = ScriptedModel(*answers)
        executor = make_executor(build_react_agent(model, [double], "Ти виконавець"))
        return model, await executor(start(goal="менше автозапуску", plan=PLAN, **changes))

    async def test_first_step(self):
        _, update = await self.run(AIMessage("є Steam"))
        assert update == {"step_results": ["є Steam"], "current_step": 1}

    async def test_next_step_keeps_results(self):
        _, update = await self.run(calls(1), AIMessage("безпечно"), current_step=1, step_results=["є Steam"])
        assert update == {"step_results": ["є Steam", "безпечно"], "current_step": 2}

    async def test_agent_gets_current_step(self):
        # виконавець бачить свій крок і результати попередніх, а наступного кроку не бачить
        model, _ = await self.run(AIMessage("безпечно"), current_step=1, step_results=["є Steam"])
        task = model.seen[0][-1].text
        assert task == step_task(start(goal="менше автозапуску", plan=PLAN, current_step=1, step_results=["є Steam"]))
        assert "Виконай лише цей крок: перевірити Steam" in task
        assert "є Steam" in task
        assert "вимкнути Steam" not in task

    async def test_stopped_step_reports_reason(self):
        # зупинений крок — теж результат: replanner має його побачити
        _, update = await self.run(calls(1), calls(1))
        assert update == {"step_results": [STOP_REASONS["loop"]], "current_step": 1}

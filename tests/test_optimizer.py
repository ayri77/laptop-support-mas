"""Специфікація оптимізатора (крок 2.4). Замість моделі — сценарій готових відповідей."""

import pytest
from fakes import ScriptedModel, calls, double
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END
from pydantic import ValidationError

import config
from optimizer import (
    OptimizerState,
    Plan,
    ReplanDecision,
    after_planner,
    after_replanner,
    done_steps,
    make_executor,
    make_planner,
    make_replanner,
    replan_task,
    step_task,
)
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
        "finished": False,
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


def decision(action: str, updated_steps: list[str] | None = None) -> ReplanDecision:
    return ReplanDecision(reasoning="тому що", action=action, updated_steps=updated_steps)


class TestReplanner:
    async def run(self, *answers, **changes):
        """Типово виконано перший крок PLAN; повертає модель і новий стан цілком."""
        state = start(**{"plan": PLAN, "current_step": 1, "step_results": ["є Steam"], **changes})
        model = ScriptedModel(*answers)
        return model, state | await make_replanner(model, "Ти репланувальник")(state)

    async def test_continue(self):
        _, state = await self.run(decision("continue"))
        assert (state["plan"], state["replans"], state["finished"]) == (PLAN, 0, False)

    async def test_finish_keeps_plan(self):
        # невиконані кроки лишаються в плані: підсумок покаже, чого не зробили
        _, state = await self.run(decision("finish"))
        assert (state["plan"], state["finished"]) == (PLAN, True)

    async def test_continue_after_last_step_finishes(self):
        _, state = await self.run(decision("continue"), current_step=3, step_results=["а", "б", "в"])
        assert state["finished"] is True

    async def test_replan_changes_only_rest(self):
        _, state = await self.run(decision("replan", ["вимкнути Docker"]))
        assert state["plan"] == ["глянути автозапуск", "вимкнути Docker"]
        assert (state["current_step"], state["replans"], state["finished"]) == (1, 1, False)

    async def test_replan_after_last_step_adds_work(self):
        _, state = await self.run(decision("replan", ["ще крок"]), current_step=3, step_results=["а", "б", "в"])
        assert (state["plan"], state["finished"]) == ([*PLAN, "ще крок"], False)

    @pytest.mark.parametrize("steps", [None, []])
    async def test_replan_without_steps_is_continue(self, steps):
        _, state = await self.run(decision("replan", steps))
        assert (state["plan"], state["replans"], state["finished"]) == (PLAN, 0, False)

    async def test_replan_over_limit_is_continue(self):
        _, state = await self.run(decision("replan", ["нове"]), replans=config.OPTIMIZER_MAX_REPLANS)
        assert (state["plan"], state["finished"]) == (PLAN, False)
        assert state["replans"] == config.OPTIMIZER_MAX_REPLANS

    async def test_step_limit_finishes_without_model(self, monkeypatch):
        monkeypatch.setattr(config, "OPTIMIZER_MAX_STEPS", 1)
        model, state = await self.run(decision("continue"))
        assert state["finished"] is True
        assert model.seen == []

    async def test_model_sees_prompt_and_progress(self):
        model, _ = await self.run(decision("continue"))
        task = replan_task(start(plan=PLAN, current_step=1, step_results=["є Steam"]))
        assert model.seen == [[SystemMessage("Ти репланувальник"), HumanMessage(task)]]


class TestAfterReplanner:
    def test_finished_ends(self):
        assert after_replanner(start(plan=PLAN, finished=True)) == END

    def test_not_finished_continues(self):
        assert after_replanner(start(plan=PLAN, finished=False)) == "executor"

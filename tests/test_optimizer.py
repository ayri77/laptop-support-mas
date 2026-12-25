"""Специфікація оптимізатора (крок 2.4). Замість моделі — сценарій готових відповідей."""

import pytest
from fakes import ScriptedModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from pydantic import ValidationError

from optimizer import OptimizerState, Plan, after_planner, make_planner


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

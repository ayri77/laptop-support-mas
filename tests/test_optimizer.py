"""Специфікація оптимізатора (крок 2.4). Замість моделі — сценарій готових відповідей."""

import pytest
from fakes import ScriptedModel, calls, double
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END
from pydantic import ValidationError

from laptop_support import config
from laptop_support.optimizer import (
    NO_PLAN,
    OptimizerState,
    Plan,
    ReplanDecision,
    after_planner,
    after_replanner,
    build_optimizer,
    done_steps,
    make_executor,
    make_planner,
    make_replanner,
    optimizer_summary,
    replan_task,
    step_task,
)
from laptop_support.react_agent import build_react_agent
from laptop_support.safety import STOP_REASONS

pytestmark = pytest.mark.usefixtures("tester_rights")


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
        "proposed": [],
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
        executor = make_executor(build_react_agent(model, [double], "Ти виконавець", "tester"))
        return model, await executor(start(goal="менше автозапуску", plan=PLAN, **changes))

    async def test_first_step(self):
        _, update = await self.run(AIMessage("є Steam"))
        assert update == {"step_results": ["є Steam"], "current_step": 1, "proposed": []}

    async def test_next_step_keeps_results(self):
        _, update = await self.run(calls(1), AIMessage("безпечно"), current_step=1, step_results=["є Steam"])
        assert update == {"step_results": ["є Steam", "безпечно"], "current_step": 2, "proposed": []}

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
        assert update == {"step_results": [STOP_REASONS["loop"]], "current_step": 1, "proposed": []}


def decision(action: str, updated_steps: list[str] | None = None) -> ReplanDecision:
    return ReplanDecision(reasoning="тому що", action=action, updated_steps=updated_steps)


class TestExecutorProposals:
    async def run(self, *names: str, **changes) -> dict:
        """Модель хоче вимкнути names, по одному виклику на кожну програму; інструмент має лишитися незайманим."""

        @tool
        async def disable_startup_item(name: str) -> str:
            """Вимкнути програму."""
            raise AssertionError("інструмент викликано без згоди людини")

        answers = [
            AIMessage("", tool_calls=[{"name": "disable_startup_item", "args": {"name": name}, "id": f"id-{name}"}])
            for name in names
        ]
        model = ScriptedModel(*answers, AIMessage("запропоновано"))
        agent = build_react_agent(model, [disable_startup_item], "Ти виконавець", "optimizer")
        return await make_executor(agent)(start(plan=PLAN, **changes))

    async def test_proposals_go_to_state(self):
        update = await self.run("Steam", "Docker Desktop")
        assert [call["args"]["name"] for call in update["proposed"]] == ["Steam", "Docker Desktop"]
        assert update["step_results"] == ["запропоновано"]

    async def test_earlier_proposals_are_kept(self):
        earlier = [{"name": "disable_startup_item", "args": {"name": "Steam"}, "id": "1", "type": "tool_call"}]
        update = await self.run("Docker Desktop", proposed=earlier)
        assert [call["args"]["name"] for call in update["proposed"]] == ["Steam", "Docker Desktop"]
        assert len(earlier) == 1  # старий список не змінено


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


class TestBuildOptimizer:
    def build(self, plan: list[str], results: list[str], decisions: list[ReplanDecision]):
        """Підграф зі справжніми вузлами: сценарії для planner, ReAct-циклу і replanner."""
        self.executor_llm = ScriptedModel(*[AIMessage(result) for result in results])
        return build_optimizer(
            make_planner(ScriptedModel(Plan(goal="мета", steps=plan)), "Ти планувальник"),
            make_executor(build_react_agent(self.executor_llm, [double], "Ти виконавець", "tester")),
            make_replanner(ScriptedModel(*decisions), "Ти репланувальник"),
        )

    async def test_runs_every_step(self):
        graph = self.build(PLAN, ["є Steam", "безпечно", "вимкнено"], [decision("continue")] * 3)
        final = await graph.ainvoke(start())
        assert final["step_results"] == ["є Steam", "безпечно", "вимкнено"]
        assert (final["current_step"], final["finished"]) == (3, True)

    async def test_empty_plan_skips_executor(self):
        final = await self.build([], [], []).ainvoke(start())
        assert final["step_results"] == []
        assert self.executor_llm.seen == []

    async def test_finish_stops_early(self):
        final = await self.build(PLAN, ["Steam немає"], [decision("finish")]).ainvoke(start())
        assert final["step_results"] == ["Steam немає"]

    async def test_replanned_step_is_executed(self):
        decisions = [decision("replan", ["вимкнути Docker"]), decision("continue")]
        final = await self.build(PLAN, ["є Docker", "вимкнено"], decisions).ainvoke(start())
        assert final["plan"] == ["глянути автозапуск", "вимкнути Docker"]
        assert final["step_results"] == ["є Docker", "вимкнено"]

    def test_edges(self):
        edges = {(edge.source, edge.target) for edge in self.build([], [], []).get_graph().edges}
        assert edges == {
            ("__start__", "planner"),
            ("planner", "executor"),
            ("planner", "__end__"),
            ("executor", "replanner"),
            ("replanner", "executor"),
            ("replanner", "__end__"),
        }


class TestOptimizerSummary:
    def test_no_plan(self):
        assert optimizer_summary(start()) == NO_PLAN

    def test_all_done(self):
        state = start(plan=PLAN[:2], current_step=2, step_results=["є Steam", "безпечно"])
        assert optimizer_summary(state) == "1. глянути автозапуск → є Steam\n2. перевірити Steam → безпечно"

    def test_unfinished_steps_listed(self):
        state = start(plan=PLAN, current_step=1, step_results=["є Steam"])
        assert optimizer_summary(state) == (
            "1. глянути автозапуск → є Steam\nНе виконано:\n- перевірити Steam\n- вимкнути Steam"
        )

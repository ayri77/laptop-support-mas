"""Оптимізатор: Plan-and-Execute з ДЗ №2 як підграф MAS.

planner складає план, executor виконує один крок, replanner вирішує, що робити з рештою плану.
"""

from collections.abc import Awaitable, Callable
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from hitl import add_proposals, collect_proposals
from laptop_support import config
from laptop_support.react_agent import run_react_agent


class Plan(BaseModel):
    """План змін: його повертає модель-планувальник."""

    goal: str = Field(description="Мета: чого саме треба досягти для користувача, одним реченням.")
    steps: list[str] = Field(
        description="Кроки по порядку. Кожен крок — одна дія, яку можна виконати одним-двома викликами інструментів."
    )


class ReplanDecision(BaseModel):
    """Рішення після виконаного кроку: що робити з рештою плану."""

    # reasoning перший: модель заповнює поля по порядку, тож рішення ухвалює вже після міркування
    reasoning: str = Field(description="Чому обрано саме цю дію, коротко.")
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue: виконувати наступний крок без змін; "
        "replan: змінити кроки, що лишилися; "
        "finish: мету досягнуто, решту кроків не виконувати"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Лише якщо action = replan: кроки, що лишилися, по порядку. Виконані кроки не повторюй.",
    )


class OptimizerState(TypedDict):
    """Внутрішній стан оптимізатора."""

    task: str  # питання користувача і підсумки інших агентів
    goal: str
    plan: list[str]  # усі кроки, також виконані
    current_step: int  # номер кроку, який виконувати наступним, з нуля
    step_results: list[str]  # результати виконаних кроків: step_results[i] — результат plan[i]
    replans: int  # скільки разів план уже змінювали
    finished: bool  # replanner вирішив, що роботу завершено
    proposed: list[dict]  # ризикові дії з усіх виконаних кроків: про них спитають людину


def new_task(task: str) -> OptimizerState:
    """Стан, з якого оптимізатор починає нове завдання."""
    return {
        "task": task,
        "goal": "",
        "plan": [],
        "current_step": 0,
        "step_results": [],
        "replans": 0,
        "finished": False,
        "proposed": [],
    }


# ============================== planner ==============================


def make_planner(planner_llm: Runnable, prompt: str):
    """Створити вузол planner. planner_llm повертає готовий Plan, prompt — уже заповнений системний промпт."""

    async def planner(state: OptimizerState) -> dict:
        """Скласти план для state["task"]."""
        plan = await planner_llm.ainvoke([SystemMessage(prompt), HumanMessage(state["task"])])
        return {"goal": plan.goal, "plan": plan.steps}

    return planner


def after_planner(state: OptimizerState) -> str:
    """Умовне ребро після planner: "executor" або END, коли план порожній."""
    if state["plan"]:
        return "executor"
    return END


# ============================== executor ==============================


def done_steps(state: OptimizerState) -> str:
    """Виконані кроки текстом, по рядку на крок: "1. крок → результат"."""
    # zip зупиняється на коротшому списку: кроки без результату ще не виконано
    done = zip(state["plan"], state["step_results"])
    return "\n".join(f"{number}. {step} → {result}" for number, (step, result) in enumerate(done, start=1))


def step_task(state: OptimizerState) -> str:
    """Завдання виконавцеві: наступний крок плану і все, що потрібно, щоб його виконати."""
    step = state["plan"][state["current_step"]]
    return (
        f"Завдання користувача: {state['task']}\n\n"
        f"Мета плану: {state['goal']}\n\n"
        f"Уже виконано:\n{done_steps(state) or 'ще нічого'}\n\n"
        f"Виконай лише цей крок: {step}"
    )


def make_executor(agent: CompiledStateGraph):
    """Створити вузол executor; agent — ReAct-цикл з інструментами оптимізатора."""

    async def executor(state: OptimizerState) -> dict:
        """Виконати один крок плану: записати результат і запропоновані дії, перейти до наступного номера."""
        with collect_proposals() as proposed:
            result = await run_react_agent(agent, step_task(state))
        return {
            "step_results": [*state["step_results"], result],
            "current_step": state["current_step"] + 1,
            "proposed": add_proposals(state["proposed"], proposed),
        }

    return executor


# ============================== replanner ==============================


def replan_task(state: OptimizerState) -> str:
    """Завдання репланувальникові: мета, що вже зроблено і що лишилося в плані."""
    rest = "\n".join(f"- {step}" for step in state["plan"][state["current_step"] :])
    return (
        f"Завдання користувача: {state['task']}\n\n"
        f"Мета плану: {state['goal']}\n\n"
        f"Уже виконано:\n{done_steps(state)}\n\n"
        f"Лишилося в плані:\n{rest or 'нічого'}"
    )


def make_replanner(replanner_llm: Runnable, prompt: str):
    """Створити вузол replanner. replanner_llm повертає ReplanDecision, prompt — заповнений системний промпт."""

    async def replanner(state: OptimizerState) -> dict:
        """Вирішити, що робити з рештою плану. Межі з config перевіряє код, а не модель."""
        done = state["current_step"]  # скільки кроків виконано, він же номер наступного
        if done >= config.OPTIMIZER_MAX_STEPS:
            return {"finished": True}

        decision = await replanner_llm.ainvoke([SystemMessage(prompt), HumanMessage(replan_task(state))])
        if decision.action == "finish":
            return {"finished": True}

        can_replan = state["replans"] < config.OPTIMIZER_MAX_REPLANS
        if decision.action == "replan" and decision.updated_steps and can_replan:
            return {"plan": [*state["plan"][:done], *decision.updated_steps], "replans": state["replans"] + 1}

        # continue, а також replan без кроків чи понад межу: йдемо далі за планом, поки в ньому є кроки
        return {"finished": done >= len(state["plan"])}

    return replanner


def after_replanner(state: OptimizerState) -> str:
    """Умовне ребро після replanner: END, коли роботу завершено, інакше "executor"."""
    return END if state["finished"] else "executor"


# ============================== Підграф ==============================

# Вузол оптимізатора: отримує OptimizerState, повертає лише змінені поля.
OptimizerNode = Callable[[OptimizerState], Awaitable[dict]]

NO_PLAN = "Плану немає: інструменти оптимізатора із цим завданням не допоможуть. Нічого не змінено."


def build_optimizer(planner: OptimizerNode, executor: OptimizerNode, replanner: OptimizerNode) -> CompiledStateGraph:
    """Зібрати підграф: planner → executor → replanner → знову executor або кінець."""
    builder = StateGraph(OptimizerState)
    builder.add_node("planner", planner)
    builder.add_node("executor", executor)
    builder.add_node("replanner", replanner)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", after_planner, ["executor", END])
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", after_replanner, ["executor", END])

    return builder.compile(name="plan_execute")


def optimizer_summary(state: OptimizerState) -> str:
    """Підсумок для супервізора: що виконано і що лишилося невиконаним. Складає код, без моделі."""
    if not state["plan"]:
        return NO_PLAN
    summary = done_steps(state)
    rest = state["plan"][state["current_step"] :]
    if rest:
        summary += "\nНе виконано:\n" + "\n".join(f"- {step}" for step in rest)
    return summary

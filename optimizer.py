"""Оптимізатор: Plan-and-Execute з ДЗ №2 як підграф MAS.

planner складає план, executor виконує один крок, replanner вирішує, що робити з рештою плану.
"""

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from react_agent import run_react_agent


class Plan(BaseModel):
    """План змін: його повертає модель-планувальник."""

    goal: str = Field(description="Мета: чого саме треба досягти для користувача, одним реченням.")
    steps: list[str] = Field(
        description="Кроки по порядку. Кожен крок — одна дія, яку можна виконати одним-двома викликами інструментів."
    )


class OptimizerState(TypedDict):
    """Внутрішній стан оптимізатора."""

    task: str  # питання користувача і підсумки інших агентів
    goal: str
    plan: list[str]  # усі кроки, також виконані
    current_step: int  # номер кроку, який виконувати наступним, з нуля
    step_results: list[str]  # результати виконаних кроків: step_results[i] — результат plan[i]
    replans: int  # скільки разів план уже змінювали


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
        """Виконати один крок плану: записати результат і перейти до наступного номера."""
        result = await run_react_agent(agent, step_task(state))
        return {
            "step_results": [*state["step_results"], result],
            "current_step": state["current_step"] + 1,
        }

    return executor

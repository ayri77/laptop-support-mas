"""Оптимізатор: Plan-and-Execute з ДЗ №2 як підграф MAS.

planner складає план, executor виконує один крок, replanner вирішує, що робити з рештою плану.
"""

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END
from pydantic import BaseModel, Field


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

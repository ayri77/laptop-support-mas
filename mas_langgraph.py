"""Мультиагентна система підтримки ноутбука: супервізор і чотири агенти в одному графі LangGraph.

Агенти не викликають один одного: кожен повертає керування супервізору, а той обирає наступного.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class MASState(TypedDict):
    """Спільний стан графа. Перелік полів задає завдання.

    Annotated з функцією означає: нове значення додається до старого. Без неї — замінює старе.
    """

    messages: Annotated[list[AnyMessage], add_messages]  # розмова з користувачем: питання й фінальні відповіді
    current_agent: str  # кого обрав супервізор
    results: list[str]  # підсумки агентів у цьому питанні: "агент: що з'ясував або зробив"
    step_count: int  # скільки агентів уже викликано в цьому питанні; ліміт перевіряє код
    completed: bool  # фінальну відповідь дано
    plan: list[str]  # план оптимізатора (крок 2.4)
    current_step: int  # крок цього плану (2.4)
    trajectory: Annotated[list[dict], operator.add]  # журнал кроків усіх агентів (2.6)
    pending_approval: bool  # чекаємо на рішення людини (крок 3.5)


class RouteDecision(BaseModel):
    """Рішення супервізора: хто працює далі або що роботу завершено."""

    action: Literal["diagnostician", "optimizer", "researcher", "general", "finish"] = Field(
        description=(
            "Хто працює далі. "
            "diagnostician: знайти причину проблеми за замірами та знімками ноутбука; "
            "optimizer: скласти план і вимкнути зайве в автозапуску; "
            "researcher: знайти пораду або пояснення в базі знань; "
            "general: привітання та питання не про ноутбук; "
            "finish: на питання вже є повна відповідь"
        )
    )
    reasoning: str = Field(description="Коротко, одним реченням: чому обрано саме цю дію")


def new_state(question: str) -> MASState:
    """Стан на початку нового питання: питання в messages, решта полів скинута."""
    return {
        "messages": [HumanMessage(question)],
        "current_agent": "",
        "results": [],
        "step_count": 0,
        "completed": False,
        "plan": [],
        "current_step": 0,
        "trajectory": [],
        "pending_approval": False,
    }

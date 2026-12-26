"""Підробки для тестів агентів: модель зі сценарієм відповідей і простий інструмент."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


@tool
async def double(x: int) -> int:
    """Подвоїти число."""
    return x * 2


class ScriptedModel:
    """Повертає заготовлені відповіді по черзі й запам'ятовує, що їй передали."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bound = []
        self.seen = []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    async def ainvoke(self, messages, config=None):
        self.seen.append(list(messages))
        return self.answers.pop(0)


class SchemaModel(ScriptedModel):
    """Модель, яка вміє ще й відповідати за схемою: objects — готові об'єкти, для кожної схеми своя черга."""

    def __init__(self, *answers, objects: list):
        super().__init__(*answers)
        self.by_schema = {}
        for item in objects:
            self.by_schema.setdefault(type(item), ScriptedModel()).answers.append(item)

    def with_structured_output(self, schema):
        return self.by_schema[schema]


class EventModel(FakeMessagesListChatModel):
    """Сценарій відповідей, як у ScriptedModel, але це справжня модель LangChain: про її виклики дізнається слухач.

    Створювати так: EventModel(responses=[...]).
    """

    def bind_tools(self, tools, **kwargs):
        return self


def calls(*numbers) -> AIMessage:
    """Відповідь моделі з викликами double для кожного числа."""
    return AIMessage("", tool_calls=[{"name": "double", "args": {"x": n}, "id": f"id-{n}"} for n in numbers])

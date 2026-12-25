"""Траєкторія MAS: журнал кроків усіх агентів, у кожному записі — agent_name.

Основа — логер із ДЗ №1 і №2. Там він наприкінці розбирав переписку одного агента; тут переписка лишається
всередині агентів, тож кроки записуємо одразу, коли модель або інструмент відповіли.
"""

from langchain_core.messages import AIMessage, ToolMessage

# ============================== Запис одного кроку ==============================


def model_step(message: AIMessage) -> dict:
    """Запис про відповідь моделі: текст, які інструменти вона викликає і скільки токенів витрачено."""
    return {
        "type": "model",
        "text": message.text,
        "calls": [{"tool": call["name"], "args": call["args"]} for call in message.tool_calls],
        "usage": message.usage_metadata,
    }


def tool_step(message: ToolMessage, args: dict) -> dict:
    """Запис про роботу інструмента: назва, з якими аргументами викликано, чи вдалося і що повернув."""
    return {
        "type": "tool",
        "tool": message.name,
        "args": args,
        "status": message.status,
        "output": message.text,
    }

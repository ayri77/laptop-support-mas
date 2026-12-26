"""Модель для агентів і судді: одна функція, щоб налаштування були однакові.

Ключ і назва моделі — у .env (шаблон .env.example), решта — у config.py. Файл .env читаємо тут, а не в
config.py: config імпортує і MCP-сервер, а йому ключ не потрібен.
"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from laptop_support import config


class ConfigError(Exception):
    """Проєкт налаштовано неправильно; текст каже, що саме виправити."""


def load_api_key() -> None:
    """Прочитати .env; без ключа — ConfigError ще до першого запиту."""
    load_dotenv(config.ENV_PATH)
    if not os.getenv("OPENAI_API_KEY"):
        raise ConfigError("Немає ключа OPENAI_API_KEY: впиши його у файл .env")


def make_llm(model: str | None = None, reasoning_effort: str = config.LLM_REASONING_EFFORT) -> ChatOpenAI:
    """Модель OpenAI з налаштуваннями проєкту. Без model — та, що для агентів; іншу просить суддя."""
    load_api_key()
    return ChatOpenAI(
        model=model or os.getenv("OPENAI_MODEL") or config.LLM_MODEL,
        use_responses_api=True,
        reasoning_effort=reasoning_effort,
        timeout=config.LLM_TIMEOUT_S,
        max_retries=config.LLM_MAX_RETRIES,
    )

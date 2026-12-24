"""Модель для всіх агентів: одна функція, щоб налаштування були однакові.

Ключ і назва моделі — у .env (шаблон .env.example), решта — у config.py. Файл .env читаємо тут, а не в
config.py: config імпортує і MCP-сервер, а йому ключ не потрібен.
"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

import config


class ConfigError(Exception):
    """Проєкт налаштовано неправильно; текст каже, що саме виправити."""


def load_api_key() -> None:
    """Прочитати .env; без ключа — ConfigError ще до першого запиту."""
    load_dotenv(config.ENV_PATH)
    if not os.getenv("OPENAI_API_KEY"):
        raise ConfigError("Немає ключа OPENAI_API_KEY: впиши його у файл .env")


def make_llm() -> ChatOpenAI:
    """Модель OpenAI з налаштуваннями проєкту."""
    load_api_key()
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL") or config.LLM_MODEL,
        use_responses_api=True,
        reasoning_effort=config.LLM_REASONING_EFFORT,
        timeout=config.LLM_TIMEOUT_S,
        max_retries=config.LLM_MAX_RETRIES,
    )

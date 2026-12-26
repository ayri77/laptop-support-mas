"""Спостереження за системою через LangSmith: кожен запуск видно у вебсервісі як дерево викликів (trace).

Код агентів не змінюється: LangGraph сам надсилає туди кроки, щойно трасування увімкнено. Персональні дані
ховаємо ще на нашому боці, тож у сервіс вони не потрапляють. Налаштування — у .env (шаблон .env.example).
"""

import os
from datetime import datetime

import langsmith
from dotenv import load_dotenv
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from guardrails import output_guardrail
from laptop_support import config
from laptop_support.llm import ConfigError


def hide_personal_data(text: str) -> str:
    """Текст, який можна надсилати в LangSmith: персональні дані замінено мітками."""
    clean, _ = output_guardrail(text)
    return clean


def make_client() -> Client:
    """Клієнт LangSmith, який пропускає кожен рядок через hide_personal_data. Ключ і адресу бере зі змінних середовища."""
    # глибше за max_depth рядки пішли б без перевірки; типово це 10, а наші дані вже сягають 9, тож беремо із запасом
    return Client(anonymizer=create_anonymizer(hide_personal_data, max_depth=50))


def setup_tracing() -> bool:
    """Увімкнути трасування, якщо в .env стоїть LANGSMITH_TRACING=true. Повертає, чи його увімкнено.

    Викликати один раз, до першого запуску графа.
    """
    load_dotenv(config.ENV_PATH)
    if os.getenv("LANGSMITH_TRACING") != "true":
        langsmith.configure(enabled=False)
        return False
    if not os.getenv("LANGSMITH_API_KEY"):
        raise ConfigError("Немає ключа LANGSMITH_API_KEY: впиши його у файл .env")
    project = os.getenv("LANGSMITH_PROJECT") or config.LANGSMITH_PROJECT
    langsmith.configure(client=make_client(), enabled=True, project_name=project)
    return True


def run_label(name: str) -> str:
    """Підпис одного прогону, наприклад «both 26.12 14:47:06»: той самий у консолі, у журналі та в LangSmith."""
    return f"{name} {datetime.now():%d.%m %H:%M:%S}"


def traced(run_config: dict, label: str, *tags: str) -> dict:
    """Додати до налаштувань запуску те, за чим його шукають у LangSmith.

    run_name — назва рядка у списку замість «LangGraph»; tags — для фільтра; thread_id у metadata збирає разом усі
    частини одного прогону: до і після підтвердження людиною. У базі стану thread_id лишається свій.
    """
    return {**run_config, "run_name": label, "tags": list(tags), "metadata": {"thread_id": label}}


def flush_tracing() -> None:
    """Дочекатися, поки все надіслано: LangSmith пише у фоні, і кінець процесу обірвав би останні записи."""
    wait_for_all_tracers()

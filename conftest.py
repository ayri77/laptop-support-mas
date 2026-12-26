"""Спільне для всіх тестів."""

import pytest

import mcp_server
from laptop_support import config
from laptop_support.laptop_source import SnapshotSource


@pytest.fixture(autouse=True)
def actions_file(tmp_path, monkeypatch):
    """Файл дій — у тимчасовій теці кожного тесту, а не справжній actions.json проєкту.

    Без цього тест записав би дію в проєкт, а живий прогін агента зламав би тести get_inventory:
    вони побачили б вимкнений елемент, якого в знімку немає.
    """
    path = tmp_path / "actions.json"
    monkeypatch.setattr(config, "ACTIONS_PATH", path)
    monkeypatch.setattr(mcp_server, "SOURCE", SnapshotSource())
    return path


@pytest.fixture(autouse=True)
def no_real_env(tmp_path, monkeypatch):
    """Справжній .env і ключі тестам недоступні: жоден тест не може звернутися до моделі чи LangSmith."""
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    langsmith = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT")
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", *langsmith):
        # спершу setenv: так monkeypatch запам'ятає змінну і прибере її після тесту, навіть якщо її задасть .env тесту
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

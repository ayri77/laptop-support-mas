"""Спільне для всіх тестів."""

import pytest

import config
import mcp_server
from laptop_source import SnapshotSource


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

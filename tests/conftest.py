"""Спільні fixtures."""

import pytest

from guardrails import TOOL_PERMISSIONS


@pytest.fixture
def tester_rights(monkeypatch):
    """Агент "tester" має право на double з fakes.py; після тесту запис зникає."""
    monkeypatch.setitem(TOOL_PERMISSIONS, "tester", ("double",))

"""Налаштування проєкту. Файл росте разом із кроками: тут лише те, чим код уже користується."""

from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

# ============================== Шляхи ==============================

PROJECT_DIR = Path(__file__).resolve().parent
CASE_DIR = PROJECT_DIR / "data" / "sample_case"
METRICS_PATH = CASE_DIR / "metrics.json"
INVENTORY_PATH = CASE_DIR / "inventory.json"


# ============================== Формат даних ==============================

METRIC_FIELDS = {
    "cpu": ["usage_percent"],
    "ram": ["used_percent", "used_bytes", "total_bytes"],
    "disk": ["used_percent", "used_bytes", "total_bytes"],
}
ALL_METRICS = Literal[tuple(METRIC_FIELDS)]


# ============================== Час ==============================

timezone = ZoneInfo("Europe/Berlin")

# Заморожений «поточний» час для відтворюваних прогонів; None — справжній час.
FIXED_NOW: datetime | None = datetime(2026, 11, 22, 12, 0, tzinfo=timezone)


def now() -> datetime:
    """Єдине джерело «зараз» для всього проєкту."""
    return FIXED_NOW or datetime.now(timezone)

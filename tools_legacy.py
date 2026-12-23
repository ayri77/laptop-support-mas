"""Інструменти з ДЗ №1 і №2: схеми параметрів і розрахунки, без MCP і без LangChain.

Порівняно з ДЗ №2 змінилося одне: дані дає source (laptop_source.py), а не файл напряму.
Інструментами для агентів ці функції робить mcp_server.py.
"""

from datetime import datetime
from typing import Annotated, Any, get_args

from pydantic import AfterValidator, BaseModel, Field, ValidationInfo, field_validator

import config
from config import ALL_METRICS, METRIC_FIELDS, timezone
from laptop_source import SnapshotSource

# ============================== Спільні перевірки параметрів ==============================


def _convert_to_config_timezone(v: datetime) -> datetime:
    """Дата в поясі config.timezone; дату без поясу вважаємо місцевою."""
    if v.tzinfo is None:
        return v.replace(tzinfo=timezone)
    return v.astimezone(timezone)


def _end_less_now(v: datetime) -> datetime:
    """Дата не пізніша за поточний час."""
    if v > config.now():
        raise ValueError("Кінець періоду повинен бути раніше за поточний час")
    return v


# Дата з перевірками, спільна для всіх схем: спершу пояс config, потім «не в майбутньому».
LocalDatetime = Annotated[datetime, AfterValidator(_convert_to_config_timezone), AfterValidator(_end_less_now)]


def _normalize_choices(v: Any, allowed: tuple[str, ...], choices_name: str) -> list[str]:
    """Обрані секції чи метрики в нижньому регістрі й без дублів; невідомі — помилка."""
    if isinstance(v, str):
        v = [v]
    # саме ValueError, не TypeError: лише його Pydantic перетворює на зрозумілу помилку валідації
    if not isinstance(v, list) or not all(isinstance(item, str) for item in v):
        raise ValueError(f"{choices_name.capitalize()} повинні бути списком з рядків")

    v = [item.lower().strip() for item in v]
    bad = [item for item in v if item not in allowed]
    if bad:
        raise ValueError(f"Невідомі {choices_name}: {', '.join(bad)}. Допустимі {choices_name}: {', '.join(allowed)}")

    # ключі словника унікальні й зберігають порядок першої появи
    return list(dict.fromkeys(v))


# ============================== Метрики ==============================


class MetricsInput(BaseModel):
    """Параметри для запиту метрик"""

    start: LocalDatetime = Field(
        description="Початок періоду отримання метрик (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув."
    )
    end: LocalDatetime = Field(
        description="Кінець періоду отримання метрик (наприклад 2026-11-21 15:00:00). Час місцевий, не вказуй часовий зсув."
    )
    metrics: list[ALL_METRICS] = Field(
        default=[],
        description="Перелік метрик, які потрібно отримати (cpu, ram, disk). Пустий перелік - всі метрики",
    )

    @field_validator("end")
    @classmethod
    def validate_dates(cls, v: datetime, info: ValidationInfo) -> datetime:
        """Перевірка дат на те, щоб початок був раніше за кінець"""
        start = info.data.get("start")
        if start is not None and start > v:
            raise ValueError("start не може бути пізніше за end")
        return v

    @field_validator("metrics", mode="before")
    @classmethod
    def normalize_metrics(cls, v: Any) -> list[str]:
        """Нормалізація метрик: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_METRICS), "метрики")


def _in_period(metrics: list[dict], start: datetime, end: datetime) -> list[dict]:
    """Залишити записи, час яких у межах [start, end]."""
    return [r for r in metrics if start <= datetime.fromisoformat(r["timestamp"]) <= end]


def _last_metrics_at(metrics: list[dict], moment: datetime) -> str | None:
    """Час останнього заміру не пізніше за moment, або None"""
    times = [r["timestamp"] for r in metrics if datetime.fromisoformat(r["timestamp"]) <= moment]
    return max(times, key=datetime.fromisoformat, default=None)


def _summarize(values: list[float]) -> dict:
    """Мінімум, максимум і середнє (2 знаки)."""
    return {"min": min(values), "max": max(values), "avg": round(sum(values) / len(values), 2)}


def resource_metrics(source: SnapshotSource, start: datetime, end: datetime, metrics: list[str]) -> dict:
    """Зведена статистика (min, max, avg) процесора, пам'яті та диска за період [start, end]."""
    samples = source.metrics()
    points = _in_period(samples, start, end)
    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "metrics_count": len(points),
        "messages": [] if points else ["За цей період даних немає"],
        "last_sample_at": _last_metrics_at(samples, config.now()),
    }
    if points:
        for metric in metrics or METRIC_FIELDS:
            result[metric] = {field: _summarize([p[metric][field] for p in points]) for field in METRIC_FIELDS[metric]}
    return result

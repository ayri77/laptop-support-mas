"""Інструменти з ДЗ №1 і №2: схеми параметрів і розрахунки, без MCP і без LangChain.

Порівняно з ДЗ №2 змінилося одне: дані дає source (laptop_source.py), а не файл напряму.
Інструментами для агентів ці функції робить mcp_server.py.
"""

import copy
from datetime import datetime
from typing import Annotated, Any, get_args

from pydantic import AfterValidator, BaseModel, Field, ValidationInfo, field_validator

from laptop_support import config
from laptop_support.config import ALL_INVENTORY, ALL_METRICS, INVENTORY_SECTIONS, METRIC_FIELDS, timezone
from laptop_support.laptop_source import SnapshotSource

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
    """Зведена статистика (min, max, avg) процесора, пам'яті та диска за період [start, end].

    last_sample_at є лише тоді, коли замірів за період немає: поруч зі статистикою модель читала його як час
    самих замірів.
    """
    samples = source.metrics()
    points = _in_period(samples, start, end)
    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "metrics_count": len(points),
        "messages": [] if points else ["За цей період даних немає"],
    }
    if points:
        for metric in metrics or METRIC_FIELDS:
            result[metric] = {field: _summarize([p[metric][field] for p in points]) for field in METRIC_FIELDS[metric]}
    else:
        result["last_sample_at"] = _last_metrics_at(samples, config.now())
    return result


# ============================== Інвентаризація ==============================


class InventoryInput(BaseModel):
    """Параметри для запиту інвентаризації"""

    # default_factory, а не default: «зараз» обчислюється під час виклику, а не імпорту;
    # validate_default: типове значення теж проходить перевірки
    at: LocalDatetime = Field(
        default_factory=config.now,
        validate_default=True,
        description="Момент часу на який отримати інвентаризацію (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув. Якщо не передано - поточний момент.",
    )
    sections: list[ALL_INVENTORY] = Field(
        default=[],
        description="Перелік секцій, які потрібно отримати (hardware, os, drivers, software, startup, services). Пустий перелік - всі секції",
    )
    query: str | None = Field(
        default=None,
        description="Слова для пошуку через пробіл: повертаються записи, де є хоч одне з них. Шукається без урахування регістру в назвах, типах, моделях, виробниках, постачальниках, видавцях, командах запуску, редакціях ОС. Повертається запис цілком. Приклади: 'nvidia', 'docker steam'. Не передавай, якщо потрібні всі дані.",
    )

    @field_validator("sections", mode="before")
    @classmethod
    def normalize_sections(cls, v: Any) -> list[str]:
        """Нормалізація секцій: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_INVENTORY), "секції")

    @field_validator("query", mode="after")
    @classmethod
    def normalize_query(cls, v: str | None) -> str | None:
        """Прибрати пробіли по краях; порожній рядок — те саме, що None"""
        return (v or "").strip() or None


def _snapshot_at(snapshots: list[dict], moment: datetime) -> dict | None:
    """Найближчий знімок не пізніше за moment, або None"""
    valid = [s for s in snapshots if datetime.fromisoformat(s["collected_at"]) <= moment]
    return max(valid, key=lambda s: datetime.fromisoformat(s["collected_at"]), default=None)


def _apply_actions(snapshot: dict, actions: list[dict], moment: datetime) -> dict:
    """Копія знімка з накладеними діями, виконаними не пізніше за moment; сам знімок не змінюється.

    Змінений запис позначено полями changed_by (яка дія) і changed_at (коли): видно, що цей стан
    узято не зі знімка, а з дії агента.
    """
    result = copy.deepcopy(snapshot)
    for action in actions:
        if datetime.fromisoformat(action["at"]) > moment or action["action"] != "disable_startup":
            continue
        for item in result["sections"]["startup"]:
            if item["name"] == action["name"]:
                item.update({"enabled": False, "changed_by": action["action"], "changed_at": action["at"]})
    return result


def _state_at(source: SnapshotSource, moment: datetime) -> dict | None:
    """Стан системи на moment: найближчий знімок разом із діями агента; знімка немає — None."""
    snapshot = _snapshot_at(source.snapshots(), moment)
    if snapshot is None:
        return None
    return _apply_actions(snapshot, source.actions(), moment)


def _matches(record: dict, fields: list[str], query: str) -> bool:
    """Чи є в текстових полях запису хоч одне слово з query (без урахування регістру; слова ділить пробіл або кома)."""
    values = [record.get(field) for field in fields]
    words = query.replace(",", " ").split()
    return any(isinstance(value, str) and word.casefold() in value.casefold() for value in values for word in words)


def _moment_info(at: datetime, snapshot: dict | None) -> dict:
    """Дата, вік і застарілість знімка на момент at; без знімка — None."""
    if snapshot is None:
        return {"at": at.isoformat(), "snapshot_at": None, "age_hours": None, "stale": None}

    age = at - datetime.fromisoformat(snapshot["collected_at"])
    age_hours = round(age.total_seconds() / 3600, 1)
    return {
        "at": at.isoformat(),
        "snapshot_at": snapshot["collected_at"],
        "age_hours": age_hours,
        "stale": age_hours > config.MAX_SNAPSHOT_AGE_HOURS,
    }


def inventory(source: SnapshotSource, at: datetime, sections: list[str], query: str | None) -> dict:
    """Записи по секціях зі стану системи на момент at: найсвіжіший знімок разом із діями агента."""
    snapshot = _state_at(source, at)
    messages = []
    result = {**_moment_info(at, snapshot), "sections": {}, "query": query, "messages": messages}

    if snapshot is None:
        messages.append("На цей момент знімків інвентаризації немає")
        return result

    if result["stale"]:
        messages.append("Дані інвентаризації застарілі")
        if not config.RETURN_STALE_INVENTORY:
            messages.append("Дані за цей момент є, але не показані через давність: так задано налаштуваннями")
            return result

    for section in sections or INVENTORY_SECTIONS:
        fields = INVENTORY_SECTIONS[section]["search"]
        records = snapshot["sections"][section]
        result["sections"][section] = [r for r in records if query is None or _matches(r, fields, query)]

    if query and not any(result["sections"].values()):
        messages.append(f"За запитом «{query}» нічого не знайдено. Щоб побачити всі записи, виклич без query")
    return result


# ============================== Порівняння знімків ==============================


class CompareInput(BaseModel):
    """Параметри для запиту порівняння двох знімків інвентаризацій"""

    start: LocalDatetime = Field(
        description="Момент часу на який отримати першу інвентаризацію (наприклад 2026-11-21 14:00:00). Час місцевий, не вказуй часовий зсув."
    )
    end: LocalDatetime = Field(
        default_factory=config.now,
        validate_default=True,
        description="Момент часу на який отримати другу інвентаризацію для порівняння (наприклад 2026-11-22 14:00:00). Час місцевий, не вказуй часовий зсув. Якщо не передано - поточний момент.",
    )
    sections: list[ALL_INVENTORY] = Field(
        default=[],
        description="Перелік секцій, які потрібно порівняти (hardware, os, drivers, software, startup, services). Пустий перелік - всі секції",
    )

    @field_validator("sections", mode="before")
    @classmethod
    def normalize_sections(cls, v: Any) -> list[str]:
        """Нормалізація секцій: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choices(v, get_args(ALL_INVENTORY), "секції")

    @field_validator("end")
    @classmethod
    def validate_dates(cls, v: datetime, info: ValidationInfo) -> datetime:
        """Перевірка дат на те, щоб початок був раніше за кінець"""
        start = info.data.get("start")
        if start is not None and start >= v:
            raise ValueError("start має бути раніше за end: моменти порівняння не можуть збігатися")
        return v


def _diff_section(old: list[dict], new: list[dict], key: str) -> dict:
    """Порівняння двох секцій інвентаризації: додані, видалені та змінені записи."""
    # словники за ключем: запис з іншого знімка знаходимо одразу, порядок записів не важливий
    old_by_key = {r[key]: r for r in old}
    new_by_key = {r[key]: r for r in new}
    return {
        "added": [r for r in new if r[key] not in old_by_key],
        "removed": [r for r in old if r[key] not in new_by_key],
        "changed": [
            {"before": old_by_key[r[key]], "after": r} for r in new if r[key] in old_by_key and old_by_key[r[key]] != r
        ],
    }


def inventory_changes(source: SnapshotSource, start: datetime, end: datetime, sections: list[str]) -> dict:
    """Що додано, видалено і змінено по секціях між станами системи на моменти start і end."""
    old = _state_at(source, start)
    new = _state_at(source, end)
    messages = []
    result = {"start": _moment_info(start, old), "end": _moment_info(end, new), "sections": {}, "messages": messages}

    # спершу end: якщо знімка немає на end, то на раніший start його немає й поготів
    if new is None:
        messages.append("На момент end знімків інвентаризації немає")
        return result
    if old is None:
        messages.append("На момент start знімків інвентаризації немає")
        return result

    for moment in ("start", "end"):
        if result[moment]["stale"]:
            messages.append(f"Знімок на момент {moment} застарілий")
    # порівнюємо стани цілком, а не дати знімків: на тому самому знімку могла з'явитися дія агента
    if old == new:
        messages.append("Після знімка на момент start нових знімків не було")
        return result

    for section in sections or INVENTORY_SECTIONS:
        key = INVENTORY_SECTIONS[section]["key"]
        result["sections"][section] = _diff_section(old["sections"][section], new["sections"][section], key)
    return result


# ============================== Вимкнення автозапуску ==============================


class DisableStartupInput(BaseModel):
    """Параметри вимкнення елемента автозапуску"""

    name: str = Field(
        description="Назва елемента автозапуску так, як її повертає get_inventory (поле name секції startup), наприклад 'Steam'."
    )
    reason: str = Field(
        description=(
            "Чому вимкнути саме цей елемент: що це за програма і чому вона зайва в автозапуску, "
            "одним реченням і з опорою на дані. Загальні фрази на кшталт «згідно з планом» чи "
            "«для оптимізації» не годяться: це пояснення побачить користувач, коли вирішуватиме, чи погодитися."
        )
    )


def disable_startup(source: SnapshotSource, name: str, reason: str) -> dict:
    """Вимкнути елемент автозапуску: записати дію; якщо вимикати нічого чи не можна — лише пояснити status."""
    now = config.now()
    state = _state_at(source, now)
    items = state["sections"]["startup"] if state else []
    # назву порівнюємо без урахування регістру, а записуємо так, як вона є в знімку
    found = next((item for item in items if item["name"].casefold() == name.strip().casefold()), None)

    result = {"name": found["name"] if found else name, "status": None, "at": now.isoformat(), "messages": []}
    if found is None:
        result["status"] = "not_found"
        result["available"] = [item["name"] for item in items]
        result["messages"].append("Такого елемента в автозапуску немає: нічого не змінено")
    elif found["name"].casefold() in {item.casefold() for item in config.PROTECTED_STARTUP_ITEMS}:
        result["status"] = "protected"
        result["messages"].append("Елемент захищений і не вимикається: нічого не змінено")
    elif not found["enabled"]:
        result["status"] = "already_disabled"
        result["messages"].append("Елемент уже вимкнений: нічого не змінено")
    else:
        source.add_action({"action": "disable_startup", "name": found["name"], "reason": reason, "at": now.isoformat()})
        result["status"] = "disabled"
        result["messages"].append("Елемент вимкнено: під час наступного входу в систему він не запуститься")
    return result


# ============================== Довідник: які дані є ==============================


def _times_until_now(records: list[dict], field: str) -> list[datetime]:
    """Час записів не пізніше за config.now(), у часовому поясі config, за зростанням."""
    now = config.now()
    times = (datetime.fromisoformat(record[field]) for record in records)
    return sorted(t.astimezone(timezone) for t in times if t <= now)


def data_summary(source: SnapshotSource) -> str:
    """Які дані є станом на config.now(): текст для промпту агента, без самих значень.

    Метрики — по днях, бо між ними бувають розриви в тижні; знімки — діапазоном. Записи після
    «зараз» не враховуються, як і в інструментах.
    """
    metric_times = _times_until_now(source.metrics(), "timestamp")
    snapshot_times = _times_until_now(source.snapshots(), "collected_at")

    metrics_line = f"- метрики {', '.join(METRIC_FIELDS)}: "
    if metric_times:
        days = sorted({t.strftime("%Y-%m-%d") for t in metric_times})
        last = f"{metric_times[-1]:%Y-%m-%d %H:%M}"
        metrics_line += f"замірів {len(metric_times)}, дні: {', '.join(days)}; останній замір: {last}"
    else:
        metrics_line += "замірів немає"

    snapshots_line = f"- знімки системи ({', '.join(INVENTORY_SECTIONS)}): "
    if snapshot_times:
        first, last = snapshot_times[0], snapshot_times[-1]
        snapshots_line += (
            f"знімків {len(snapshot_times)}, з {first:%Y-%m-%d} до {last:%Y-%m-%d}; "
            f"останній знімок: {last:%Y-%m-%d %H:%M}"
        )
    else:
        snapshots_line += "знімків немає"

    return f"Наявні дані:\n{metrics_line}\n{snapshots_line}"

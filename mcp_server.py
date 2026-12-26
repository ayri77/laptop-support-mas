"""MCP-сервер ноутбука: інструменти, довідники й шаблон звіту, які агенти отримують через протокол MCP.

Запуск: python mcp_server.py (stdio). Самі розрахунки — в tools_legacy.py, дані — в laptop_source.py.
"""

from collections.abc import Callable
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, ValidationError
from pydantic.fields import FieldInfo

import tools_legacy
from laptop_support import config
from laptop_support.laptop_source import DataSourceError, SnapshotSource
from tools_legacy import CompareInput, DisableStartupInput, InventoryInput, MetricsInput

mcp = FastMCP(
    name="laptop_support",
    instructions="Стан ноутбука: навантаження, склад системи, зміни між знімками, автозапуск.",
    log_level="WARNING",  # рівень спільний для всього процесу: з INFO кожен запит до OpenAI друкується в консоль
)

# Звідки інструменти беруть дані. Збирач із справжнього ноутбука став би сюди.
SOURCE = SnapshotSource()


# ============================== Спільне для інструментів ==============================


def _about(schema: type[BaseModel], field: str) -> FieldInfo:
    """Опис параметра для моделі: той самий текст, що й у схемі."""
    return Field(description=schema.model_fields[field].description)


def _validation_text(error: ValidationError) -> str:
    """Помилки перевірки одним рядком: «поле: що не так; поле: що не так»."""
    parts = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"])
        # для власних перевірок Pydantic додає до тексту «Value error, »; тут він зайвий
        parts.append(f"{field}: {item['msg'].removeprefix('Value error, ')}")
    return "; ".join(parts)


def _run_tool(schema: type[BaseModel], function: Callable[..., dict], **arguments) -> dict:
    """Перевірити аргументи за схемою й виконати function(SOURCE, ...).

    Очікувану помилку (хибні аргументи, немає даних) повертаємо як {"error": текст}: модель прочитає
    її й виправить запит. Решту винятків не ловимо: це помилка в коді, її має бути видно.
    """
    try:
        params = schema(**arguments)
    except ValidationError as e:
        return {"error": _validation_text(e)}

    try:
        # саме перевірені значення: у params дати вже datetime, а в arguments ще рядки
        return function(SOURCE, **params.model_dump())
    except DataSourceError as e:
        return {"error": str(e)}


# ============================== Інструменти ==============================


@mcp.tool()
def get_resource_metrics(
    start: Annotated[str, _about(MetricsInput, "start")],
    end: Annotated[str, _about(MetricsInput, "end")],
    metrics: Annotated[list[str], _about(MetricsInput, "metrics")] = [],  # noqa: B006 — список лише читаємо
) -> dict:
    """Зведена статистика (min, max, avg) використання процесора, пам'яті та диска за період.

    Використовуй, коли користувач питає про навантаження або використання ресурсів за певний час.
    Запитуй лише ті метрики, які потрібні для відповіді. disk — скільки місця
    на диску зайнято, а не навантаження на диск. metrics_count — скільки замірів
    за період. Якщо їх немає, про це каже поле messages, а last_sample_at — час останнього заміру
    в усіх даних: назви його. Якщо запит хибний, відповідь містить лише поле error: виправ
    параметри й спробуй ще раз.
    """
    return _run_tool(MetricsInput, tools_legacy.resource_metrics, start=start, end=end, metrics=metrics)


@mcp.tool()
def get_inventory(
    at: Annotated[str | None, _about(InventoryInput, "at")] = None,
    sections: Annotated[list[str], _about(InventoryInput, "sections")] = [],  # noqa: B006 — список лише читаємо
    query: Annotated[str | None, _about(InventoryInput, "query")] = None,
) -> dict:
    """Опис системи ноутбука на заданий момент: залізо, ОС, драйвери, програми, автозапуск і служби.

    Використовуй, коли користувач питає, що встановлено, що запускається разом із системою, яка
    версія драйвера чи ОС, або яким був стан системи на певну дату. Повертає записи по секціях із
    найсвіжішого знімка, зробленого не пізніше за вказаний момент, дату цього знімка, його вік у
    годинах і позначку, чи він застарілий. Якщо даних немає або нічого не знайдено, причину пояснює
    поле messages. Якщо запит хибний, відповідь містить лише поле error: виправ параметри й спробуй
    ще раз.
    """
    arguments = {"sections": sections, "query": query}
    # at передаємо, лише коли його задано: поточний момент замість нього підставляє схема
    if at is not None:
        arguments["at"] = at
    return _run_tool(InventoryInput, tools_legacy.inventory, **arguments)


@mcp.tool()
def compare_snapshots(
    start: Annotated[str, _about(CompareInput, "start")],
    end: Annotated[str | None, _about(CompareInput, "end")] = None,
    sections: Annotated[list[str], _about(CompareInput, "sections")] = [],  # noqa: B006 — список лише читаємо
) -> dict:
    """Порівнює опис системи ноутбука на два моменти: що додано, видалено і змінено по секціях.

    Секції: залізо, ОС, драйвери, програми, автозапуск, служби. Використовуй, коли користувач питає,
    що змінилося за період: що встановлено чи видалено, коли оновився драйвер або ОС, що з'явилося в
    автозапуску. Якщо потрібен повний перелік на один момент, а не зміни, використовуй get_inventory.
    Для кожного моменту береться найсвіжіший знімок, зроблений не пізніше за нього. Повертає по
    секціях списки added, removed і changed; змінений запис подано парою before/after. Записи без
    змін не повертаються. Якщо порівняти неможливо або знімок застарілий, причину пояснює поле
    messages. Якщо запит хибний, відповідь містить лише поле error: виправ параметри й спробуй ще раз.
    """
    arguments = {"start": start, "sections": sections}
    if end is not None:
        arguments["end"] = end
    return _run_tool(CompareInput, tools_legacy.inventory_changes, **arguments)


@mcp.tool()
def disable_startup_item(
    name: Annotated[str, _about(DisableStartupInput, "name")],
    reason: Annotated[str, _about(DisableStartupInput, "reason")],
) -> dict:
    """Вимикає програму в автозапуску: вона не стартуватиме сама під час входу в систему.

    Програма лишається встановленою, запустити її можна вручну. Це дія, а не читання даних: вона
    змінює систему, тож виконується лише після підтвердження користувача. Викликай, тільки коли
    користувач просить вимкнути елемент автозапуску або погодився на це. Назву бери з get_inventory,
    секція startup. Повертає status: disabled — вимкнено; already_disabled — уже вимкнений;
    protected — елемент захищений і не вимикається ніколи; not_found — такого елемента немає, а поле
    available перелічує, що в автозапуску є. Змінює щось лише disabled. Якщо відповідь містить лише
    поле error, нічого не змінено.
    """
    return _run_tool(DisableStartupInput, tools_legacy.disable_startup, name=name, reason=reason)


# ============================== Resources: довідники лише для читання ==============================


@mcp.resource("laptop://data-summary")
def data_summary() -> str:
    """Які дані про ноутбук є: за які дні є заміри й знімки, коли зроблено останній."""
    try:
        return tools_legacy.data_summary(SOURCE)
    except DataSourceError as e:
        return f"Зведення недоступне: {e}"


@mcp.resource("laptop://protected-startup")
def protected_startup() -> str:
    """Які елементи автозапуску захищені: disable_startup_item не вимикає їх ніколи."""
    items = config.PROTECTED_STARTUP_ITEMS
    if not items:
        return "Захищених елементів автозапуску немає"
    return f"Захищені елементи автозапуску, їх не можна вимкнути: {', '.join(items)}"


# ============================== Prompts: шаблони завдань для моделі ==============================

# Стиль звіту → правило, яке потрапляє в шаблон замість {style_rule}.
REPORT_STYLES = {
    "simple": "пиши простими словами для людини без технічних знань: без жаргону, з цифр лише найважливіші",
    "technical": "пиши для фахівця: наводь цифри, версії, назви елементів і дати знімків",
}

REPORT_TEMPLATE = """\
Ти формуєш фінальну відповідь користувачеві за результатами роботи агентів підтримки ноутбука.

Питання користувача:
{question}

Що знайшли і зробили агенти:
{findings}

Як відповідати:
- відповідай на питання, а не переказуй роботу агентів по черзі
- спирайся лише на результати вище, нічого не додавай від себе
- якщо питають про причину, назви кожну можливу причину, яку знайшли агенти, поіменно; недоведену так і познач
- відсоток диска — це зайняте місце, а не навантаження: пиши про нього окремо від процесора й пам'яті
- якщо якихось даних бракує, скажи, чого саме
- про дію кажи «зроблено», лише якщо результати це підтверджують
- про кожне рішення користувача (рядки approval_gate) скажи, чим воно скінчилося; якщо він замінив назву, назви обидві
- {style_rule}

Відповідь пиши українською, коротко.
"""


@mcp.prompt()
def laptop_report(
    question: Annotated[str, Field(description="Питання користувача, дослівно.")],
    findings: Annotated[str, Field(description="Що знайшли і зробили агенти: текст їхніх результатів.")],
    style: Annotated[
        Literal[tuple(REPORT_STYLES)],
        Field(description="Стиль відповіді: simple — простими словами, technical — з цифрами й версіями."),
    ] = "simple",
) -> str:
    """Завдання для моделі: звести результати агентів в одну відповідь користувачеві."""
    # порожнє місце в завданні модель заповнила б вигадкою, тому пишемо прямо, що результатів немає
    findings = findings.strip() or "Агенти не повернули результатів"
    return REPORT_TEMPLATE.format(question=question, findings=findings, style_rule=REPORT_STYLES[style])


if __name__ == "__main__":
    mcp.run(transport="stdio")

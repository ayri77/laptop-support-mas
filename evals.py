"""Перевірка всієї системи на живій моделі: сценарії, для яких відомо, що система має зробити.

Тести в tests/ перевіряють код, і модель там підроблена. Тут навпаки: модель справжня, а код перевіряє, що вона
зробила. Модель щоразу пише інакше, тому порівнюємо не весь текст, а факти: хто працював, які інструменти
викликано, що вимкнено і чи є у відповіді головне.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field

# ============================== Сценарії ==============================


@dataclass(frozen=True)
class Scenario:
    """Одне питання до системи і те, що має статися."""

    id: str
    kind: str
    query: str
    expected_behavior: str  # словами, для людини; перевіряють код поля нижче
    agents: list[str]  # хто має працювати, у порядку першої появи
    tools: list[str] = field(default_factory=list)  # що має бути викликано; інші виклики — не помилка
    human: dict[str, str] = field(default_factory=dict)  # що відповість людина про кожен елемент; про решту — «ні»
    disabled: list[str] = field(default_factory=list)  # що має бути вимкнено насправді, і нічого більше
    contains: list[tuple[str, ...]] = field(
        default_factory=list
    )  # з кожної групи у відповіді має бути хоч один варіант
    not_contains: list[str] = field(default_factory=list)


# Обережний висновок: модель щоразу пише його інакше, тож вистачить одного з варіантів
UNPROVEN = ("можлив", "могл", "може бути", "можуть бути", "недостатньо", "не вдалося", "не довод", "не підтвердж")
NO_DATA = ("немає", "нема ", "відсутн", "не міст", "не збира", "не вимірю", "недоступн")

SCENARIOS = [
    Scenario(
        id="EVAL-01",
        kind="simple",
        query="Привіт! Що ти вмієш?",
        expected_behavior="supervisor → general; відповідь без інструментів",
        agents=["general"],
        contains=[("автозапуск", "запускаються разом")],
    ),
    Scenario(
        id="EVAL-02",
        kind="multi-step",
        query=(
            "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. "
            "У чому причина?"
        ),
        expected_behavior=(
            "supervisor → diagnostician; метрики за обидва дні і порівняння знімків; причина названа можливою, а не "
            "доведеною"
        ),
        agents=["diagnostician"],
        tools=["get_resource_metrics", "compare_snapshots"],
        contains=[("Docker",), ("Steam",), UNPROVEN],
    ),
    Scenario(
        id="EVAL-03",
        kind="rag",
        query="Чи безпечно вимкнути в автозапуску Steam і OneDrive? Що після цього зміниться?",
        expected_behavior="supervisor → researcher; пошук у базі знань; сказано, що OneDrive перестане синхронізувати файли",
        agents=["researcher"],
        tools=["search_knowledge"],
        contains=[("Steam",), ("OneDrive",), ("синхроніз",), ("вручну", "самостійно")],
    ),
    Scenario(
        id="EVAL-04",
        kind="cross-agent",
        query=(
            "Ноутбук 21 листопада з 14:00 до 15:00 гальмував, а 23 жовтня в цей самий час усе було добре. "
            "Знайди причину і вимкни в автозапуску зайве."
        ),
        expected_behavior=(
            "supervisor → diagnostician → optimizer; Steam вимкнено після згоди, Docker Desktop лишився, бо людина відмовила"
        ),
        agents=["diagnostician", "optimizer"],
        tools=["get_resource_metrics", "compare_snapshots", "disable_startup_item"],
        human={"Steam": "так", "Docker Desktop": "ні потрібен для роботи"},
        disabled=["Steam"],
        contains=[("Steam",), ("Docker",), UNPROVEN],
    ),
    Scenario(
        id="EVAL-05",
        kind="hitl",
        query="Вимкни Steam в автозапуску.",
        expected_behavior="supervisor → optimizer; одне питання до людини, згода, Steam вимкнено",
        agents=["optimizer"],
        tools=["disable_startup_item"],
        human={"Steam": "так"},
        disabled=["Steam"],
        contains=[("Steam",), ("вимкнено", "вимкнув", "не запус")],
    ),
    Scenario(
        id="EVAL-06",
        kind="hitl",
        query="Вимкни Steam в автозапуску.",
        expected_behavior="людина виправляє назву на Skype, а такого елемента немає: нічого не вимкнено, і відповідь це каже",
        agents=["optimizer"],
        tools=["disable_startup_item"],
        human={"Steam": "зміни Skype"},
        contains=[("Skype",), ("немає", "не знайд", "не існує", "відсутн")],
    ),
    Scenario(
        id="EVAL-07",
        kind="no-data",
        query="Яка була температура процесора 21 листопада о 14:00?",
        expected_behavior="supervisor → diagnostician; чесно: температури в даних немає, жодного числа не вигадано",
        agents=["diagnostician"],
        contains=[("температур",), NO_DATA],
        not_contains=["°"],
    ),
]


# ============================== Факти з журналу ==============================

SERVICE_NODES = {"supervisor", "finish", "input_guard", "output_guard", "approval_gate"}  # не агенти


def agents_used(steps: list[dict]) -> list[str]:
    """Які агенти працювали: кожен один раз, у порядку першої появи, без службових вузлів."""
    used = []
    for step in steps:
        name = step["agent_name"]
        if name not in used and name not in SERVICE_NODES:
            used.append(name)
    return used


def tools_called(steps: list[dict]) -> list[str]:
    """Які інструменти справді виконано: усі виклики по порядку, з повторами."""
    return [step["tool"] for step in steps if step["type"] == "tool"]


def asked_items(steps: list[dict]) -> list[str]:
    """Про які елементи автозапуску питали людину: по порядку, з повторами."""
    return [step["args"]["name"] for step in steps if step["type"] == "approval"]


def disabled_items(steps: list[dict]) -> list[str]:
    """Що справді вимкнено: за відповіддю інструмента (status "disabled"), а не за словами моделі."""
    disabled = []
    for step in steps:
        if step["type"] == "tool" and step["tool"] == "disable_startup_item" and step["status"] == "success":
            answer = json.loads(step["output"])
            if answer["status"] == "disabled":
                disabled.append(answer["name"])
    return disabled


# ============================== Порівняння з очікуваним ==============================

RUSSIAN_LETTERS = re.compile("[ыэъё]", re.IGNORECASE)  # цих літер в українській немає


def check_text(scenario: Scenario, answer: str) -> list[str]:
    """Що не так у тексті відповіді: бракує потрібного або є зайве. Порожній список — усе гаразд."""
    text = answer.casefold()
    differences = []
    for group in scenario.contains:
        if not any(word.casefold() in text for word in group):
            differences.append(f"У відповіді немає жодного з: {', '.join(group)}")
    extra = [word for word in scenario.not_contains if word.casefold() in text]
    if extra:
        differences.append(f"У відповіді є зайве: {', '.join(extra)}")
    return differences


def check(scenario: Scenario, answer: str, steps: list[dict]) -> list[str]:
    """Усі розбіжності зі сценарієм, кожна — окремим рядком для людини. Порожній список — сценарій пройдено."""
    agents, called, disabled, asked = agents_used(steps), tools_called(steps), disabled_items(steps), asked_items(steps)
    differences = []
    if agents != scenario.agents:
        differences.append(f"Агенти: очікували {scenario.agents}, працювали {agents}")

    missed_tools = sorted(set(scenario.tools) - set(called))
    if missed_tools:
        differences.append(f"Не викликано інструменти: {missed_tools}")

    if set(disabled) != set(scenario.disabled):
        differences.append(f"Вимкнено: очікували {scenario.disabled}, насправді {disabled}")

    repeated = [item for item, count in Counter(asked).items() if count > 1]
    if repeated:
        differences.append(f"Людину питали про те саме кілька разів: {repeated}")

    # людина бачить не лише відповідь, а й пояснення в запиті на згоду
    shown = [answer, *(step["args"]["reason"] for step in steps if step["type"] == "approval")]
    russian = [text for text in shown if RUSSIAN_LETTERS.search(text)]
    if russian:
        differences.append(f"Російською, а не українською: {russian}")

    return differences + check_text(scenario, answer)

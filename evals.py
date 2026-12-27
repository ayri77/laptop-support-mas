"""Перевірка всієї системи на живій моделі: сценарії, для яких відомо, що система має зробити.

Тести в tests/ перевіряють код, і модель там підроблена. Тут навпаки: модель справжня, а код перевіряє, що вона
зробила. Модель щоразу пише інакше, тому порівнюємо не весь текст, а факти: хто працював, які інструменти
викликано, що вимкнено і чи є у відповіді головне. Чи правда те, що там написано, каже модель-суддя (judge.py).

Запуск: uv run python evals.py — усі сценарії по три рази, результат в eval_results.json.
        uv run python evals.py EVAL-05 EVAL-06 — лише названі, результат у runs/eval_results.json.
        Назву можна повторити: EVAL-04 EVAL-04 EVAL-04 — той самий сценарій тричі, бо модель щоразу відповідає інакше.
Потрібен ключ OpenAI у .env. На запити підтвердження замість людини відповідає сценарій.
"""

import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from langsmith import tracing_context

from guardrails import RUSSIAN_TEXT
from hitl import parse_decision
from laptop_support import config
from laptop_support.app import open_mas
from laptop_support.judge import Judge, make_judge
from laptop_support.llm import make_llm
from mas_langgraph import new_state, thread
from observability import run_label, traced
from trajectory_logger import run_record, save_trajectory, tokens_by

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

REPEATS = 3  # модель щоразу відповідає інакше: один прогін нічого не каже про стабільність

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
            "supervisor → diagnostician; метрики за обидва дні і зміни в системі між ними; причина названа можливою, а не "
            "доведеною"
        ),
        agents=["diagnostician"],
        # чим знайдено зміни — порівнянням чи двома інвентаризаціями, — байдуже: Docker і Steam мають бути у відповіді
        tools=["get_resource_metrics"],
        contains=[("Docker",), ("Steam",), UNPROVEN],
    ),
    Scenario(
        id="EVAL-03",
        kind="rag",
        query="Чи безпечно вимкнути в автозапуску Steam і OneDrive? Що після цього зміниться?",
        expected_behavior="supervisor → researcher; пошук у базі знань; сказано, що OneDrive перестане синхронізувати файли",
        agents=["researcher"],
        tools=["search_knowledge"],
        contains=[("Steam",), ("OneDrive",), ("синхроніз",), ("ручн", "самостійно")],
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
        tools=["get_resource_metrics", "disable_startup_item"],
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
        if step["type"] == "tool" and step["tool"] == "disable_startup_item" and step.get("status") == "success":
            answer = json.loads(step["output"])
            if answer["status"] == "disabled":
                disabled.append(answer["name"])
    return disabled


# ============================== Порівняння з очікуваним ==============================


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
    russian = [text for text in shown if RUSSIAN_TEXT.search(text)]
    if russian:
        differences.append(f"Російською, а не українською: {russian}")

    return differences + check_text(scenario, answer)


async def review(scenario: Scenario, answer: str, steps: list[dict], judge: Judge) -> list[str]:
    """Усі зауваження до прогону: спершу від коду (check), тоді від судді. Порожній список — сценарій пройдено."""
    differences = check(scenario, answer, steps)
    false_claims = await judge(scenario.query, answer, steps)
    return differences + [f"Неправда: {claim}" for claim in false_claims]


# ============================== Прогін одного сценарію ==============================


def human_answer(scenario: Scenario, request: dict) -> dict:
    """Рішення замість людини: що сценарій каже про елемент із запиту. Про елемент, якого в human немає, — «ні»."""
    return parse_decision(scenario.human.get(request["args"]["name"], "ні"))


async def play(graph: CompiledStateGraph, scenario: Scenario, run_config: dict) -> dict:
    """Поставити питання сценарію й довести граф до кінця, відповідаючи на кожну паузу. Повертає останній стан."""
    state = await graph.ainvoke(new_state(scenario.query), run_config)
    while state.get("__interrupt__"):
        answer = human_answer(scenario, state["__interrupt__"][0].value)
        state = await graph.ainvoke(Command(resume=answer), run_config)
    return state


async def run_scenario(graph: CompiledStateGraph, scenario: Scenario, judge: Judge) -> tuple[dict, dict]:
    """Один сценарій від чистого аркуша: рядок для eval_results.json і повний журнал прогону."""
    await graph.checkpointer.adelete_thread(scenario.id)
    config.ACTIONS_PATH.unlink(missing_ok=True)
    label = run_label(scenario.id)
    print(f"{label:<24}", end=" ", flush=True)

    answer, problems = "", []
    started = time.perf_counter()
    try:
        state = await play(graph, scenario, traced(thread(scenario.id), label, "eval", scenario.kind))
        answer = state["messages"][-1].text
    except Exception as error:  # noqa: BLE001 — один зламаний сценарій не має зупинити решту
        problems = [f"Прогін обірвався: {type(error).__name__}: {error}"]
    latency_ms = round((time.perf_counter() - started) * 1000)

    # журнал беремо з бази: після обриву там лишилися кроки, які встигли виконатися
    steps = (await graph.aget_state(thread(scenario.id))).values.get("trajectory", [])
    return await finished_run(scenario, label, answer, problems, latency_ms, steps, judge)


async def finished_run(
    scenario: Scenario,
    label: str,
    answer: str,
    problems: list[str],
    latency_ms: int,
    steps: list[dict],
    judge: Judge,
) -> tuple[dict, dict]:
    """Перевірити завершений прогін, надрукувати підсумок і скласти запис. Фреймворк тут уже не має значення."""
    if not problems:
        try:
            # суддя працює вже після графа: підписуємо його виклик так само, щоб у LangSmith він був поруч із прогоном
            with tracing_context(tags=["judge", scenario.kind], metadata={"thread_id": label}):
                problems = await review(scenario, answer, steps, judge)
        except Exception as error:  # noqa: BLE001 — без судді сценарій не перевірено, але решта має прогнатися
            problems = [f"Перевірка обірвалася: {type(error).__name__}: {error}"]
    result = {
        "scenario_id": scenario.id,
        "kind": scenario.kind,
        "run": label,
        "query": scenario.query,
        "expected_behavior": scenario.expected_behavior,
        "actual": answer,
        "result": "fail" if problems else "pass",
        "differences": problems,
        "latency_ms": latency_ms,
        "tokens": sum(row["input_tokens"] + row["output_tokens"] for row in tokens_by("agent_name", steps).values()),
        "agents_used": agents_used(steps),
        "tools_called": tools_called(steps),
        "asked": asked_items(steps),
        "disabled": disabled_items(steps),
    }
    print(f"{result['result']:<6}{latency_ms / 1000:>6.1f} с{result['tokens']:>8} токенів")
    for line in problems:
        print(f"    - {line}")
    return result, run_record(label, scenario.query, steps)


# ============================== Усі сценарії ==============================


def stability(results: list[dict]) -> dict[str, str]:
    """Скільки разів пройшов кожен сценарій: {"EVAL-02": "2 з 3"}, у порядку першої появи."""
    total = Counter(result["scenario_id"] for result in results)
    passed = Counter(result["scenario_id"] for result in results if result["result"] == "pass")
    return {scenario_id: f"{passed[scenario_id]} з {count}" for scenario_id, count in total.items()}


def summary(results: list[dict]) -> dict:
    """Вміст eval_results.json: частка пройдених прогонів, стабільність сценаріїв і запис про кожен прогін."""
    passed = sum(result["result"] == "pass" for result in results)
    return {
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 2),
        "stability": stability(results),
        "scenarios": results,
    }


async def main(ids: list[str]) -> None:
    """Прогнати названі сценарії (без назв — усі), зберегти результати й журнали."""
    by_id = {scenario.id: scenario for scenario in SCENARIOS}
    unknown = [name for name in ids if name not in by_id]
    if unknown:
        sys.exit(f"Немає сценаріїв: {', '.join(unknown)}. Є: {', '.join(by_id)}")
    # спершу всі сценарії по одному разу, тоді знову: збій мережі не зіпсує всі три спроби одного сценарію
    chosen = [by_id[name] for name in ids or list(by_id) * REPEATS]
    judge = make_judge(make_llm(config.JUDGE_MODEL, config.JUDGE_REASONING_EFFORT))
    results, runs = [], []
    async with open_mas() as graph:
        for scenario in chosen:
            result, run = await run_scenario(graph, scenario, judge)
            results.append(result)
            runs.append(run)

    config.RUNS_DIR.mkdir(exist_ok=True)
    save_trajectory(runs, config.RUNS_DIR / "evals.json")
    report = summary(results)
    # частковий прогін не має затерти повний
    path = config.RUNS_DIR / config.EVAL_RESULTS_PATH.name if ids else config.EVAL_RESULTS_PATH
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print()
    for scenario_id, passed in report["stability"].items():
        print(f"{scenario_id}  {passed}")
    print(f"\nПройдено {report['passed']} з {report['total']}. Результати: {path.relative_to(config.PROJECT_DIR)}")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(sys.argv[1:]))

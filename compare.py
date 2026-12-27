"""Порівняння двох версій системи: LangGraph (mas_langgraph.py) і CrewAI (mas_crewai.py).

Обидві проходять ті самі сценарії з evals.py, з тими самими відповідями людини, тією самою моделлю й суддею.
Прогони LangGraph беремо готові, з eval_results.json; тут проганяємо лише CrewAI.

Запуск: uv run --project crewai_env python compare.py — усі сценарії по три рази, тоді docs/comparison.md.
        uv run --project crewai_env python compare.py EVAL-04 — лише названі, без звіту.
        uv run --project crewai_env python compare.py report — лише звіт зі збережених результатів, без моделі.
"""

import ast
import asyncio
import json
import sys
import time
from pathlib import Path
from statistics import median

from evals import REPEATS, SCENARIOS, Scenario, finished_run, human_answer, stability, summary
from laptop_support import config
from laptop_support.judge import Judge, make_judge
from laptop_support.llm import make_llm
from observability import flush_tracing, run_label, setup_tracing
from trajectory_logger import save_trajectory

# ============================== Код і час ==============================

# Рахуємо лише те, що пов'язує систему з фреймворком. Інструменти, захист, база знань і промпти спільні.
# None — увесь файл, інакше лише названі функції та класи.
LANGGRAPH_CODE = {
    "mas_langgraph.py": None,
    "laptop_support/react_agent.py": None,
    "laptop_support/safety.py": None,
    "laptop_support/optimizer.py": None,
    "laptop_support/app.py": None,
    "hitl.py": ("collect_proposals", "propose", "add_proposals", "make_approval_gate"),
    "trajectory_logger.py": ("StepRecorder", "record_steps", "record_step", "logged"),
}
CREWAI_CODE = {"mas_crewai.py": None}

# Початок назви кроку в таблиці «Час» із docs/plan.md
LANGGRAPH_STEPS = ("2.", "3.1 б", "3.2 б", "3.3 б", "3.4 б", "3.5")
CREWAI_STEPS = ("5 а", "5 б", "5 в")


def code_lines(source: str, names: tuple[str, ...] | None = None) -> int:
    """Скільки рядків коду, без порожніх, коментарів і докстрингів. names — лише ці функції та класи."""
    tree = ast.parse(source)
    parts = tree.body if names is None else [node for node in tree.body if getattr(node, "name", None) in names]
    if names and len(parts) != len(names):
        raise ValueError(f"Не всі назви знайдено: {names}")
    counted, docstrings = set(), set()
    for part in parts:
        first = min([part.lineno, *(item.lineno for item in getattr(part, "decorator_list", []))])
        counted.update(range(first, part.end_lineno + 1))
        for node in ast.walk(part):
            # рядок, який нічому не присвоєно, — це докстринг
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                docstrings.update(range(node.lineno, node.end_lineno + 1))
    lines = source.splitlines()
    text = [lines[number - 1].strip() for number in counted - docstrings]
    return sum(bool(line) and not line.startswith("#") for line in text)


def total_code(files: dict[str, tuple[str, ...] | None]) -> int:
    """Рядки коду в усіх названих файлах разом."""
    return sum(
        code_lines((config.PROJECT_DIR / path).read_text(encoding="utf-8"), names) for path, names in files.items()
    )


def dev_minutes(plan: str, steps: tuple[str, ...]) -> int:
    """Скільки хвилин записано в таблиці «Час» на кроки, назви яких починаються з steps."""
    total = 0
    for line in plan.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 3 and cells[2].isdigit() and cells[1].startswith(steps):
            total += int(cells[2])
    return total


# ============================== Виміри ==============================


def measure(results: list[dict]) -> dict[str, dict]:
    """Прогони одного сценарію → один рядок таблиці: скільки пройдено, медіана токенів і секунд.

    Медіана, а не середнє: один невдалий прогін на багато токенів не має змінити весь рядок.
    """
    table = {}
    for scenario_id, passed in stability(results).items():
        # evals проганяє сценарії по колу, тож прогони одного сценарію в списку не поруч
        runs = [row for row in results if row["scenario_id"] == scenario_id]
        table[scenario_id] = {
            "passed": passed,
            "tokens": round(median(row["tokens"] for row in runs)),
            "seconds": round(median(row["latency_ms"] for row in runs) / 1000, 1),
        }
    return table


def comparison(langgraph: list[dict], crewai: list[dict], plan: str) -> str:
    """Текст docs/comparison.md."""
    first, second = measure(langgraph), measure(crewai)
    kinds = {scenario.id: scenario.kind for scenario in SCENARIOS}
    lines = [
        "# LangGraph і CrewAI: виміри",
        "",
        "Файл створює `compare.py`. Кожен сценарій пройдено кілька разів; токени й секунди — медіана.",
        "Токени судді не враховано. Людину замінює сценарій, тож очікування відповіді в час не входить.",
        "",
        "| Сценарій | Пройдено: LangGraph | CrewAI | Токени: LangGraph | CrewAI | Секунди: LangGraph | CrewAI |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in first:
        a, b = first[name], second[name]
        lines.append(
            f"| {name} {kinds[name]} | {a['passed']} | {b['passed']} | {a['tokens']} | {b['tokens']} "
            f"| {a['seconds']} | {b['seconds']} |"
        )
    totals = [sum(row[key] for row in table.values()) for key in ("tokens", "seconds") for table in (first, second)]
    passed = [f"{sum(row['result'] == 'pass' for row in rows)} з {len(rows)}" for rows in (langgraph, crewai)]
    total_cells = [*passed, *map(str, totals[:2]), *(f"{seconds:.1f}" for seconds in totals[2:])]
    lines += [
        f"| **Разом** | {' | '.join(total_cells)} |",
        "",
        "| | LangGraph | CrewAI |",
        "|---|---|---|",
        f"| Рядків коду | {total_code(LANGGRAPH_CODE)} | {total_code(CREWAI_CODE)} |",
        f"| Час розробки, хв | {dev_minutes(plan, LANGGRAPH_STEPS)} | {dev_minutes(plan, CREWAI_STEPS)} |",
        "",
        "Код — без порожніх рядків, коментарів і докстрингів, лише те, що пов'язує систему з фреймворком: спільні",
        "інструменти, захист, база знань і промпти не враховано. Час — із таблиці «Час» у `docs/plan.md`.",
    ]
    return "\n".join(lines) + "\n"


# ============================== Прогін CrewAI ==============================


async def run_crewai(scenario: Scenario, prompts: dict, tools: list, llm, judge: Judge) -> tuple[dict, dict]:
    """Один сценарій на CrewAI від чистого аркуша. Повертає те саме, що run_scenario для LangGraph."""
    # імпорт тут, а не вгорі: звіт і тести працюють і без CrewAI
    from mas_crewai import Session, answer_question

    config.ACTIONS_PATH.unlink(missing_ok=True)
    label = run_label(f"crewai-{scenario.id}")
    print(f"{label:<30}", end=" ", flush=True)
    session = Session(ask=lambda request: human_answer(scenario, request))
    answer, problems = "", []
    started = time.perf_counter()
    try:
        # CrewAI синхронний, тож працює в окремому потоці
        answer = await asyncio.to_thread(answer_question, scenario.query, prompts, tools, session, llm)
    except Exception as error:  # noqa: BLE001 — один зламаний сценарій не має зупинити решту
        problems = [f"Прогін обірвався: {type(error).__name__}: {error}"]
    latency_ms = round((time.perf_counter() - started) * 1000)
    return await finished_run(scenario, label, answer, problems, latency_ms, session.steps, judge)


async def run_all(ids: list[str]) -> None:
    """Прогнати названі сценарії (без назв — усі по REPEATS разів) і зберегти результати."""
    from mas_crewai import load_prompts, load_tools, make_crew_llm

    by_id = {scenario.id: scenario for scenario in SCENARIOS}
    unknown = [name for name in ids if name not in by_id]
    if unknown:
        sys.exit(f"Немає сценаріїв: {', '.join(unknown)}. Є: {', '.join(by_id)}")
    llm = make_crew_llm()
    setup_tracing()  # у LangSmith потрапляють лише виклики судді: CrewAI туди сам не пише
    judge = make_judge(make_llm(config.JUDGE_MODEL, config.JUDGE_REASONING_EFFORT))
    prompts, tools = await load_prompts(), await asyncio.to_thread(load_tools, llm)
    results, runs = [], []
    for name in ids or list(by_id) * REPEATS:
        result, run = await run_crewai(by_id[name], prompts, tools, llm, judge)
        results.append(result)
        runs.append(run)
    flush_tracing()

    config.RUNS_DIR.mkdir(exist_ok=True)
    save_trajectory(runs, config.RUNS_DIR / "crewai-evals.json")
    # частковий прогін не має затерти повний
    path = config.RUNS_DIR / config.CREWAI_RESULTS_PATH.name if ids else config.CREWAI_RESULTS_PATH
    path.write_text(json.dumps(summary(results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print()
    for scenario_id, passed in stability(results).items():
        print(f"{scenario_id}  {passed}")


def load_results(path: Path) -> list[dict]:
    """Записи про прогони з файлу, який створили evals.py або compare.py."""
    return json.loads(path.read_text(encoding="utf-8"))["scenarios"]


def write_report() -> None:
    """Скласти docs/comparison.md зі збережених результатів і показати його."""
    plan = (config.PROJECT_DIR / "docs" / "plan.md").read_text(encoding="utf-8")
    text = comparison(load_results(config.EVAL_RESULTS_PATH), load_results(config.CREWAI_RESULTS_PATH), plan)
    config.COMPARISON_PATH.write_text(text, encoding="utf-8")
    print(f"\n{text}")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    names = sys.argv[1:]
    if names != ["report"]:
        asyncio.run(run_all(names))
    if names in ([], ["report"]):
        write_report()

"""Живий прогін CrewAI-версії на тих самих питаннях, що й demo_mas.py.

Запуск: uv run --project crewai_env python demo_crewai.py both
Замість both — інша назва з QUESTIONS, all (усі підряд) або власне питання в лапках. Журнал — у runs/.
"""

import asyncio
import sys
import time

from crewai.events.event_bus import crewai_event_bus

from demo_mas import QUESTIONS, ask_person, print_tokens
from laptop_support import config
from mas_crewai import Session, answer_question, load_prompts, load_tools, make_crew_llm
from observability import run_label
from trajectory_logger import run_record, save_trajectory


def step_lines(step: dict) -> list[str]:
    """Рядки для консолі про один запис журналу."""
    match step["type"]:
        case "model":
            lines = []
            for call in step["calls"]:
                if "coworker" in call["args"]:  # доручення менеджера
                    lines.append(f"[{step['agent_name']}] -> {call['args']['coworker']}")
                else:
                    lines.append(f"    -> {call['tool']}({call['args']})")
            return lines
        case "tool" if "error" in step:
            return [f"    <- {step['tool']}: {step['error']}"]
        case "tool":
            return [f"    <- {step['tool']}: {step['status']}, {len(step['output'])} символів"]
        case "guard":
            return [f"    захист {step['agent_name']}: {step['reason']}"]
    return []


class LiveJournal(list):
    """Журнал, який одразу показує кожен новий запис у консолі."""

    def append(self, step: dict) -> None:
        super().append(step)
        for line in step_lines(step):
            print(line)


def ask_after_events(request: dict) -> dict:
    """ask_person, але спершу дочекатися рядків журналу: вони йдуть у фоні й розірвали б запит."""
    crewai_event_bus.flush()
    return ask_person(request)


def ask(name: str, question: str, prompts: dict, tools: list, llm) -> dict:
    """Поставити одне питання з чистого аркуша, показати хід роботи й повернути запис прогону."""
    label = run_label(f"crewai-{name}")
    print(f"ПРОГІН: {label}\nПИТАННЯ: {question}\n")
    config.ACTIONS_PATH.unlink(missing_ok=True)
    session = Session(ask=ask_after_events, steps=LiveJournal())
    started = time.monotonic()
    answer = answer_question(question, prompts, tools, session, llm)
    print(f"\nВІДПОВІДЬ ({time.monotonic() - started:.0f} с):\n{answer}")
    print_tokens(session.steps)
    return run_record(label, question, session.steps)


def main(name: str) -> None:
    """Одне питання або всі готові."""
    questions = QUESTIONS if name == "all" else {name if name in QUESTIONS else "own": QUESTIONS.get(name, name)}
    llm = make_crew_llm()
    tools, prompts = load_tools(llm), asyncio.run(load_prompts())
    runs = []
    for key, question in questions.items():
        if len(questions) > 1:
            print(f"\n{'=' * 30} {key} {'=' * 30}")
        runs.append(ask(key, question, prompts, tools, llm))
    config.RUNS_DIR.mkdir(exist_ok=True)
    save_trajectory(runs, config.RUNS_DIR / f"crewai-{'all' if name == 'all' else next(iter(questions))}.json")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit(f"Вкажи одне питання: своє в лапках або готове (all, {', '.join(QUESTIONS)})")
    main(sys.argv[1])

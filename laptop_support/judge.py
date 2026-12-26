"""Модель-суддя: чи правда те, що написано у відповіді. Дії агентів перевіряє код в evals.py, а суддя — лише зміст.

Суддя теж модель і теж помиляється, тож спершу перевіряємо його самого на відповідях, які вже прочитала людина:
data/judge_cases.json, 18 правдивих і 11 з неправдою (6 справжніх, 5 зіпсовано навмисно).

Запуск перевірки: uv run python -m laptop_support.judge. Потрібен ключ OpenAI у .env.
"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import tracing_context
from pydantic import BaseModel, Field

from laptop_support import config
from laptop_support.laptop_source import SnapshotSource
from laptop_support.llm import make_llm
from laptop_support.prompts import JUDGE_PROMPT, JUDGE_TASK
from observability import flush_tracing, setup_tracing
from tools_legacy import data_summary
from trajectory_logger import record_steps, tokens_by

# (питання, відповідь, кроки журналу) → неправдиві твердження; порожній список — усе правда
Judge = Callable[[str, str, list[dict]], Awaitable[list[str]]]


class Verdict(BaseModel):
    """Висновок судді про одну відповідь."""

    # reasoning стоїть першим: спершу звірити, а вже тоді вирішувати
    reasoning: str = Field(description="Коротко: які твердження перевірено і з якими фактами їх звірено.")
    false_claims: list[str] = Field(
        description="Неправдиві твердження: цитата з відповіді і що насправді у фактах. Порожній список, якщо все правда."
    )


def facts(steps: list[dict]) -> str:
    """Факти для судді з журналу: що повернули інструменти і що вирішила людина. Слова моделі — не факти."""
    lines = []
    for step in steps:
        if step["type"] == "tool":
            args = json.dumps(step["args"], ensure_ascii=False)
            if step.get("error"):
                result = f"помилка {step['error']}"
            else:
                result = step["output"]
            lines.append(f"Інструмент {step['tool']} {args}: {result}")
        elif step["type"] == "approval":
            args = json.dumps(step["args"], ensure_ascii=False)
            decision = json.dumps(step["decision"], ensure_ascii=False)
            lines.append(f"Рішення людини про {step['tool']} {args}: {decision}")
    return "\n".join(lines) or "Інструменти не викликалися"


def make_judge(llm: BaseChatModel) -> Judge:
    """Суддя на моделі llm."""
    system = SystemMessage(JUDGE_PROMPT.format(data_summary=data_summary(SnapshotSource())))
    strict = llm.with_structured_output(Verdict)

    async def judge(question: str, answer: str, steps: list[dict]) -> list[str]:
        """Неправдиві твердження у відповіді на питання."""
        task = JUDGE_TASK.format(question=question, facts=facts(steps), answer=answer)
        verdict = await strict.ainvoke([system, HumanMessage(task)], {"run_name": "judge"})
        return verdict.false_claims

    return judge


# ============================== Перевірка самого судді ==============================


def agreement(rows: list[dict]) -> str:
    """Підсумок: скільки неправди суддя знайшов і до скількох правдивих відповідей причепився."""
    false = [row for row in rows if row["expected"] == "fail"]
    true = [row for row in rows if row["expected"] == "pass"]
    found = sum(row["verdict"] == "fail" for row in false)
    nagged = sum(row["verdict"] == "fail" for row in true)
    return f"Знайшов неправду: {found} з {len(false)}. Даремно причепився: {nagged} з {len(true)}."


async def check_judge(judge: Judge, cases: list[dict]) -> list[dict]:
    """Дати судді всі відповіді, по кілька одночасно. Повертає рядок про кожну, у тому самому порядку."""
    limit = asyncio.Semaphore(config.JUDGE_PARALLEL)

    async def one(case: dict) -> dict:
        async with limit:
            with record_steps("judge") as steps, tracing_context(metadata={"thread_id": case["id"]}):
                claims = await judge(case["question"], case["answer"], case["steps"])
        verdict = "fail" if claims else "pass"
        print(
            f"{'✓' if verdict == case['expected'] else '✗'} {case['id']:<28} чекали {case['expected']}, суддя: {verdict}"
        )
        for claim in claims:
            print(f"      {claim}")
        usage = tokens_by("agent_name", steps).get("judge", {"input_tokens": 0, "output_tokens": 0})
        return {
            "id": case["id"],
            "expected": case["expected"],
            "note": case["note"],
            "verdict": verdict,
            "false_claims": claims,
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
        }

    return await asyncio.gather(*(one(case) for case in cases))


async def main() -> None:
    """Перевірити суддю на розмічених відповідях і зберегти його висновки."""
    llm = make_llm(config.JUDGE_MODEL, config.JUDGE_REASONING_EFFORT)
    if setup_tracing():
        print("Трасування LangSmith увімкнено")
    print(f"Суддя: {llm.model_name}\n")
    cases = json.loads(config.JUDGE_CASES_PATH.read_text(encoding="utf-8"))
    rows = await check_judge(make_judge(llm), cases)
    flush_tracing()

    config.RUNS_DIR.mkdir(exist_ok=True)
    path = config.RUNS_DIR / "judge.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    spent = [sum(row[key] for row in rows) for key in ("input_tokens", "output_tokens")]
    print(f"\n{agreement(rows)}\nТокенів: {spent[0]} вхідних, {spent[1]} вихідних.")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8, а відповіді українською
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())

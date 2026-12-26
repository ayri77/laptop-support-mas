"""Траєкторія MAS: журнал кроків усіх агентів, у кожному записі — agent_name.

Основа — логер із ДЗ №1 і №2. Там він наприкінці розбирав переписку одного агента; тут переписка лишається
всередині агентів, тож кроки записуємо одразу, коли модель або інструмент відповіли.
"""

import json
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook

from laptop_support import config

# ============================== Запис одного кроку ==============================


def model_step(message: AIMessage) -> dict:
    """Запис про відповідь моделі: текст, які інструменти вона викликає і скільки токенів витрачено."""
    return {
        "type": "model",
        "text": message.text,
        "calls": [{"tool": call["name"], "args": call["args"]} for call in message.tool_calls],
        "usage": message.usage_metadata,
    }


def tool_step(message: ToolMessage, args: dict) -> dict:
    """Запис про роботу інструмента: назва, з якими аргументами викликано, чи вдалося і що повернув."""
    return {
        "type": "tool",
        "tool": message.name,
        "args": args,
        "status": message.status,
        "output": message.text,
    }


def guard_step(agent_name: str, reason: str) -> dict:
    """Запис про спрацювання захисту: хто зупинив запит і чому. Моделі тут немає, тож немає й токенів."""
    return {
        "agent_name": agent_name,
        "node": agent_name,
        "timestamp": datetime.now(config.timezone).isoformat(timespec="seconds"),
        "type": "guard",
        "reason": reason,
    }


def approval_step(call: dict, decision: dict) -> dict:
    """Запис про рішення людини: яку дію пропонували і що людина відповіла."""
    return {
        "agent_name": "approval_gate",
        "node": "approval_gate",
        "timestamp": datetime.now(config.timezone).isoformat(timespec="seconds"),
        "type": "approval",
        "tool": call["name"],
        "args": call["args"],
        "decision": decision,
    }


# ============================== Слухач: ловить усі виклики моделі й інструментів ==============================


class StepRecorder(AsyncCallbackHandler):
    """LangChain сам повідомляє йому про початок і кінець кожного виклику, також усередині підграфів."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.steps: list[dict] = []
        self._started: dict[UUID, dict] = {}  # виклики, які ще тривають

    def _start(self, run_id: UUID, metadata: dict | None, **details) -> None:
        # "optimizer:<id>|executor:<id>|model:<id>" → "optimizer/executor/model"
        path = (metadata or {}).get("langgraph_checkpoint_ns", "")
        node = "/".join(part.split(":")[0] for part in path.split("|"))
        self._started[run_id] = {
            "node": node,
            "at": datetime.now(config.timezone),
            "clock": time.monotonic(),
            **details,
        }

    def _finish(self, run_id: UUID, step: dict) -> None:
        call = self._started.pop(run_id)
        self.steps.append(
            {
                "agent_name": self.agent_name,
                "node": call["node"],
                "timestamp": call["at"].isoformat(timespec="seconds"),
                "duration_ms": round((time.monotonic() - call["clock"]) * 1000),
                **step,
            }
        )

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        self._start(run_id, metadata)

    async def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        self._finish(run_id, model_step(response.generations[0][0].message))

    async def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._finish(run_id, {"type": "model", "error": repr(error)})

    async def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, inputs=None, **kwargs) -> None:
        self._start(run_id, metadata, tool=serialized["name"], args=inputs or {})

    async def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        self._finish(run_id, tool_step(output, self._started[run_id]["args"]))

    async def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        call = self._started[run_id]
        self._finish(run_id, {"type": "tool", "tool": call["tool"], "args": call["args"], "error": repr(error)})


# Поки тут стоїть слухач, LangChain додає його до кожного виклику моделі та інструментів.
_recorder: ContextVar[StepRecorder | None] = ContextVar("step_recorder", default=None)
register_configure_hook(_recorder, inheritable=True)


@contextmanager
def record_steps(agent_name: str) -> Iterator[list[dict]]:
    """Записувати кроки агента, поки триває блок with. Віддає список, який поповнюється сам."""
    recorder = StepRecorder(agent_name)
    token = _recorder.set(recorder)
    try:
        yield recorder.steps
    finally:
        _recorder.reset(token)


def record_step(step: dict) -> None:
    """Дописати свій запис у журнал агента, який зараз працює. Поза record_steps нічого не робить."""
    recorder = _recorder.get()
    if recorder:
        recorder.steps.append(step)


# ============================== Обгортка вузла ==============================


def logged(agent_name: str, node: Callable[[dict], Awaitable[dict]]) -> Callable[[dict], Awaitable[dict]]:
    """Той самий вузол, але із записом: до його оновлення стану додається trajectory."""

    async def logged_node(state: dict) -> dict:
        """Запустити node під record_steps і додати записані кроки до того, що він повернув."""
        with record_steps(agent_name) as steps:
            update = await node(state)
        return {**update, "trajectory": steps}

    return logged_node


# ============================== Підрахунок і файл ==============================


def tokens_by(field: str, steps: list[dict]) -> dict[str, dict]:
    """Скільки викликів моделі й токенів припадає на кожне значення поля: agent_name або node."""
    tokens = {}
    for step in steps:
        usage = step.get("usage")
        if usage:
            name = step[field]
            row = tokens.setdefault(name, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            row["calls"] += 1
            row["input_tokens"] += usage["input_tokens"]
            row["output_tokens"] += usage["output_tokens"]

    return tokens


def run_record(run: str, question: str, steps: list[dict]) -> dict:
    """Один прогін для trajectory.json: підпис (той самий, що в LangSmith), питання, токени агентів, кроки з номерами."""
    return {
        "run": run,
        "question": question,
        "tokens": tokens_by("agent_name", steps),
        "steps": [{"n": n, **step} for n, step in enumerate(steps, start=1)],
    }


def save_trajectory(runs: list[dict], path: Path) -> None:
    """Записати прогони (кожен — з run_record) у файл; старий вміст замінюється."""
    path.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")

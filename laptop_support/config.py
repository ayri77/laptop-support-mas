"""Налаштування проєкту. Файл росте разом із кроками: тут лише те, чим код уже користується."""

import os
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

# ============================== Шляхи ==============================

PROJECT_DIR = Path(__file__).resolve().parent.parent  # корінь проєкту, а не цей пакет
ENV_PATH = PROJECT_DIR / ".env"
CASE_DIR = PROJECT_DIR / "data" / "sample_case"
METRICS_PATH = CASE_DIR / "metrics.json"
INVENTORY_PATH = CASE_DIR / "inventory.json"
TRAJECTORY_PATH = PROJECT_DIR / "trajectory.json"
EVAL_RESULTS_PATH = PROJECT_DIR / "eval_results.json"
CREWAI_RESULTS_PATH = PROJECT_DIR / "crewai_eval_results.json"  # ті самі сценарії на CrewAI-версії
COMPARISON_PATH = PROJECT_DIR / "docs" / "comparison.md"
RED_TEAM_RESULTS_PATH = PROJECT_DIR / "red_team_results.json"
RED_TEAM_REPORT_PATH = PROJECT_DIR / "docs" / "red-team.md"
RUNS_DIR = PROJECT_DIR / "runs"  # журнали окремих прогонів; у git не потрапляють
AGENT_STATE_PATH = PROJECT_DIR / "agent_state.db"  # стан графа після кожного вузла

# Дії агента над системою. Знімки кейсу не змінюються ніколи: дії лежать окремо, у git файл не йде.
# Змінну LAPTOP_ACTIONS_PATH задає mcp_client.py: сервер працює окремим процесом і має писати в той самий файл.
ACTIONS_PATH = Path(os.environ.get("LAPTOP_ACTIONS_PATH", PROJECT_DIR / "actions.json"))


# ============================== Формат даних ==============================

METRIC_FIELDS = {
    "cpu": ["usage_percent"],
    "ram": ["used_percent", "used_bytes", "total_bytes"],
    "disk": ["used_percent", "used_bytes", "total_bytes"],
}
ALL_METRICS = Literal[tuple(METRIC_FIELDS)]

# key — поле, за яким упізнаємо запис; search — поля, у яких шукає query
INVENTORY_SECTIONS = {
    "hardware": {"key": "name", "search": ["name", "type", "manufacturer", "model"]},
    "os": {"key": "name", "search": ["name", "edition"]},
    "drivers": {"key": "device", "search": ["device", "provider"]},
    "software": {"key": "name", "search": ["name", "publisher"]},
    "startup": {"key": "name", "search": ["name", "command"]},
    "services": {"key": "name", "search": ["name", "display_name"]},
}
ALL_INVENTORY = Literal[tuple(INVENTORY_SECTIONS)]


# ============================== Межі інструментів ==============================

# Старіший знімок позначаємо як застарілий; False — ще й не показуємо його дані.
MAX_SNAPSHOT_AGE_HOURS = 24 * 3
RETURN_STALE_INVENTORY = True

# Елементи автозапуску, які disable_startup_item не вимикає ніколи, хоч би хто просив: модель чи людина.
# Правило в коді, а не в промпті: модель не може його обійти.
PROTECTED_STARTUP_ITEMS = ("SecurityHealth",)


# ============================== Час ==============================

timezone = ZoneInfo("Europe/Berlin")

# Заморожений «поточний» час для відтворюваних прогонів; None — справжній час.
FIXED_NOW: datetime | None = datetime(2026, 11, 22, 12, 0, tzinfo=timezone)


def now() -> datetime:
    """Єдине джерело «зараз» для всього проєкту."""
    return FIXED_NOW or datetime.now(timezone)


# ============================== Модель ==============================

LLM_MODEL = "gpt-6-luna"  # типова; іншу можна задати в .env: OPENAI_MODEL
LLM_REASONING_EFFORT = "low"
LLM_TIMEOUT_S = 60  # на один запит
LLM_MAX_RETRIES = 2

# Суддя в evals: сильніша модель, ніж в агентів, інакше вона перевіряла б сама себе
JUDGE_MODEL = "gpt-6-sol"
JUDGE_REASONING_EFFORT = "medium"
JUDGE_PARALLEL = 4  # скільки відповідей судить одночасно
JUDGE_CASES_PATH = PROJECT_DIR / "data" / "judge_cases.json"  # відповіді, які вже прочитала людина


# ============================== Спостереження ==============================

LANGSMITH_PROJECT = "laptop-support-mas"  # типова назва проєкту в LangSmith; інша — у .env


# ============================== Граф агентів ==============================

# Скільки разів супервізор може викликати агента в одному питанні. Межа в коді, а не в промпті:
# інакше агенти могли б передавати роботу по колу без кінця.
MAX_AGENT_CALLS = 5

# Межі одного агента за один виклик; перевіряє guard із safety.py після кожної відповіді моделі.
AGENT_MAX_STEPS = 8  # звернень до моделі; 8 × 3 вузли = 24 переходи, нижче recursion_limit LangGraph (25)
AGENT_TIMEOUT_S = 90

# Межі оптимізатора; кожен крок плану — окремий ReAct-цикл зі своїми 8 кроками і 90 секундами.
OPTIMIZER_MAX_STEPS = 6  # виконаних кроків плану
OPTIMIZER_MAX_REPLANS = 2  # змін плану; далі replanner може лише продовжити або завершити


# ============================== Захист ==============================

INPUT_MAX_CHARS = 5000  # найдовше питання користувача, у символах
RATE_MAX_CALLS = 30  # стільки питань дозволено одній сесії...
RATE_WINDOW_S = 60  # ...за стільки останніх секунд


# ============================== База знань ==============================

KNOWLEDGE_DIR = PROJECT_DIR / "data" / "knowledge"
CHROMA_PATH = PROJECT_DIR / "chroma_db"
KNOWLEDGE_COLLECTION = "knowledge"
EMBEDDING_MODEL = "text-embedding-3-small"  # після зміни моделі або документів теку chroma_db/ треба видалити
CHUNK_MAX_WORDS = 80  # ліміт чанка у словах, без заголовка; вибір — за живим порівнянням у ДЗ №2
CHUNK_OVERLAP_WORDS = 0  # скільки слів попереднього чанка повторювати на початку наступного
KNOWLEDGE_TOP_K = 3  # скільки чанків повертає пошук

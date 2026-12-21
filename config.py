"""Налаштування проєкту. Файл росте разом із кроками: тут лише те, чим код уже користується."""

from pathlib import Path

# ============================== Шляхи ==============================

PROJECT_DIR = Path(__file__).resolve().parent
CASE_DIR = PROJECT_DIR / "data" / "sample_case"
METRICS_PATH = CASE_DIR / "metrics.json"
INVENTORY_PATH = CASE_DIR / "inventory.json"

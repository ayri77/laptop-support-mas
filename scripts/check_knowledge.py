"""Жива перевірка пошуку: десять контрольних запитів із ДЗ №2, іншими словами, ніж у документах.

Запуск: uv run python -m scripts.check_knowledge. Потрібен ключ OpenAI у .env: ембединги справжні.
У ДЗ №2 з локальною bge-m3 було 7 із 10 у топ-1 і 9 із 10 у топ-3. Вивід — у docs/knowledge_search_output.txt.
"""

import sys

from laptop_support import config
from laptop_support.knowledge import get_collection, search

OUTPUT_PATH = config.PROJECT_DIR / "docs" / "knowledge_search_output.txt"

# запит → документи, які вважаємо правильними
QUESTIONS = {
    "ноутбук довго вмикається після перезавантаження": {"01-startup-basics", "09-before-disabling-startup"},
    "чи можна прибрати Steam з автостарту": {"02-startup-safe-to-disable", "09-before-disabling-startup"},
    "вентилятор шумить, і все гальмує": {"04-high-cpu"},
    "на системному диску лишилося 5 гігабайт": {"05-disk-space"},
    "після оновлення відеокарта почала глючити": {"06-drivers"},
    "Chrome з'їдає всю пам'ять": {"03-high-ram"},
    "чому в графіку пропуски за кілька днів": {"08-data-collection"},
    "как откатить драйвер видеокарты": {"06-drivers"},  # російською: чи працює пошук між мовами
    "що означає список added у порівнянні": {"10-reading-snapshot-comparison"},
    "чи безпечно вимкнути службу Windows Update": {"07-services"},
}


def main() -> None:
    """Поставити всі запити, показати знайдене й частку влучань."""
    collection = get_collection()
    lines = [f"Модель: {config.EMBEDDING_MODEL}, чанків у базі: {collection.count()}", ""]
    top1 = top3 = 0
    for question, expected in QUESTIONS.items():
        results = search(collection, question, k=3)
        hits = [result["source"] in expected for result in results]
        top1 += hits[0]
        top3 += any(hits)
        lines.append(f"{'1' if hits[0] else '3' if any(hits) else '-'}  {question}")
        lines.extend(f"     {result['distance']:.3f}  {result['source']}" for result in results)
    lines += ["", f"топ-1: {top1} з {len(QUESTIONS)}, топ-3: {top3} з {len(QUESTIONS)}"]

    text = "\n".join(lines) + "\n"
    print(text)
    OUTPUT_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    # консоль Windows не завжди в UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    main()

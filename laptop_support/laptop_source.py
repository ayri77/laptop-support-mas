"""Джерело даних про ноутбук, окремо від інструментів.

Інструменти знають лише методи джерела (читання: metrics, snapshots, actions; запис: add_action) та помилку
DataSourceError. Зараз за ними стоять навчальні файли. Пізніше на їхнє місце можна поставити збирач із
справжнього ноутбука, не чіпаючи інструментів.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from laptop_support import config


class DataSourceError(Exception):
    """Дані прочитати не вдалося. Текст помилки побачить модель, тож шляхів до файлів у ньому немає."""


def _read_records(path: Path, key: str) -> list[dict]:
    """Список записів, що лежить у JSON-файлі path під ключем key."""
    try:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)[key]
    except FileNotFoundError as e:
        raise DataSourceError(f"Файлу {path.name} немає") from e
    except json.JSONDecodeError as e:
        raise DataSourceError(f"Файл {path.name} пошкоджений: це не JSON") from e
    except KeyError as e:
        raise DataSourceError(f"У файлі {path.name} немає ключа {key}") from e

    # null під ключем теж потрапляє сюди: None не є списком
    if not isinstance(records, list):
        raise DataSourceError(f"У файлі {path.name} під ключем {key} не список")
    return records


@dataclass(frozen=True)
class SnapshotSource:
    """Навчальні дані з файлів кейсу; дії агента — в окремому файлі."""

    metrics_path: Path = config.METRICS_PATH
    inventory_path: Path = config.INVENTORY_PATH
    # default_factory: шлях читаємо під час створення джерела, щоб тести могли його підмінити
    actions_path: Path = field(default_factory=lambda: config.ACTIONS_PATH)

    def metrics(self) -> list[dict]:
        """Усі заміри навантаження."""
        return _read_records(self.metrics_path, "samples")

    def snapshots(self) -> list[dict]:
        """Усі знімки системи."""
        return _read_records(self.inventory_path, "snapshots")

    def actions(self) -> list[dict]:
        """Виконані дії агента, у порядку виконання; файлу немає — дій ще не було."""
        if not self.actions_path.exists():
            return []
        return _read_records(self.actions_path, "actions")

    def add_action(self, action: dict) -> None:
        """Дописати дію у файл дій; попередні дії не змінюються."""
        actions = [*self.actions(), action]
        # спершу весь текст, потім запис: write_text одразу очищає файл, і збій у dumps стер би старі дії
        text = json.dumps({"actions": actions}, ensure_ascii=False, indent=2)
        self.actions_path.write_text(text, encoding="utf-8")

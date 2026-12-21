"""Джерело даних про ноутбук, окремо від інструментів.

Інструменти знають лише методи metrics() і snapshots() та помилку DataSourceError. Зараз за ними стоять
навчальні файли. Пізніше на їхнє місце можна поставити збирач із справжнього ноутбука, не чіпаючи інструментів.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import config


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
    """Навчальні дані з файлів кейсу."""

    metrics_path: Path = config.METRICS_PATH
    inventory_path: Path = config.INVENTORY_PATH

    def metrics(self) -> list[dict]:
        """Усі заміри навантаження."""
        return _read_records(self.metrics_path, "samples")

    def snapshots(self) -> list[dict]:
        """Усі знімки системи."""
        return _read_records(self.inventory_path, "snapshots")

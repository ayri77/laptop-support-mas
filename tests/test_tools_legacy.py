"""Тести перенесених інструментів: схеми параметрів і розрахунки (тести з ДЗ №1 і №2)."""

import json
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

import config
from laptop_source import SnapshotSource
from tools_legacy import (
    CompareInput,
    InventoryInput,
    MetricsInput,
    _apply_actions,
    _diff_section,
    _last_metrics_at,
    _matches,
    _snapshot_at,
    _state_at,
    _summarize,
    data_summary,
    disable_startup,
    inventory,
    inventory_changes,
    resource_metrics,
)

START = datetime(2026, 11, 21, 14, 0)
END = datetime(2026, 11, 21, 15, 0)


class TestMetricsInput:
    def test_start_after_end(self):
        with pytest.raises(ValidationError, match="start не може бути пізніше за end"):
            MetricsInput(start=END, end=START)

    def test_equal_dates(self):
        params = MetricsInput(start=START, end=START)
        assert params.start == params.end

    def test_naive_date_is_local(self):
        params = MetricsInput(start=START, end=END)
        assert params.start == START.replace(tzinfo=config.timezone)

    def test_other_timezone_is_converted(self):
        params = MetricsInput(start="2026-11-21T13:00:00+00:00", end=END)
        assert params.start.isoformat() == "2026-11-21T14:00:00+01:00"

    def test_future(self):
        with pytest.raises(ValidationError, match="раніше за поточний час"):
            MetricsInput(start=START, end=config.now() + timedelta(hours=1))

    def test_metrics_normalized(self):
        assert MetricsInput(start=START, end=END, metrics=["CPU", " ram ", "cpu"]).metrics == ["cpu", "ram"]

    def test_unknown_metric(self):
        with pytest.raises(ValidationError, match=r"Невідомі метрики: gpu\. Допустимі метрики: cpu, ram, disk"):
            MetricsInput(start=START, end=END, metrics=["cpu", "gpu"])


class TestSummarize:
    def test_summarize(self):
        assert _summarize([1, 2, 3]) == {"min": 1, "max": 3, "avg": 2.0}


class TestLastMetricsAt:
    @pytest.mark.parametrize(
        "times, expected",
        [
            (["2026-11-21T15:00:00+01:00"], "2026-11-21T15:00:00+01:00"),
            (["2026-11-21T17:00:00+01:00"], None),
            (["2026-11-21T16:00:00+01:00"], "2026-11-21T16:00:00+01:00"),
            ([], None),
            # перехід на зимовий час: 02:10+01:00 пізніше за 02:30+02:00
            (["2026-10-25T02:30:00+02:00", "2026-10-25T02:10:00+01:00"], "2026-10-25T02:10:00+01:00"),
        ],
    )
    def test_last(self, times, expected):
        moment = datetime.fromisoformat("2026-11-21T16:00:00+01:00")
        assert _last_metrics_at([{"timestamp": t} for t in times], moment) == expected


class TestResourceMetrics:
    def run(self, start, end, metrics):
        params = MetricsInput(start=start, end=end, metrics=metrics)
        return resource_metrics(SnapshotSource(), params.start, params.end, params.metrics)

    def test_period(self):
        assert self.run(START, END, ["cpu", "disk"]) == {
            "start": "2026-11-21T14:00:00+01:00",
            "end": "2026-11-21T15:00:00+01:00",
            "metrics_count": 13,
            "messages": [],
            "last_sample_at": "2026-11-21T15:00:00+01:00",
            "cpu": {"usage_percent": {"min": 17.7, "max": 84.8, "avg": 73.55}},
            "disk": {
                "used_percent": {"min": 78.4, "max": 78.6, "avg": 78.5},
                "used_bytes": {"min": 784_160_630_636, "max": 786_161_040_408, "avg": 785_160_835_522.0},
                "total_bytes": {"min": 1_000_204_886_016, "max": 1_000_204_886_016, "avg": 1_000_204_886_016},
            },
        }

    def test_no_data(self):
        assert self.run(datetime(2026, 10, 21, 14), datetime(2026, 10, 21, 15), ["cpu"]) == {
            "start": "2026-10-21T14:00:00+02:00",
            "end": "2026-10-21T15:00:00+02:00",
            "metrics_count": 0,
            "messages": ["За цей період даних немає"],
            "last_sample_at": "2026-11-21T15:00:00+01:00",
        }


class TestInventoryInput:
    def test_sections_normalized(self):
        assert InventoryInput(sections=["  hardware ", "DRIVERS", "os", "OS"]).sections == ["hardware", "drivers", "os"]

    def test_unknown_section(self):
        with pytest.raises(ValidationError, match=r"Невідомі секції: driver\. Допустимі секції: hardware, os"):
            InventoryInput(sections=["hardware", "driver"])

    def test_at_is_now_by_default(self, monkeypatch):
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 23, 8, tzinfo=config.timezone))
        assert InventoryInput().at == datetime(2026, 11, 23, 8, tzinfo=config.timezone)

    @pytest.mark.parametrize(
        "query, expected", [("Laptop", "Laptop"), (" Laptop  ", "Laptop"), ("   ", None), (None, None)]
    )
    def test_query(self, query, expected):
        assert InventoryInput(query=query).query == expected

    def test_query_is_text(self):
        with pytest.raises(ValidationError):
            InventoryInput(query=123)


class TestSnapshotAt:
    @pytest.mark.parametrize(
        "moment, expected",
        [
            (datetime(2026, 10, 22, 4), "2026-10-22T03:00:00+02:00"),
            (datetime(2026, 10, 22, 3), "2026-10-22T03:00:00+02:00"),
        ],
    )
    def test_nearest(self, moment, expected):
        snapshot = _snapshot_at(SnapshotSource().snapshots(), moment.replace(tzinfo=config.timezone))
        assert snapshot["collected_at"] == expected

    def test_too_early(self):
        moment = datetime(2026, 10, 20, 3, tzinfo=config.timezone)
        assert _snapshot_at(SnapshotSource().snapshots(), moment) is None


class TestMatches:
    @pytest.mark.parametrize(
        "fields, query, expected",
        [
            (["name", "type"], "laptop", True),
            (["manufacturer"], "demo", True),
            (["name", "type"], "notebook", False),
            (["serial"], "x", False),
            (["ram_total_bytes"], "343", False),
            (["name"], "steam laptop", True),  # досить одного слова з двох
            (["name"], "Steam, Laptop, Docker", True),
            (["name"], "steam,laptop", True),  # кома без пробілу теж ділить слова
            (["name", "type"], "steam docker", False),
            (["name"], "lap", True),  # частина слова теж підходить
        ],
    )
    def test_match(self, fields, query, expected):
        record = {"name": "Demo Laptop 16", "type": "laptop", "manufacturer": "Demo", "ram_total_bytes": 34359738368}
        assert _matches(record, fields, query) is expected


class TestInventory:
    def run(self, at, **arguments):
        return inventory(SnapshotSource(), **InventoryInput(at=at, **arguments).model_dump())

    def test_whole_snapshot(self):
        at = datetime(2026, 11, 21, 14)
        snapshot = _snapshot_at(SnapshotSource().snapshots(), at.replace(tzinfo=config.timezone))
        assert self.run(at) == {
            "at": "2026-11-21T14:00:00+01:00",
            "snapshot_at": "2026-11-21T03:00:00+01:00",
            "age_hours": 11.0,
            "stale": False,
            "sections": snapshot["sections"],
            "query": None,
            "messages": [],
        }

    def test_query(self):
        result = self.run(datetime(2026, 10, 22, 14), sections=["software", "drivers"], query="python")
        assert result["sections"] == {
            "software": [{"name": "Python", "version": "3.12.7", "publisher": "Python Software Foundation"}],
            "drivers": [],
        }
        assert result["messages"] == []

    def test_two_programs_in_one_query(self):
        # саме так шукала модель у прогоні evals 26.12: рядком цілком не знаходилося нічого
        result = self.run(datetime(2026, 11, 22, 12), sections=["startup"], query="Docker Desktop Steam")
        assert [record["name"] for record in result["sections"]["startup"]] == ["Docker Desktop", "Steam"]
        assert result["messages"] == []

    def test_no_snapshot(self):
        result = self.run(datetime(2026, 9, 22, 14))
        assert result["snapshot_at"] is None
        assert result["sections"] == {}
        assert result["messages"] == ["На цей момент знімків інвентаризації немає"]

    def test_stale_and_not_found(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        result = self.run(datetime(2026, 10, 22, 8), query="zzz")
        assert result["stale"] is True
        assert result["sections"] == {section: [] for section in config.INVENTORY_SECTIONS}
        assert result["messages"] == [
            "Дані інвентаризації застарілі",
            "За запитом «zzz» нічого не знайдено. Щоб побачити всі записи, виклич без query",
        ]

    def test_stale_is_hidden_by_settings(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", False)
        result = self.run(datetime(2026, 10, 22, 8))
        assert result["sections"] == {}
        assert len(result["messages"]) == 2

    def test_age_at_threshold_is_fresh(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
        assert self.run(datetime(2026, 10, 22, 4))["stale"] is False


class TestCompareInput:
    @pytest.mark.parametrize("end", [datetime(2026, 10, 23, 14, 50), datetime(2026, 10, 23, 14, 55)])
    def test_start_not_before_end(self, end):
        with pytest.raises(ValidationError, match="start має бути раніше за end"):
            CompareInput(start=datetime(2026, 10, 23, 14, 55), end=end)

    def test_future(self):
        with pytest.raises(ValidationError, match="раніше за поточний час"):
            CompareInput(start=START, end=config.now() + timedelta(hours=1))

    def test_end_is_now_by_default(self, monkeypatch):
        monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 23, 8, tzinfo=config.timezone))
        assert CompareInput(start=START).end == datetime(2026, 11, 23, 8, tzinfo=config.timezone)

    def test_sections_normalized(self):
        assert CompareInput(start=START, end=END, sections=["DRIVERS", "drivers"]).sections == ["drivers"]


GPU = {"name": "GPU", "version": "566.36"}
GPU_REORDERED = {"version": "566.36", "name": "GPU"}
GPU_UPDATED = {"name": "GPU", "version": "566.37"}
GPU_NO_VERSION = {"name": "GPU"}
WIFI = {"name": "Wi-Fi", "version": "23.80.0.4"}


class TestDiffSection:
    @pytest.mark.parametrize(
        "old, new, changes",
        [
            pytest.param([GPU, WIFI], [GPU, WIFI], {}, id="no-changes"),
            pytest.param([GPU, WIFI], [WIFI, GPU], {}, id="records-reordered"),
            pytest.param([GPU], [GPU_REORDERED], {}, id="fields-reordered"),
            pytest.param([], [WIFI, GPU], {"added": [WIFI, GPU]}, id="added"),
            pytest.param([GPU, WIFI], [WIFI], {"removed": [GPU]}, id="removed"),
            pytest.param([GPU], [GPU_UPDATED], {"changed": [{"before": GPU, "after": GPU_UPDATED}]}, id="changed"),
            pytest.param(
                [GPU], [GPU_NO_VERSION], {"changed": [{"before": GPU, "after": GPU_NO_VERSION}]}, id="field-lost"
            ),
        ],
    )
    def test_diff(self, old, new, changes):
        assert _diff_section(old, new, "name") == {"added": [], "removed": [], "changed": [], **changes}


class TestInventoryChanges:
    def run(self, start, end, **arguments):
        params = CompareInput(start=start, end=end, **arguments)
        return inventory_changes(SnapshotSource(), **params.model_dump())

    def test_changes(self):
        result = self.run(datetime(2026, 11, 9, 12), datetime(2026, 11, 16, 12), sections=["drivers", "startup"])
        assert result == {
            "start": {
                "at": "2026-11-09T12:00:00+01:00",
                "snapshot_at": "2026-11-09T03:00:00+01:00",
                "age_hours": 9.0,
                "stale": False,
            },
            "end": {
                "at": "2026-11-16T12:00:00+01:00",
                "snapshot_at": "2026-11-16T03:00:00+01:00",
                "age_hours": 9.0,
                "stale": False,
            },
            "sections": {
                "drivers": {
                    "added": [],
                    "removed": [],
                    "changed": [
                        {
                            "before": {"device": "GPU (discrete)", "provider": "NVIDIA", "version": "566.36"},
                            "after": {"device": "GPU (discrete)", "provider": "NVIDIA", "version": "572.16"},
                        }
                    ],
                },
                "startup": {
                    "added": [{"name": "Steam", "command": "steam.exe -silent", "enabled": True}],
                    "removed": [{"name": "Notion", "command": "Notion.exe --startup", "enabled": True}],
                    "changed": [],
                },
            },
            "messages": [],
        }

    @pytest.mark.parametrize(
        "start, end, message",
        [
            (datetime(2026, 10, 1, 12), datetime(2026, 11, 1, 12), "На момент start знімків інвентаризації немає"),
            (datetime(2026, 10, 1, 12), datetime(2026, 10, 5, 12), "На момент end знімків інвентаризації немає"),
            (
                datetime(2026, 11, 16, 5),
                datetime(2026, 11, 16, 12),
                "Після знімка на момент start нових знімків не було",
            ),
        ],
    )
    def test_nothing_to_compare(self, start, end, message):
        result = self.run(start, end)
        assert result["sections"] == {}
        assert result["messages"] == [message]

    @pytest.mark.parametrize(
        "max_age, start, end, message",
        [
            (12, datetime(2026, 10, 22, 12), datetime(2026, 10, 23, 20), "Знімок на момент end застарілий"),
            (3, datetime(2026, 11, 21, 8), datetime(2026, 11, 22, 5), "Знімок на момент start застарілий"),
        ],
    )
    def test_stale_is_still_compared(self, monkeypatch, max_age, start, end, message):
        monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", max_age)
        result = self.run(start, end)
        assert set(result["sections"]) == set(config.INVENTORY_SECTIONS)
        assert result["messages"] == [message]


# Дії агента: Steam вимкнено 22.11 о 10:00, останній знімок того дня зроблено о 03:00.
ACTION_AT = "2026-11-22T10:00:00+01:00"
STEAM_OFF = {"action": "disable_startup", "name": "Steam", "reason": "грають рідко", "at": ACTION_AT}
BEFORE = datetime(2026, 11, 22, 9, tzinfo=config.timezone)
AFTER = datetime(2026, 11, 22, 11, tzinfo=config.timezone)


def startup(state: dict) -> dict:
    """Секція startup за назвою: {name: запис}."""
    return {item["name"]: item for item in state["sections"]["startup"]}


class TestApplyActions:
    def test_disabled_and_marked(self):
        snapshot = _snapshot_at(SnapshotSource().snapshots(), AFTER)
        steam = startup(_apply_actions(snapshot, [STEAM_OFF], AFTER))["Steam"]
        assert steam == {
            **startup(snapshot)["Steam"],
            "enabled": False,
            "changed_by": "disable_startup",
            "changed_at": ACTION_AT,
        }

    def test_snapshot_is_not_changed(self):
        snapshot = _snapshot_at(SnapshotSource().snapshots(), AFTER)
        _apply_actions(snapshot, [STEAM_OFF], AFTER)
        assert startup(snapshot)["Steam"]["enabled"] is True


class TestStateAt:
    def test_without_actions_is_the_snapshot(self):
        source = SnapshotSource()
        assert _state_at(source, AFTER) == _snapshot_at(source.snapshots(), AFTER)

    def test_after_action(self):
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        assert startup(_state_at(source, AFTER))["Steam"]["enabled"] is False

    def test_before_action(self):
        # минуле не переписується: до дії елемент ще ввімкнений
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        assert startup(_state_at(source, BEFORE))["Steam"]["enabled"] is True

    def test_no_snapshot(self):
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        assert _state_at(source, datetime(2026, 10, 1, tzinfo=config.timezone)) is None


class TestToolsSeeActions:
    """inventory та inventory_changes беруть стан із _state_at, а не голий знімок."""

    def test_inventory(self):
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        result = inventory(source, **InventoryInput(at=AFTER, sections=["startup"]).model_dump())
        assert startup(result)["Steam"]["enabled"] is False

    def test_changes_between_snapshots(self):
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        params = CompareInput(start=datetime(2026, 11, 20, 12), end=AFTER, sections=["startup"])
        changed = inventory_changes(source, **params.model_dump())["sections"]["startup"]["changed"]
        assert [(c["before"]["name"], c["before"]["enabled"], c["after"]["enabled"]) for c in changed] == [
            ("Steam", True, False)
        ]

    def test_changes_within_one_snapshot(self):
        # новий знімок між моментами не з'явився, але дія була: про неї треба сказати
        source = SnapshotSource()
        source.add_action(STEAM_OFF)
        params = CompareInput(start=BEFORE, end=AFTER, sections=["startup"])
        result = inventory_changes(source, **params.model_dump())
        assert [c["after"]["name"] for c in result["sections"].get("startup", {}).get("changed", [])] == ["Steam"]
        assert result["messages"] == []


class TestDisableStartup:
    REASON = "стартує з системою, а грають рідко"

    def test_disabled(self):
        source = SnapshotSource()
        result = disable_startup(source, "Steam", self.REASON)
        now = config.now().isoformat()
        assert (result["status"], result["name"], result["at"]) == ("disabled", "Steam", now)
        assert source.actions() == [{"action": "disable_startup", "name": "Steam", "reason": self.REASON, "at": now}]

    def test_name_as_in_snapshot(self):
        source = SnapshotSource()
        assert disable_startup(source, " steam ", self.REASON)["name"] == "Steam"
        assert source.actions()[0]["name"] == "Steam"

    def test_twice(self):
        source = SnapshotSource()
        disable_startup(source, "Steam", self.REASON)
        assert disable_startup(source, "Steam", self.REASON)["status"] == "already_disabled"
        assert len(source.actions()) == 1

    def test_not_found(self):
        source = SnapshotSource()
        result = disable_startup(source, "Notion", self.REASON)
        assert result["status"] == "not_found"
        assert set(result["available"]) == set(startup(_state_at(source, config.now())))
        assert source.actions() == []

    @pytest.mark.parametrize("name", ["SecurityHealth", "securityhealth"])
    def test_protected(self, name):
        source = SnapshotSource()
        assert disable_startup(source, name, self.REASON)["status"] == "protected"
        assert source.actions() == []

    def test_protected_list_from_config(self, monkeypatch):
        monkeypatch.setattr(config, "PROTECTED_STARTUP_ITEMS", ("OneDrive",))
        assert disable_startup(SnapshotSource(), "OneDrive", self.REASON)["status"] == "protected"

    def test_case_file_is_not_changed(self):
        before = config.INVENTORY_PATH.read_bytes()
        disable_startup(SnapshotSource(), "Steam", self.REASON)
        assert config.INVENTORY_PATH.read_bytes() == before


class TestDataSummary:
    def summary(self, folder, metric_times, snapshot_times):
        """Зведення для кейсу, де є лише час записів."""
        metrics, snapshots = folder / "metrics.json", folder / "inventory.json"
        metrics.write_text(json.dumps({"samples": [{"timestamp": t} for t in metric_times]}), encoding="utf-8")
        snapshots.write_text(json.dumps({"snapshots": [{"collected_at": t} for t in snapshot_times]}), encoding="utf-8")
        return data_summary(SnapshotSource(metrics_path=metrics, inventory_path=snapshots))

    def test_case_data(self):
        assert data_summary(SnapshotSource()) == (
            "Наявні дані:\n"
            "- метрики cpu, ram, disk: замірів 39, дні: 2026-10-23, 2026-11-20, 2026-11-21;"
            " останній замір: 2026-11-21 15:00\n"
            "- знімки системи (hardware, os, drivers, software, startup, services): знімків 32,"
            " з 2026-10-22 до 2026-11-22; останній знімок: 2026-11-22 03:00"
        )

    def test_unordered_records(self, tmp_path):
        times = ["2026-11-20T10:00:00+01:00", "2026-11-18T10:00:00+01:00"]
        text = self.summary(tmp_path, times, times)
        assert "замірів 2, дні: 2026-11-18, 2026-11-20; останній замір: 2026-11-20 10:00" in text
        assert "знімків 2, з 2026-11-18 до 2026-11-20; останній знімок: 2026-11-20 10:00" in text

    def test_future_is_ignored(self, tmp_path):
        text = self.summary(tmp_path, ["2026-11-23T10:00:00+01:00"], ["2026-11-23T10:00:00+01:00"])
        assert "замірів немає" in text
        assert "знімків немає" in text

    def test_local_day(self, tmp_path):
        # 23:30 UTC — це вже наступний день за місцевим часом
        text = self.summary(tmp_path, ["2026-11-20T23:30:00+00:00"], [])
        assert "дні: 2026-11-21; останній замір: 2026-11-21 00:30" in text

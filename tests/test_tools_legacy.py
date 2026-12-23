"""Тести перенесених інструментів: схеми параметрів і розрахунки (тести з ДЗ №1 і №2)."""

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

import config
from laptop_source import SnapshotSource
from tools_legacy import MetricsInput, _last_metrics_at, _summarize, resource_metrics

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

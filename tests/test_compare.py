"""Тести compare.py: виміри, рядки коду, час розробки. Без моделі й без CrewAI."""

import pytest

from compare import (
    CREWAI_CODE,
    LANGGRAPH_CODE,
    LANGGRAPH_STEPS,
    code_lines,
    comparison,
    dev_minutes,
    load_results,
    measure,
    total_code,
)
from laptop_support import config


def run(scenario_id, tokens, latency_ms, result="pass"):
    return {"scenario_id": scenario_id, "tokens": tokens, "latency_ms": latency_ms, "result": result}


class TestMeasure:
    def test_three_runs_become_one_row(self):
        runs = [run("EVAL-02", 10000, 9000), run("EVAL-02", 90000, 50000, "fail"), run("EVAL-02", 12000, 11000)]
        assert measure(runs) == {"EVAL-02": {"passed": "2 з 3", "tokens": 12000, "seconds": 11.0}}

    def test_scenarios_are_mixed_in_the_file(self):
        """evals проганяє всі сценарії по колу, тож прогони одного сценарію в файлі не поруч."""
        runs = [run("EVAL-01", 100, 1000), run("EVAL-02", 900, 9000), run("EVAL-01", 300, 3000)]
        runs += [run("EVAL-02", 700, 7000), run("EVAL-01", 200, 2000), run("EVAL-02", 800, 8000)]
        assert measure(runs) == {
            "EVAL-01": {"passed": "3 з 3", "tokens": 200, "seconds": 2.0},
            "EVAL-02": {"passed": "3 з 3", "tokens": 800, "seconds": 8.0},
        }

    def test_order_of_first_appearance(self):
        runs = [run(name, 1, 1000) for name in ("EVAL-07", "EVAL-01", "EVAL-04", "EVAL-01")]
        assert list(measure(runs)) == ["EVAL-07", "EVAL-01", "EVAL-04"]

    def test_even_number_of_runs(self):
        """Медіана двох чисел — посередині між ними, а токени все одно цілі."""
        assert measure([run("EVAL-01", 100, 1000), run("EVAL-01", 201, 1500)]) == {
            "EVAL-01": {"passed": "2 з 2", "tokens": 150, "seconds": 1.2}
        }

    def test_seconds_have_one_digit(self):
        assert measure([run("EVAL-01", 5, 37046)])["EVAL-01"]["seconds"] == 37.0

    def test_no_runs(self):
        assert measure([]) == {}


SOURCE = '''"""Докстринг модуля."""

import os  # коментар після коду


def first(x):
    """Докстринг
    на два рядки."""
    # коментар
    return x


@decorator
def second():
    return """це дані,
    а не докстринг"""
'''


class TestCodeLines:
    def test_whole_file(self):
        assert code_lines(SOURCE) == 7

    def test_named_only(self):
        assert code_lines(SOURCE, ("first",)) == 2
        assert code_lines(SOURCE, ("second",)) == 4

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="third"):
            code_lines(SOURCE, ("third",))

    def test_project_files_exist(self):
        assert total_code(LANGGRAPH_CODE) > 100
        assert total_code(CREWAI_CODE) > 100


PLAN = """| Дата | Крок | Хвилини |
|---|---|---|
| 24.12 | 2.1 а) стан | 10 |
| 25.12 | 3.1 а) input_guardrail | 10 |
| 25.12 | 3.1 б) вузол input_guard | 15 |
| 27.12 | 5 а) CrewAI | 20 |
"""


class TestReport:
    def test_minutes(self):
        assert dev_minutes(PLAN, LANGGRAPH_STEPS) == 25
        assert dev_minutes(PLAN, ("5 а",)) == 20

    def test_table(self):
        text = comparison([run("EVAL-02", 10000, 9000)], [run("EVAL-02", 6000, 12000, "fail")], PLAN)
        assert "| EVAL-02 multi-step | 1 з 1 | 0 з 1 | 10000 | 6000 | 9.0 | 12.0 |" in text
        assert "| **Разом** | 1 з 1 | 0 з 1 | 10000 | 6000 | 9.0 | 12.0 |" in text
        assert "| Час розробки, хв | 25 | 20 |" in text

    def test_saved_langgraph_runs(self):
        table = measure(load_results(config.EVAL_RESULTS_PATH))
        assert len(table) == 7
        assert all(row["passed"] == "3 з 3" for row in table.values())

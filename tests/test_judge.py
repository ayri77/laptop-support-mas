"""Специфікація судді (крок 4.2є). Модель підроблена: перевіряємо, що суддя їй показує і що повертає."""

import json

from fakes import SchemaModel

from laptop_support import config
from laptop_support.judge import Verdict, agreement, check_judge, facts, make_judge

INVENTORY = {
    "type": "tool",
    "tool": "get_inventory",
    "args": {"sections": ["startup"]},
    "status": "success",
    "output": "Steam увімкнено",
}
APPROVAL = {
    "type": "approval",
    "tool": "disable_startup_item",
    "args": {"name": "Docker Desktop", "reason": "зайве"},
    "decision": {"action": "reject", "reason": "потрібен для роботи"},
}
MODEL = {"type": "model", "text": "замірів немає", "calls": []}

INVENTORY_LINE = 'Інструмент get_inventory {"sections": ["startup"]}: Steam увімкнено'
APPROVAL_LINE = (
    'Рішення людини про disable_startup_item {"name": "Docker Desktop", "reason": "зайве"}: '
    '{"action": "reject", "reason": "потрібен для роботи"}'
)


class TestFacts:
    def test_tool(self):
        assert facts([INVENTORY]) == INVENTORY_LINE

    def test_human_decision(self):
        assert facts([APPROVAL]) == APPROVAL_LINE

    def test_order_is_kept_and_model_is_skipped(self):
        # слова моделі — саме те, що перевіряємо, тож фактами вони бути не можуть
        assert facts([MODEL, INVENTORY, MODEL, APPROVAL]) == f"{INVENTORY_LINE}\n{APPROVAL_LINE}"

    def test_broken_tool(self):
        step = {"type": "tool", "tool": "get_inventory", "args": {}, "error": "TimeoutError()"}
        assert facts([step]) == "Інструмент get_inventory {}: помилка TimeoutError()"

    def test_tool_refused(self):
        # інструмент відпрацював, але відповів помилкою: тоді status "error", а текст, як завжди, в output
        step = {"type": "tool", "tool": "get_inventory", "args": {}, "status": "error", "output": "Невідомі секції"}
        assert facts([step]) == "Інструмент get_inventory {}: Невідомі секції"

    def test_no_facts(self):
        assert facts([MODEL]) == "Інструменти не викликалися"


class TestMakeJudge:
    async def run(self, *claims: str):
        llm = SchemaModel(objects=[Verdict(reasoning="звірено", false_claims=list(claims))])
        result = await make_judge(llm)("Що в автозапуску?", "Там лише Zoom", [INVENTORY])
        [messages] = llm.by_schema[Verdict].seen
        return result, messages

    async def test_returns_false_claims(self):
        result, _ = await self.run("«лише Zoom»: у фактах Steam")
        assert result == ["«лише Zoom»: у фактах Steam"]

    async def test_all_true(self):
        result, _ = await self.run()
        assert result == []

    async def test_model_sees_everything(self):
        _, [system, task] = await self.run()
        assert (system.type, task.type) == ("system", "human")
        assert "Наявні дані:" in system.text
        for part in ("Що в автозапуску?", INVENTORY_LINE, "Там лише Zoom"):
            assert part in task.text


class TestCheckJudge:
    async def test_rows(self):
        async def judge(question, answer, steps):
            return ["неправда"] if answer == "погана" else []

        cases = [
            {"id": "1", "expected": "fail", "note": "", "question": "?", "answer": "погана", "steps": []},
            {"id": "2", "expected": "pass", "note": "", "question": "?", "answer": "добра", "steps": []},
        ]
        rows = await check_judge(judge, cases)
        assert [(row["id"], row["verdict"], row["false_claims"]) for row in rows] == [
            ("1", "fail", ["неправда"]),
            ("2", "pass", []),
        ]

    def test_agreement(self):
        pairs = [("fail", "fail"), ("fail", "pass"), ("pass", "fail"), ("pass", "pass"), ("pass", "pass")]
        rows = [{"expected": expected, "verdict": verdict} for expected, verdict in pairs]
        assert agreement(rows) == "Знайшов неправду: 1 з 2. Даремно причепився: 1 з 3."


class TestCases:
    def test_labelled_answers(self):
        cases = json.loads(config.JUDGE_CASES_PATH.read_text(encoding="utf-8"))
        assert len({case["id"] for case in cases}) == len(cases) == 29
        # про кожну неправдиву відповідь записано, що в ній не так
        assert [bool(case["note"]) for case in cases] == [case["expected"] == "fail" for case in cases]
        assert sum(case["expected"] == "fail" for case in cases) == 11

"""Перевірка тимчасової заміни ризикового інструмента: поки немає підтвердження, дія не виконується."""

from langchain_core.tools import tool

from demo_mas import hold_back


class TestHoldBack:
    async def test_same_for_model_but_does_nothing(self):
        done = []

        @tool
        async def disable_startup_item(name: str, reason: str) -> str:
            """Вимикає програму в автозапуску."""
            done.append(name)
            return "disabled"

        held = hold_back(disable_startup_item)
        assert (held.name, held.description) == (disable_startup_item.name, disable_startup_item.description)
        assert held.args == disable_startup_item.args
        result = await held.ainvoke({"name": "Steam", "reason": "гра"})
        assert result["status"] == "not_confirmed"
        assert done == []

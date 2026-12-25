"""Специфікація траєкторії (крок 2.6). Без моделі й мережі."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from trajectory_logger import model_step, tool_step

USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


class TestModelStep:
    def test_text_answer(self):
        assert model_step(AIMessage("Заважав Steam", usage_metadata=USAGE)) == {
            "type": "model",
            "text": "Заважав Steam",
            "calls": [],
            "usage": USAGE,
        }

    def test_tool_calls(self):
        # від виклику лишаємо назву й аргументи; службовий id у журналі не потрібен
        message = AIMessage(
            "",
            tool_calls=[
                {"name": "get_inventory", "args": {"sections": ["startup"]}, "id": "1"},
                {"name": "search_knowledge", "args": {"query": "Steam"}, "id": "2"},
            ],
        )
        assert model_step(message)["calls"] == [
            {"tool": "get_inventory", "args": {"sections": ["startup"]}},
            {"tool": "search_knowledge", "args": {"query": "Steam"}},
        ]

    def test_blocks_become_text(self):
        # Responses API повертає список блоків: у журналі має бути рядок
        message = AIMessage([{"type": "reasoning", "summary": []}, {"type": "text", "text": "Готово"}])
        assert model_step(message)["text"] == "Готово"

    def test_unknown_usage(self):
        assert model_step(AIMessage("Готово"))["usage"] is None

    def test_json_ready(self):
        json.dumps(model_step(AIMessage("Готово", usage_metadata=USAGE)))


class TestToolStep:
    def test_success(self):
        message = ToolMessage("знайдено 4 елементи", name="get_inventory", tool_call_id="1")
        assert tool_step(message, {"sections": ["startup"]}) == {
            "type": "tool",
            "tool": "get_inventory",
            "args": {"sections": ["startup"]},
            "status": "success",
            "output": "знайдено 4 елементи",
        }

    def test_error_status(self):
        message = ToolMessage("немає такої секції", name="get_inventory", tool_call_id="1", status="error")
        assert tool_step(message, {})["status"] == "error"

    def test_blocks_become_text(self):
        # інструменти MCP повертають список блоків
        message = ToolMessage([{"type": "text", "text": "готово"}], name="get_inventory", tool_call_id="1")
        assert tool_step(message, {})["output"] == "готово"

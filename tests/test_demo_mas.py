"""Перевірка допоміжних функцій демо: питання до людини й маршрут агентів."""

from demo_mas import ask_person, route_of


class TestAskPerson:
    def test_asks_again_until_clear(self, monkeypatch, capsys):
        answers = iter(["", "може", "так"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
        request = {"message": "Підтвердити?", "tool": "disable_startup_item", "args": {"name": "Steam"}}
        assert ask_person(request) == {"action": "approve"}
        assert next(answers, None) is None
        assert "name: Steam" in capsys.readouterr().out


class TestRouteOf:
    def test_agents_in_order_without_repeats(self):
        names = ["supervisor", "diagnostician", "diagnostician", "supervisor", "optimizer", "supervisor", "finish"]
        assert route_of([{"agent_name": name} for name in names]) == "diagnostician → optimizer"

    def test_agent_called_twice(self):
        names = ["supervisor", "researcher", "supervisor", "optimizer", "supervisor", "researcher"]
        assert route_of([{"agent_name": name} for name in names]) == "researcher → optimizer → researcher"

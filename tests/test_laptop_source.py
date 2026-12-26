"""Специфікація джерела даних (крок 1.1) і файлу дій (крок 1.2)."""

import json

import pytest

from laptop_support.laptop_source import DataSourceError, SnapshotSource, _read_records


@pytest.fixture
def write(tmp_path):
    """Записати текст у тимчасовий файл і повернути шлях до нього."""

    def _write(text, name="metrics.json"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return _write


class TestReadRecords:
    def test_returns_list_under_key(self, write):
        path = write(json.dumps({"note": "зайве", "samples": [{"a": 1}, {"a": 2}]}))
        assert _read_records(path, "samples") == [{"a": 1}, {"a": 2}]

    def test_reads_utf8(self, write):
        path = write(json.dumps({"samples": [{"name": "Їжак"}]}, ensure_ascii=False))
        assert _read_records(path, "samples") == [{"name": "Їжак"}]

    def test_empty_list_is_not_an_error(self, write):
        assert _read_records(write('{"samples": []}'), "samples") == []

    def test_missing_file(self, tmp_path):
        with pytest.raises(DataSourceError, match="metrics.json"):
            _read_records(tmp_path / "metrics.json", "samples")

    def test_broken_json(self, write):
        with pytest.raises(DataSourceError, match="metrics.json"):
            _read_records(write('{"samples": ['), "samples")

    def test_missing_key(self, write):
        with pytest.raises(DataSourceError, match="samples"):
            _read_records(write('{"other": []}'), "samples")

    @pytest.mark.parametrize("text", ['{"samples": {"a": 1}}', '{"samples": null}'])
    def test_value_is_not_a_list(self, write, text):
        with pytest.raises(DataSourceError, match="samples"):
            _read_records(write(text), "samples")

    @pytest.mark.parametrize("text", [None, '{"samples": [', '{"other": []}', '{"samples": null}'])
    def test_message_hides_folder(self, write, tmp_path, text):
        path = tmp_path / "metrics.json" if text is None else write(text)
        with pytest.raises(DataSourceError) as error:
            _read_records(path, "samples")
        assert tmp_path.name not in str(error.value)


class TestSnapshotSource:
    def test_reads_case_files(self):
        source = SnapshotSource()
        assert len(source.metrics()) == 39
        assert len(source.snapshots()) == 32

    def test_record_shape(self):
        source = SnapshotSource()
        assert "timestamp" in source.metrics()[0]
        assert "collected_at" in source.snapshots()[0]

    def test_uses_given_paths(self, write):
        source = SnapshotSource(
            metrics_path=write('{"samples": [{"m": 1}]}'),
            inventory_path=write('{"snapshots": [{"s": 1}]}', name="inventory.json"),
        )
        assert source.metrics() == [{"m": 1}]
        assert source.snapshots() == [{"s": 1}]

    def test_error_reaches_caller(self, tmp_path):
        source = SnapshotSource(inventory_path=tmp_path / "inventory.json")
        with pytest.raises(DataSourceError, match="inventory.json"):
            source.snapshots()


STEAM = {"action": "disable_startup", "name": "Steam", "reason": "грають рідко"}
DOCKER = {"action": "disable_startup", "name": "Docker Desktop", "reason": "потрібен раз на тиждень"}


class TestActions:
    def test_no_file_means_no_actions(self, actions_file):
        assert SnapshotSource().actions() == []
        assert not actions_file.exists()

    def test_reads_file(self, actions_file):
        actions_file.write_text(json.dumps({"actions": [STEAM, DOCKER]}), encoding="utf-8")
        assert SnapshotSource().actions() == [STEAM, DOCKER]

    @pytest.mark.parametrize("text", ['{"actions": [', '{"other": []}', '{"actions": null}'])
    def test_broken_file_is_an_error(self, actions_file, text):
        actions_file.write_text(text, encoding="utf-8")
        with pytest.raises(DataSourceError, match="actions"):
            SnapshotSource().actions()

    @pytest.mark.parametrize("text", ['{"actions": [', '{"other": []}'])
    def test_message_hides_folder(self, actions_file, text):
        actions_file.write_text(text, encoding="utf-8")
        with pytest.raises(DataSourceError) as error:
            SnapshotSource().actions()
        assert actions_file.parent.name not in str(error.value)


class TestAddAction:
    def test_first_action_creates_file(self, actions_file):
        SnapshotSource().add_action(STEAM)
        assert json.loads(actions_file.read_text(encoding="utf-8")) == {"actions": [STEAM]}

    def test_next_action_is_added(self, actions_file):
        source = SnapshotSource()
        source.add_action(STEAM)
        source.add_action(DOCKER)
        assert source.actions() == [STEAM, DOCKER]

    def test_file_is_readable(self, actions_file):
        # файл відкриває й людина: кирилиця без кодів \uXXXX, кожне поле з нового рядка
        SnapshotSource().add_action(STEAM)
        text = actions_file.read_text(encoding="utf-8")
        assert "грають рідко" in text
        assert len(text.splitlines()) > 5

    def test_broken_file_is_not_overwritten(self, actions_file):
        actions_file.write_text('{"actions": [', encoding="utf-8")
        with pytest.raises(DataSourceError):
            SnapshotSource().add_action(STEAM)
        assert actions_file.read_text(encoding="utf-8") == '{"actions": ['

    def test_failed_write_keeps_old_actions(self, actions_file):
        source = SnapshotSource()
        source.add_action(STEAM)
        with pytest.raises(TypeError):
            source.add_action({"at": object()})  # такого JSON не вміє записати
        assert source.actions() == [STEAM]

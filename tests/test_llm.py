"""Специфікація створення моделі (крок 1.6б). Запитів до OpenAI немає: перевіряємо лише налаштування."""

import pytest

from laptop_support import config
from laptop_support.llm import ConfigError, make_llm


class TestMakeLlm:
    def write_env(self, text):
        """Записати .env тесту: справжній .env проєкту тести не читають (див. conftest.py)."""
        config.ENV_PATH.write_text(text, encoding="utf-8")

    def test_settings(self):
        self.write_env("OPENAI_API_KEY=test-key\n")
        llm = make_llm()
        assert llm.use_responses_api is True
        assert llm.reasoning_effort == config.LLM_REASONING_EFFORT == "low"
        assert llm.request_timeout == config.LLM_TIMEOUT_S
        assert llm.max_retries == config.LLM_MAX_RETRIES
        assert llm.temperature is None

    def test_key_from_env_file(self):
        self.write_env("OPENAI_API_KEY=test-key\n")
        assert make_llm().openai_api_key.get_secret_value() == "test-key"

    def test_model_from_env_file(self):
        self.write_env("OPENAI_API_KEY=test-key\nOPENAI_MODEL=gpt-5.4-mini\n")
        assert make_llm().model_name == "gpt-5.4-mini"

    @pytest.mark.parametrize("line", ["", "OPENAI_MODEL=\n"])
    def test_default_model(self, line):
        self.write_env("OPENAI_API_KEY=test-key\n" + line)
        assert make_llm().model_name == config.LLM_MODEL == "gpt-6-luna"

    def test_judge_has_its_own_model(self):
        # OPENAI_MODEL у .env — про агентів: суддю він не змінює
        self.write_env("OPENAI_API_KEY=test-key\nOPENAI_MODEL=gpt-5.4-mini\n")
        llm = make_llm("gpt-6-sol", "medium")
        assert (llm.model_name, llm.reasoning_effort) == ("gpt-6-sol", "medium")

    @pytest.mark.parametrize("text", ["", "OPENAI_API_KEY=\n"])
    def test_no_key(self, text):
        self.write_env(text)
        with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
            make_llm()

    def test_no_env_file(self):
        with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
            make_llm()

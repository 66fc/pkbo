"""Tests for configuration loading and validation."""

import os
from pathlib import Path

import pytest
import yaml

from pkbo.core.config import Settings


class TestSettingsValidation:
    def test_minimal_settings(self, temp_kb_path):
        data = {
            "kb_path": str(temp_kb_path),
            "anthropic_api_key": "test-key-123",
        }
        settings = Settings(**data)
        assert settings.kb_path == temp_kb_path.resolve()
        assert settings.anthropic_api_key == "test-key-123"

    def test_default_values(self, temp_kb_path):
        data = {
            "kb_path": str(temp_kb_path),
            "anthropic_api_key": "test-key",
        }
        settings = Settings(**data)
        assert settings.anthropic_model == "claude-sonnet-4-6"
        assert settings.pipeline.classify is True
        assert settings.pipeline.dedup_similarity_threshold == 0.92
        assert settings.embedding.backend == "local"

    def test_env_var_resolution(self, temp_kb_path, monkeypatch):
        monkeypatch.setenv("MY_TEST_KEY", "resolved-key-value")
        data = {
            "kb_path": str(temp_kb_path),
            "anthropic_api_key": "${MY_TEST_KEY}",
        }
        settings = Settings(**data)
        assert settings.anthropic_api_key == "resolved-key-value"

    def test_env_var_not_set_raises(self, temp_kb_path, monkeypatch):
        monkeypatch.delenv("NONEXISTENT_KEY", raising=False)
        data = {
            "kb_path": str(temp_kb_path),
            "anthropic_api_key": "${NONEXISTENT_KEY}",
        }
        with pytest.raises(ValueError):
            Settings(**data)

    def test_kb_path_expanded(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        data = {
            "kb_path": "~/my-knowledge-base",
            "anthropic_api_key": "test-key",
        }
        settings = Settings(**data)
        assert settings.kb_path == Path.home() / "my-knowledge-base"


class TestSettingsFromYaml:
    def test_from_yaml(self, temp_kb_path):
        config_path = temp_kb_path / "config.yaml"
        data = {
            "kb_path": str(temp_kb_path),
            "anthropic_api_key": "yaml-key",
            "pipeline": {"classify": False},
        }
        config_path.write_text(yaml.dump(data), encoding="utf-8")
        settings = Settings.from_yaml(config_path)
        assert settings.anthropic_api_key == "yaml-key"
        assert settings.pipeline.classify is False

    def test_from_nonexistent_yaml(self):
        with pytest.raises(FileNotFoundError):
            Settings.from_yaml(Path("/nonexistent/config.yaml"))

    def test_from_empty_yaml(self, temp_kb_path):
        config_path = temp_kb_path / "empty.yaml"
        config_path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            Settings.from_yaml(config_path)

    def test_load_with_explicit_path(self, temp_kb_path):
        config_path = temp_kb_path / "cfg.yaml"
        config_path.write_text(
            "kb_path: {}\nanthropic_api_key: explicit-key\n".format(temp_kb_path),
            encoding="utf-8",
        )
        settings = Settings.load(config_path=config_path)
        assert settings.anthropic_api_key == "explicit-key"

"""Configuration loader and validator using pydantic."""

import os
import re
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from pkbo.utils.constants import DEFAULT_CONFIG_DIR, DEFAULT_CONFIG_PATH


class EmbeddingConfig(BaseModel):
    backend: str = "local"
    model: str = "all-MiniLM-L6-v2"
    api_key: Optional[str] = None


class PipelineStages(BaseModel):
    incremental: bool = True
    classify: bool = True
    embed: bool = True
    summarize: bool = True
    link: bool = True
    dedup: bool = True
    dedup_similarity_threshold: float = 0.92
    summary_token_threshold: int = 500


class ScheduleEntry(BaseModel):
    cron: str
    job: str


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_file: Optional[str] = None


class Settings(BaseModel):
    kb_path: Path
    anthropic_api_key: str
    anthropic_model: str = "claude-sonnet-4-6"
    embedding: EmbeddingConfig = EmbeddingConfig()
    pipeline: PipelineStages = PipelineStages()
    schedule: list[ScheduleEntry] = []
    merge_report_path: Path = Path("merge_report.json")
    logging: LoggingConfig = LoggingConfig()

    @field_validator("kb_path", mode="before")
    @classmethod
    def expand_kb_path(cls, v):
        return Path(os.path.expanduser(str(v))).resolve()

    @field_validator("anthropic_api_key", mode="before")
    @classmethod
    def resolve_env_var(cls, v):
        """Resolve ${ENV_VAR} references in config values."""
        if isinstance(v, str):
            match = re.match(r"^\$\{(\w+)\}$", v)
            if match:
                env_val = os.environ.get(match.group(1), "")
                if not env_val:
                    raise ValueError(
                        f"Environment variable '{match.group(1)}' is not set"
                    )
                return env_val
        return v

    @classmethod
    def from_yaml(cls, path: Path) -> "Settings":
        """Load settings from a YAML config file."""
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Empty config file: {path}")

        return cls(**data)

    @classmethod
    def create_default_config_dir(cls) -> Path:
        """Ensure the default config directory exists."""
        DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        return DEFAULT_CONFIG_DIR

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Settings":
        """Load settings, trying multiple locations in order of precedence:
        1. Explicit --config path
        2. PKBO_CONFIG env var
        3. ~/.pkbo/config.yaml
        """
        if config_path:
            return cls.from_yaml(config_path.expanduser().resolve())

        env_config = os.environ.get("PKBO_CONFIG")
        if env_config:
            return cls.from_yaml(Path(env_config).expanduser().resolve())

        if DEFAULT_CONFIG_PATH.exists():
            return cls.from_yaml(DEFAULT_CONFIG_PATH)

        raise FileNotFoundError(
            "No config file found. Run 'pkbo init' or create ~/.pkbo/config.yaml"
        )

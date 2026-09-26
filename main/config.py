"""Central, typed configuration.

Every tunable (models, backends, cache mode, timezone, hospital facts) is read here once.
Values in ``.env`` take precedence over process environment variables (``override=True``)
so a checked-out project behaves the same regardless of what the shell exports.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upwards until the project root (the folder holding ``pyproject.toml`` and ``main/``)."""
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "main").is_dir():
            return candidate
    return Path.cwd()


REPO_ROOT = find_repo_root()


class HospitalInfo(BaseModel):
    """Static hospital facts used when live web search is unavailable."""

    name: str
    website: str
    search_domain: str
    closed_days: list[str] = Field(default_factory=list)
    hours: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    emergency_number: str = "119"
    crisis_number: str = "109"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False, env_file=None)

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    timezone: str = "Asia/Seoul"

    # --- LLM -------------------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    chat_model: str = "gpt-4.1-mini"
    router_model: str = "gpt-4.1-mini"
    embed_model: str = "text-embedding-3-small"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # off: no cache | rw: read-through cache | replay: cache only, a miss is an error (offline eval/tests)
    llm_cache_mode: Literal["off", "rw", "replay"] = "rw"
    cache_dir: Path = REPO_ROOT / ".cache"

    # --- Data --------------------------------------------------------------------------
    # auto: Supabase when credentials exist, otherwise the in-memory sample hospital
    data_backend: Literal["auto", "memory", "supabase"] = "auto"
    supabase_url: str | None = None
    supabase_anon_key: SecretStr | None = None
    supabase_service_role_key: SecretStr | None = None
    sample_data_dir: Path = REPO_ROOT / "data" / "sample"
    hospital_config: Path = REPO_ROOT / "config" / "hospital.yaml"
    slot_horizon_days: int = 14

    # --- Search ------------------------------------------------------------------------
    tavily_api_key: SecretStr | None = None

    # --- RAG ---------------------------------------------------------------------------
    rag_data_dir: Path | None = None
    top_k: int = 5

    # --- Graph runtime -----------------------------------------------------------------
    # "memory" or "sqlite:<path>"
    checkpointer: str = "memory"

    # --- Server ------------------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_reload: bool = False
    admin_token: SecretStr | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"])
    max_message_chars: int = 2000

    # ------------------------------------------------------------------------------------
    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    @property
    def search_enabled(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key.get_secret_value().strip())

    @property
    def resolved_data_backend(self) -> Literal["memory", "supabase"]:
        if self.data_backend != "auto":
            return self.data_backend
        has_key = self.supabase_service_role_key or self.supabase_anon_key
        return "supabase" if (self.supabase_url and has_key) else "memory"

    def hospital(self) -> HospitalInfo:
        return load_hospital_info(self.hospital_config)


@lru_cache(maxsize=8)
def load_hospital_info(path: Path) -> HospitalInfo:
    with open(path, encoding="utf-8") as f:
        return HospitalInfo.model_validate(yaml.safe_load(f))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. ``.env`` at the repo root wins over the shell environment."""
    load_dotenv(REPO_ROOT / ".env", override=True)
    return Settings()

"""Shared fixtures. Every test runs offline: sockets are blocked unless marked ``live``."""

from __future__ import annotations

import socket

import pytest

from main.clock import FrozenClock
from main.config import Settings, get_settings
from tests.fakes import ScriptedStructuredLLM

# Tuesday 2025-09-30 10:00 KST: the original repository's commit day.
FROZEN_NOW = "2025-09-30T10:00:00+09:00"


@pytest.fixture(autouse=True)
def _offline(request, monkeypatch):
    get_settings.cache_clear()
    if request.node.get_closest_marker("live"):
        yield
        return

    def _blocked(*_args, **_kwargs):
        raise RuntimeError("network access is blocked in offline tests (mark the test with @pytest.mark.live)")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    yield
    get_settings.cache_clear()


@pytest.fixture
def clock() -> FrozenClock:
    return FrozenClock(FROZEN_NOW)


@pytest.fixture
def settings(tmp_path) -> Settings:
    # Explicit init kwargs beat the developer's real environment (e.g. an exported OPENAI_API_KEY).
    return Settings(
        app_env="test",
        openai_api_key=None,
        tavily_api_key=None,
        supabase_url=None,
        supabase_anon_key=None,
        supabase_service_role_key=None,
        data_backend="memory",
        llm_cache_mode="off",
        cache_dir=tmp_path / ".cache",
        checkpointer="memory",
        admin_token="test-admin-token",
    )


@pytest.fixture
def fake_llm() -> ScriptedStructuredLLM:
    return ScriptedStructuredLLM()

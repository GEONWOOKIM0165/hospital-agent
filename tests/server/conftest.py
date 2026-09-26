"""Server fixtures: the real graph behind the real FastAPI app, fully offline.

Memory repository (sample hospital), frozen clock, no LLM (degraded mode), in-memory
checkpointer. The app is built with a ``service_factory`` so the lifespan runs exactly as in
production but receives this test service.
"""

from __future__ import annotations

import re
import socket

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sse_starlette.sse import AppStatus

from main.deps import build_deps
from main.langgraph_workflow import build_graph
from main.repository.memory_repo import InMemoryRepository
from main.server.main import create_app
from main.services.conversation import ConversationService

ADMIN = {"X-Admin-Token": "test-admin-token"}  # matches tests/conftest.py::settings

_REAL_CONNECT = socket.socket.connect  # captured at import, before any fixture patches it
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _allow_loopback_only(monkeypatch):
    """Keep the root offline guard, but let loopback connects through.

    TestClient runs an asyncio loop; on Windows the loop's self-pipe is ``socket.socketpair()``,
    which is emulated with a TCP connect to 127.0.0.1. Any non-loopback address is still refused
    by the root conftest's blocker.
    """
    blocked = socket.socket.connect

    def connect(self, address):
        if isinstance(address, tuple) and address and address[0] in _LOOPBACK:
            return _REAL_CONNECT(self, address)
        return blocked(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture(autouse=True)
def _fresh_sse_state():
    # sse-starlette 2.x keeps one anyio.Event per process; each TestClient runs its own event loop.
    AppStatus.should_exit_event = None
    AppStatus.should_exit = False
    yield
    AppStatus.should_exit_event = None


@pytest.fixture
def repo(settings, clock) -> InMemoryRepository:
    return InMemoryRepository.from_sample(settings, clock)


@pytest.fixture
def make_service(settings, clock, repo):
    def _make(llm=None, app_settings=None) -> ConversationService:
        deps = build_deps(
            app_settings or settings, clock=clock, llm=llm, embedder=None, repository=repo, search=None
        )
        checkpointer = InMemorySaver()
        return ConversationService(
            build_graph(deps, checkpointer=checkpointer), deps, checkpointer=checkpointer
        )

    return _make


@pytest.fixture
def make_app(settings, make_service):
    def _make(app_settings=None, service=None):
        app_settings = app_settings or settings
        svc = service or make_service(app_settings=app_settings)
        return create_app(app_settings, service_factory=lambda _s: svc, configure_logging=False)

    return _make


@pytest.fixture
def client(make_app):
    with TestClient(make_app()) as test_client:
        yield test_client


def parse_sse(text: str) -> list[tuple[str, str]]:
    """``[(event, data), ...]`` from an SSE body (comments / pings skipped)."""
    events = []
    for block in re.split(r"\r?\n\r?\n", text):
        event, data = "message", []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].strip())
        if data:
            events.append((event, "\n".join(data)))
    return events

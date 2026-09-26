"""CLI fixtures: the real graph (degraded mode, memory repo, frozen clock) behind ``ChatCLI``."""

from __future__ import annotations

import io

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from main.deps import build_deps
from main.langgraph_workflow import build_graph
from main.repository.memory_repo import InMemoryRepository
from main.services.conversation import ConversationService


@pytest.fixture
def repo(settings, clock) -> InMemoryRepository:
    return InMemoryRepository.from_sample(settings, clock)


@pytest.fixture
def service(settings, clock, repo) -> ConversationService:
    deps = build_deps(settings, clock=clock, llm=None, embedder=None, repository=repo, search=None)
    checkpointer = InMemorySaver()
    return ConversationService(build_graph(deps, checkpointer=checkpointer), deps, checkpointer=checkpointer)


@pytest.fixture
def run_cli(service):
    """Run ``chat_interface.main`` with scripted stdin lines; returns ``(exit_code, stdout_text)``."""
    import chat_interface

    def _run(lines: list[str], argv: list[str] | None = None, svc: ConversationService | None = None):
        out = io.StringIO()
        stdin = io.StringIO("".join(f"{line}\n" for line in lines))
        code = chat_interface.main(argv or [], service=svc or service, stdin=stdin, stdout=out)
        return code, out.getvalue()

    return _run

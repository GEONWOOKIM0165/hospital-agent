from __future__ import annotations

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
def make_service(settings, clock, repo):
    """Compile the real graph with injected fakes: no network, frozen clock, in-memory hospital."""

    def _make(llm=None, repository=None) -> ConversationService:
        deps = build_deps(
            settings, clock=clock, llm=llm, embedder=None, repository=repository or repo, search=None
        )
        checkpointer = InMemorySaver()
        return ConversationService(
            build_graph(deps, checkpointer=checkpointer), deps, checkpointer=checkpointer
        )

    return _make


@pytest.fixture
def service(make_service) -> ConversationService:
    return make_service()

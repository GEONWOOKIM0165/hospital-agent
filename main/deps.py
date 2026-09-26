"""Dependency container: every external collaborator is built once and injected into the graph.

Nothing here touches the network at construction time, so ``graph.py`` can be imported by
LangGraph Studio (or tests) without API keys. With no ``OPENAI_API_KEY`` the assistant runs
in a fully rule-based *degraded mode* instead of crashing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from main.clock import Clock, SystemClock
from main.config import HospitalInfo, Settings, get_settings
from main.llm.port import Embedder, StructuredLLM
from main.repository.base import HospitalRepository
from main.services.hospital_info import HospitalInfoService
from main.services.recommender import DoctorRecommender

logger = logging.getLogger(__name__)

_UNSET = object()


@dataclass
class Deps:
    settings: Settings
    clock: Clock
    hospital: HospitalInfo
    llm: StructuredLLM | None
    embedder: Embedder | None
    repository: HospitalRepository
    recommender: DoctorRecommender
    hospital_info: HospitalInfoService

    @property
    def degraded(self) -> bool:
        return self.llm is None

    @property
    def demo(self) -> bool:
        """Running on the fictional sample hospital: user-facing texts say so."""
        return self.settings.resolved_data_backend == "memory"


def build_deps(
    settings: Settings | None = None,
    *,
    clock: Clock | None = None,
    llm: StructuredLLM | None | object = _UNSET,
    embedder: Embedder | None | object = _UNSET,
    repository: HospitalRepository | None = None,
    search: object = _UNSET,
) -> Deps:
    """Wire the production collaborators; any of them can be overridden (tests, eval)."""
    from main.infra.cache import CachedEmbedder, CachedStructuredLLM, SqliteCacheStore
    from main.llm.openai_llm import OpenAIEmbedder, OpenAIStructuredLLM
    from main.repository.factory import build_repository
    from main.services.hospital_info import TavilySearchClient

    settings = settings or get_settings()
    clock = clock or SystemClock(settings.timezone)
    hospital = settings.hospital()
    store = None
    if settings.llm_cache_mode != "off":
        store = SqliteCacheStore(settings.cache_dir / "api_cache.sqlite")

    if llm is _UNSET:
        llm = None
        if settings.llm_enabled:
            llm = OpenAIStructuredLLM(settings)
            if store is not None:
                llm = CachedStructuredLLM(llm, store, mode=settings.llm_cache_mode)
    if embedder is _UNSET:
        embedder = None
        if settings.llm_enabled:
            embedder = OpenAIEmbedder(settings)
            if store is not None:
                embedder = CachedEmbedder(embedder, store, mode=settings.llm_cache_mode)
    if search is _UNSET:
        search = None
        if settings.search_enabled:
            assert settings.tavily_api_key is not None
            search = TavilySearchClient(
                settings.tavily_api_key.get_secret_value(),
                store=store,
                mode=settings.llm_cache_mode,
            )

    repository = repository or build_repository(settings, clock)
    recommender = DoctorRecommender(
        repository,
        llm=llm,  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        top_k=3,
        corpus_dir=settings.rag_data_dir,  # optional external doctor profiles (RAG_DATA_DIR)
    )
    hospital_info = HospitalInfoService(hospital, llm=llm, search=search, clock=clock)  # type: ignore[arg-type]
    if llm is None:
        logger.warning("OPENAI_API_KEY not set: running in rule-based degraded mode")
    return Deps(
        settings=settings,
        clock=clock,
        hospital=hospital,
        llm=llm,  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        repository=repository,
        recommender=recommender,
        hospital_info=hospital_info,
    )

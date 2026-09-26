"""Evaluation context: hermetic settings, frozen clock, memory repository and the LLM backends per mode.

Modes
- ``rules``: no LLM and no embedder anywhere (the application's degraded mode); fully offline.
- ``live``: real OpenAI through ``CachedStructuredLLM`` / ``CachedEmbedder`` in ``rw`` mode, recording
  into the committed JSONL cache (``dev/eval/cache``).
- ``replay``: the same cache in ``replay`` mode. The inner clients refuse to run, so a miss can never
  reach the network; misses are counted and reported as errors by the runner.

Models and every setting that can change an answer are pinned here (not read from the developer's
environment), so a replay on another machine computes the same cache keys as the recording run.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource
from pydantic_settings.exceptions import SettingsError

from dev.eval.datasets import REFERENCE_NOW
from dev.eval.splits import split_dir
from main.clock import FrozenClock
from main.config import REPO_ROOT, Settings, get_settings
from main.infra.cache import CachedEmbedder, CachedStructuredLLM, CacheStore
from main.llm.port import Embedder, LLMUnavailable, Role, StructuredLLM
from main.llm.port import T as SchemaT

logger = logging.getLogger(__name__)

Mode = Literal["rules", "live", "replay"]
Variant = Literal["rules", "llm"]
MODES: tuple[Mode, ...] = ("rules", "live", "replay")

EVAL_DIR = Path(__file__).resolve().parent
CACHE_DIR = EVAL_DIR / "cache"


def cache_dir_for(split: str) -> Path:
    """``cache/`` for the main split, ``cache/<split>/`` otherwise. The store only reads the
    ``*.jsonl`` files directly inside its directory, so a split's entries never mix with (or get
    pruned by) another split's run."""
    split_dir(split)  # validates the name
    return CACHE_DIR if split == "main" else CACHE_DIR / split


# Pinned so cache keys never depend on the machine (see module docstring).
PINNED_SETTINGS: dict[str, Any] = {
    "app_env": "test",
    "timezone": "Asia/Seoul",
    "openai_base_url": None,
    "chat_model": "gpt-4.1-mini",
    "router_model": "gpt-4.1-mini",
    "embed_model": "text-embedding-3-small",
    "llm_temperature": 0.0,
    "llm_cache_mode": "off",  # the harness wraps the clients itself (JSONL store, per-stage stats)
    "data_backend": "memory",
    "supabase_url": None,
    "supabase_anon_key": None,
    "supabase_service_role_key": None,
    "tavily_api_key": None,  # hospital facts come from config/hospital.yaml only (no live web search)
    "rag_data_dir": None,
    "sample_data_dir": REPO_ROOT / "data" / "sample",
    "hospital_config": REPO_ROOT / "config" / "hospital.yaml",
    "slot_horizon_days": 14,
    "top_k": 5,
    "checkpointer": "memory",
    "max_message_chars": 2000,
}

# Embedding vectors are rounded before they are cached *and* before they are used, so the live run
# and every replay compute with the identical numbers (and the committed cache stays compact).
EMBED_DECIMALS = 6

T = TypeVar("T")
R = TypeVar("R")


class HermeticSettings(Settings):
    """``Settings`` built from constructor values only: no environment variables, no ``.env``.

    Pinning the answer-changing fields is not enough on its own: pydantic-settings still parses
    every other variable, so an unrelated malformed one (``CORS_ORIGINS=http://x``) crashed every
    mode with exit code 1 — which ``--check`` reads as a regression."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


def _live_api_key() -> SecretStr:
    """``OPENAI_API_KEY`` exactly as the application reads it (``.env`` wins over the environment)."""
    try:
        key = get_settings().openai_api_key
    except ValidationError as exc:  # a malformed variable in .env / the environment
        # field names only: pydantic's message would echo the offending *values*
        fields = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
        raise LLMUnavailable(f"--mode live cannot read the settings: invalid {fields}") from None
    except SettingsError as exc:  # names the field and the source, never the value
        raise LLMUnavailable(f"--mode live cannot read the settings: {exc}") from None
    if key is None or not key.get_secret_value().strip():
        raise LLMUnavailable("--mode live needs OPENAI_API_KEY (environment or .env)")
    return key


def eval_settings(mode: Mode) -> Settings:
    """Hermetic settings (see ``HermeticSettings``). Only ``live`` reads the API key."""
    key = _live_api_key() if mode == "live" else None
    return HermeticSettings(**PINNED_SETTINGS, openai_api_key=key)


def reference_clock() -> FrozenClock:
    return FrozenClock(REFERENCE_NOW)


# --------------------------------------------------------------------------------------------------
# client wrappers
# --------------------------------------------------------------------------------------------------
class OfflineLLM:
    """Replay-mode inner client: the live client's ``describe()`` (same cache keys), no ``invoke``."""

    def __init__(self, describe_source: StructuredLLM) -> None:
        self._describe = {role: describe_source.describe(role) for role in ("chat", "router")}

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return dict(self._describe[role])

    def invoke(
        self, schema: type[SchemaT], messages: Sequence[BaseMessage], *, role: Role = "chat"
    ) -> SchemaT:
        raise LLMUnavailable("replay mode never calls the API")


class OfflineEmbedder:
    def __init__(self, model: str) -> None:
        self.model = model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise LLMUnavailable("replay mode never calls the API")


@dataclass
class ErrorCounter:
    count: int = 0
    kinds: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, exc: BaseException) -> None:
        with self._lock:
            self.count += 1
            name = type(exc).__name__
            self.kinds[name] = self.kinds.get(name, 0) + 1


class ErrorCountingLLM:
    """Counts failures of the real client. They are never cached, so a replay will miss them."""

    def __init__(self, inner: StructuredLLM, errors: ErrorCounter) -> None:
        self.inner = inner
        self.errors = errors

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return self.inner.describe(role)

    def invoke(
        self, schema: type[SchemaT], messages: Sequence[BaseMessage], *, role: Role = "chat"
    ) -> SchemaT:
        try:
            return self.inner.invoke(schema, messages, role=role)
        except Exception as exc:
            self.errors.add(exc)
            raise


class QuantizingEmbedder:
    """Rounds vectors to ``EMBED_DECIMALS`` (see the constant) and counts failures."""

    def __init__(self, inner: Embedder, errors: ErrorCounter, decimals: int = EMBED_DECIMALS) -> None:
        self.inner = inner
        self.model = inner.model
        self.errors = errors
        self.decimals = decimals

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            vectors = self.inner.embed(texts)
        except Exception as exc:
            self.errors.add(exc)
            raise
        return [[round(float(x), self.decimals) for x in v] for v in vectors]


class _KeyedLocks:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def get(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())


@dataclass
class FlightLocks:
    """Locks shared by *every* backend of one run. The dialogs stage builds one backend per dialog
    and runs dialogs in parallel; seven of them open with the same message, so per-backend locks
    would let concurrent dialogs each record a different answer for one key (last write wins, and
    the replay then differs from the live run)."""

    llm: _KeyedLocks = field(default_factory=_KeyedLocks)
    embed: threading.Lock = field(default_factory=threading.Lock)


class SingleFlightLLM:
    """Serialises concurrent calls with the same cache key, so parallel workers pay for (and record)
    each distinct request once and all of them use the one recorded answer — exactly what a replay
    will return. Without this, two threads could record two different answers for one key."""

    def __init__(self, cached: CachedStructuredLLM, locks: _KeyedLocks | None = None) -> None:
        self.cached = cached
        self._locks = locks if locks is not None else _KeyedLocks()

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return self.cached.describe(role)

    def invoke(
        self, schema: type[SchemaT], messages: Sequence[BaseMessage], *, role: Role = "chat"
    ) -> SchemaT:
        key = self.cached.key_for(schema, messages, role=role)
        with self._locks.get(key):
            return self.cached.invoke(schema, messages, role=role)


class SingleFlightEmbedder:
    """One embedding request at a time (they are few and fast); same reasoning as ``SingleFlightLLM``."""

    def __init__(self, cached: CachedEmbedder, lock: threading.Lock | None = None) -> None:
        self.cached = cached
        self.model = cached.model
        self._lock = lock if lock is not None else threading.Lock()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            return self.cached.embed(texts)


# --------------------------------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------------------------------
@dataclass
class Backends:
    """The LLM/embedder handed to the application for one stage variant, plus their counters."""

    llm: StructuredLLM | None = None
    embedder: Embedder | None = None
    cached_llm: CachedStructuredLLM | None = None
    cached_embedder: CachedEmbedder | None = None
    errors: ErrorCounter = field(default_factory=ErrorCounter)

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.cached_llm is not None:
            s = self.cached_llm.stats()
            out["llm"] = {"hits": s["hits"], "misses": s["misses"]}
        if self.cached_embedder is not None:
            s = self.cached_embedder.stats()
            out["embed"] = {"hits": s["hits"], "misses": s["misses"]}
        if self.cached_llm is not None or self.cached_embedder is not None:
            out["api_errors"] = self.errors.count
            if self.errors.kinds:
                out["api_error_kinds"] = dict(sorted(self.errors.kinds.items()))
        return out

    @property
    def misses(self) -> int:
        stats = self.stats()
        return sum(stats.get(k, {}).get("misses", 0) for k in ("llm", "embed"))


def make_backends(
    mode: Mode,
    variant: Variant,
    *,
    settings: Settings,
    store: CacheStore | None,
    inner_llm: StructuredLLM | None = None,
    inner_embedder: Embedder | None = None,
    flight: FlightLocks | None = None,
) -> Backends:
    """``inner_*`` replace the OpenAI clients (tests record with deterministic fakes; in replay they
    only provide ``describe()``/``model`` so the keys match the recording run). ``flight``: the run's
    shared single-flight locks (``EvalContext`` passes its own; a fresh set otherwise)."""
    if variant == "rules" or mode == "rules":
        return Backends()
    flight = flight if flight is not None else FlightLocks()
    if store is None:
        raise ValueError(f"mode {mode!r} needs a cache store")
    from main.llm.openai_llm import OpenAIEmbedder, OpenAIStructuredLLM

    errors = ErrorCounter()
    if mode == "live":
        llm_inner: StructuredLLM = inner_llm or OpenAIStructuredLLM(settings)
        emb_inner: Embedder = inner_embedder or OpenAIEmbedder(settings)
        cached_llm = CachedStructuredLLM(ErrorCountingLLM(llm_inner, errors), store, mode="rw")
        cached_emb = CachedEmbedder(QuantizingEmbedder(emb_inner, errors), store, mode="rw")
    elif mode == "replay":
        describe_source = inner_llm or OpenAIStructuredLLM(
            settings.model_copy(update={"openai_api_key": SecretStr("offline-replay")})
        )
        model = inner_embedder.model if inner_embedder is not None else settings.embed_model
        cached_llm = CachedStructuredLLM(OfflineLLM(describe_source), store, mode="replay")
        cached_emb = CachedEmbedder(OfflineEmbedder(model), store, mode="replay")
    else:  # pragma: no cover - guarded by argparse
        raise ValueError(f"unknown mode {mode!r}")
    return Backends(
        llm=SingleFlightLLM(cached_llm, flight.llm),
        embedder=SingleFlightEmbedder(cached_emb, flight.embed),
        cached_llm=cached_llm,
        cached_embedder=cached_emb,
        errors=errors,
    )


@dataclass
class EvalContext:
    """Everything a stage needs. Build one per run; stages ask it for per-variant backends."""

    mode: Mode
    settings: Settings
    clock: FrozenClock
    store: CacheStore | None = None
    split: str = "main"
    workers: int = 1
    limit: int | None = None
    inner_llm: StructuredLLM | None = None
    inner_embedder: Embedder | None = None
    flight: FlightLocks = field(default_factory=FlightLocks, repr=False)

    @property
    def variants(self) -> tuple[Variant, ...]:
        return ("rules",) if self.mode == "rules" else ("rules", "llm")

    def backends(self, variant: Variant) -> Backends:
        return make_backends(
            self.mode,
            variant,
            settings=self.settings,
            store=self.store,
            inner_llm=self.inner_llm,
            inner_embedder=self.inner_embedder,
            flight=self.flight,
        )

    def repository(self):
        from main.repository.memory_repo import InMemoryRepository

        return InMemoryRepository.from_sample(self.settings, self.clock)

    def deps(self, backends: Backends, repository=None):
        from main.deps import build_deps

        return build_deps(
            self.settings,
            clock=self.clock,
            llm=backends.llm,
            embedder=backends.embedder,
            repository=repository if repository is not None else self.repository(),
            search=None,
        )

    def rows(self, rows: Sequence[T]) -> list[T]:
        return list(rows[: self.limit] if self.limit else rows)

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        """Ordered map; parallel when ``workers > 1`` (results keep input order)."""
        items = list(items)
        if self.workers <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))


def build_context(
    mode: Mode,
    *,
    cache_dir: Path | None = None,
    store: CacheStore | None = None,
    workers: int | None = None,
    limit: int | None = None,
    inner_llm: StructuredLLM | None = None,
    inner_embedder: Embedder | None = None,
    settings: Settings | None = None,
    split: str = "main",
) -> EvalContext:
    from dev.eval.store import JsonlCacheStore

    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if mode != "rules" and store is None:
        store = JsonlCacheStore(cache_dir or cache_dir_for(split))
    if settings is None:
        # A fake inner client (tests) needs no key even in "live" (record) mode.
        settings = eval_settings("replay" if (mode == "live" and inner_llm is not None) else mode)
    return EvalContext(
        mode=mode,
        settings=settings,
        clock=reference_clock(),
        store=store,
        split=split,
        workers=workers if workers is not None else (8 if mode == "live" else 1),
        limit=limit,
        inner_llm=inner_llm,
        inner_embedder=inner_embedder,
    )


__all__ = [
    "CACHE_DIR",
    "EMBED_DECIMALS",
    "EVAL_DIR",
    "MODES",
    "PINNED_SETTINGS",
    "Backends",
    "EvalContext",
    "FlightLocks",
    "Mode",
    "OfflineEmbedder",
    "OfflineLLM",
    "QuantizingEmbedder",
    "SingleFlightLLM",
    "Variant",
    "build_context",
    "cache_dir_for",
    "eval_settings",
    "make_backends",
    "reference_clock",
]

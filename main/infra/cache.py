"""Idempotent cache for external API calls (LLM, embeddings, web search).

The key of every entry is the SHA-256 of *everything that can change the answer*: provider,
endpoint, model, sampling params, the exact messages, the output schema and a manual
``cache_version``. Editing a prompt or a schema therefore produces a new key automatically;
nothing is ever invalidated or deleted by code.

Modes
- ``off``: no reads, no writes (the wrapped call always runs).
- ``rw``: read-through; a miss calls the API and stores the answer.
- ``replay``: cache only; a miss raises :class:`CacheMiss` so offline runs stay honest.

The cache exists to avoid paying twice for the same call, not to freeze results: re-run
experiments after changing code, and check the miss counter before attributing a result
change to a code change. For the same reason a broken store (locked or full disk) never fails
the request: a read error counts as a miss, a write error is logged and the answer is returned.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from main.llm.port import Embedder, LLMResponseError, LLMUnavailable, Role, StructuredLLM, T

if TYPE_CHECKING:
    from main.config import Settings

logger = logging.getLogger(__name__)

CacheMode = Literal["off", "rw", "replay"]
_MODES: frozenset[str] = frozenset({"off", "rw", "replay"})
_MISSING: Any = object()

NS_LLM = "llm"
NS_EMBED = "embed"


def cache_key(payload: dict[str, Any]) -> str:
    """SHA-256 over a canonical JSON encoding (key order and whitespace never matter)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CacheMiss(LLMUnavailable):
    """Replay mode found no stored answer. Subclass of ``LLMUnavailable`` so callers degrade the same way."""


def _check_mode(mode: str) -> CacheMode:
    if mode not in _MODES:
        raise ValueError(f"unknown cache mode {mode!r}; expected one of {sorted(_MODES)}")
    return mode  # type: ignore[return-value]


def _json_roundtrip(value: Any) -> Any:
    """What a later cache hit will return, so a miss and a hit give identical structures."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def _safe_get(store: CacheStore, namespace: str, key: str) -> Any:
    try:
        return store.get(namespace, key, _MISSING)
    except Exception as exc:
        logger.warning(
            "cache_read_failed namespace=%s key=%s error=%s", namespace, key[:12], type(exc).__name__
        )
        return _MISSING


def _safe_put(store: CacheStore, namespace: str, key: str, value: Any) -> None:
    try:
        store.put(namespace, key, value)
    except Exception as exc:
        logger.warning(
            "cache_write_failed namespace=%s key=%s error=%s", namespace, key[:12], type(exc).__name__
        )


# --------------------------------------------------------------------------------------
# Stores
# --------------------------------------------------------------------------------------
class CacheStore(Protocol):
    def get(self, namespace: str, key: str, default: Any = None) -> Any: ...

    def put(self, namespace: str, key: str, value: Any) -> None: ...


_WAL_ATTEMPTS = 60


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch to WAL, retrying briefly: the switch ignores the busy timeout and fails with
    "database is locked" when another process/connection is initialising the same new file."""
    for attempt in range(_WAL_ATTEMPTS):
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == _WAL_ATTEMPTS - 1:
                raise
            time.sleep(min(0.01 * (attempt + 1), 0.2))


class SqliteCacheStore:
    """JSON values in one SQLite file (WAL). Thread-safe; the file is created on first use.

    ``get`` takes a ``default`` so a stored ``None`` can be told apart from a miss.
    There is deliberately no delete/evict API: the cache only grows.
    """

    _DDL = (
        "CREATE TABLE IF NOT EXISTS cache_entries ("
        " namespace TEXT NOT NULL,"
        " key TEXT NOT NULL,"
        " value TEXT NOT NULL,"
        " created_at TEXT NOT NULL,"
        " PRIMARY KEY (namespace, key)"
        ") WITHOUT ROWID"
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> SqliteCacheStore:
        return cls(Path(settings.cache_dir) / "api_cache.sqlite3")

    def _connection(self) -> sqlite3.Connection:
        # Caller holds self._lock.
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30, isolation_level=None)
            try:
                _enable_wal(conn)
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(self._DDL)
            except BaseException:
                conn.close()
                raise
            self._conn = conn
        return self._conn

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._lock:
            row = (
                self._connection()
                .execute("SELECT value FROM cache_entries WHERE namespace = ? AND key = ?", (namespace, key))
                .fetchone()
            )
        return default if row is None else json.loads(row[0])

    def put(self, namespace: str, key: str, value: Any) -> None:
        blob = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        created = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            self._connection().execute(
                "INSERT INTO cache_entries(namespace, key, value, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET value = excluded.value, created_at = excluded.created_at",
                (namespace, key, blob, created),
            )

    def count(self, namespace: str | None = None) -> int:
        with self._lock:
            conn = self._connection()
            if namespace is None:
                row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM cache_entries WHERE namespace = ?", (namespace,)
                ).fetchone()
        return int(row[0])

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class MemoryCacheStore:
    """Process-local store with the same JSON round-trip semantics as the SQLite store (tests, notebooks)."""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._lock:
            blob = self._data.get((namespace, key))
        return default if blob is None else json.loads(blob)

    def put(self, namespace: str, key: str, value: Any) -> None:
        blob = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._data[(namespace, key)] = blob

    def count(self, namespace: str | None = None) -> int:
        with self._lock:
            return sum(1 for ns, _ in self._data if namespace is None or ns == namespace)


# --------------------------------------------------------------------------------------
# Counters
# --------------------------------------------------------------------------------------
@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def hit(self, n: int = 1) -> None:
        with self._lock:
            self.hits += n

    def miss(self, n: int = 1) -> None:
        with self._lock:
            self.misses += n

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else None,
            }


def cached_call(
    store: CacheStore | None,
    namespace: str,
    payload: dict[str, Any],
    fn: Callable[[], Any],
    *,
    mode: CacheMode,
    stats: CacheStats | None = None,
) -> Any:
    """Read-through cache for any JSON-returning call (e.g. Tavily). ``payload`` must hold every input."""
    mode = _check_mode(mode)
    if mode == "off":
        return fn()
    if store is None:
        raise ValueError(f"cache mode {mode!r} needs a store")
    key = cache_key(payload)
    value = _safe_get(store, namespace, key)
    if value is not _MISSING:
        if stats is not None:
            stats.hit()
        return value
    if stats is not None:
        stats.miss()
    if mode == "replay":
        raise CacheMiss(f"cache miss in replay mode (namespace={namespace}, key={key[:12]})")
    value = _json_roundtrip(fn())  # a non-JSON result is a programming error: raise, don't hide it
    _safe_put(store, namespace, key, value)
    return value


# --------------------------------------------------------------------------------------
# Port wrappers
# --------------------------------------------------------------------------------------
def _message_payload(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    return [{"type": m.type, "content": m.content} for m in messages]


class CachedStructuredLLM:
    """``StructuredLLM`` decorator. Only successful, schema-valid answers are stored; errors are never cached."""

    def __init__(
        self,
        inner: StructuredLLM,
        store: CacheStore | None,
        *,
        mode: CacheMode,
        cache_version: str = "v1",
    ) -> None:
        self.inner = inner
        self.mode = _check_mode(mode)
        if self.mode != "off" and store is None:
            raise ValueError(f"cache mode {mode!r} needs a store")
        self._store = store
        self.cache_version = cache_version
        self._stats = CacheStats()

    @property
    def hits(self) -> int:
        return self._stats.hits

    @property
    def misses(self) -> int:
        return self._stats.misses

    def stats(self) -> dict[str, Any]:
        return {"mode": self.mode, **self._stats.as_dict()}

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return self.inner.describe(role)

    def key_for(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> str:
        return cache_key(
            {
                "llm": self.inner.describe(role),
                "schema": schema.__name__,
                "json_schema": schema.model_json_schema(),
                "messages": _message_payload(messages),
                "cache_version": self.cache_version,
            }
        )

    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T:
        if self.mode == "off":
            return self.inner.invoke(schema, messages, role=role)
        assert self._store is not None
        key = self.key_for(schema, messages, role=role)
        cached = _safe_get(self._store, NS_LLM, key)
        if cached is not _MISSING:
            try:
                result = schema.model_validate(cached)
            except ValidationError:
                # Same JSON schema but stricter validators than when it was stored: treat as a miss.
                logger.warning(
                    "cache_entry_invalid namespace=%s schema=%s key=%s", NS_LLM, schema.__name__, key[:12]
                )
            else:
                self._stats.hit()
                return result
        self._stats.miss()
        if self.mode == "replay":
            raise CacheMiss(f"cache miss in replay mode (schema={schema.__name__}, key={key[:12]})")
        result = self.inner.invoke(schema, messages, role=role)
        _safe_put(self._store, NS_LLM, key, result.model_dump(mode="json"))
        return result


class CachedEmbedder:
    """``Embedder`` decorator with one entry per ``(model, text)``; only the missing texts are sent upstream."""

    def __init__(self, inner: Embedder, store: CacheStore | None, *, mode: CacheMode) -> None:
        self.inner = inner
        self.model = inner.model
        self.mode = _check_mode(mode)
        if self.mode != "off" and store is None:
            raise ValueError(f"cache mode {mode!r} needs a store")
        self._store = store
        self._stats = CacheStats()

    @property
    def hits(self) -> int:
        return self._stats.hits

    @property
    def misses(self) -> int:
        return self._stats.misses

    def stats(self) -> dict[str, Any]:
        return {"mode": self.mode, **self._stats.as_dict()}

    def _key(self, text: str) -> str:
        return cache_key({"model": self.model, "text": text})

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        if self.mode == "off":
            return self.inner.embed(batch)
        assert self._store is not None
        found: dict[str, list[float]] = {}
        missing: list[str] = []  # unique texts, first-seen order
        for text in dict.fromkeys(batch):
            vector = _safe_get(self._store, NS_EMBED, self._key(text))
            if vector is _MISSING:
                missing.append(text)
            else:
                found[text] = vector
        self._stats.hit(len(found))
        self._stats.miss(len(missing))
        if missing:
            if self.mode == "replay":
                raise CacheMiss(f"cache miss in replay mode (namespace={NS_EMBED}, texts={len(missing)})")
            vectors = self.inner.embed(missing)
            if len(vectors) != len(missing):
                raise LLMResponseError(f"embedder returned {len(vectors)} vectors for {len(missing)} texts")
            for text, vector in zip(missing, vectors, strict=True):
                vector = [float(x) for x in vector]
                _safe_put(self._store, NS_EMBED, self._key(text), vector)
                found[text] = vector
        return [found[text] for text in batch]

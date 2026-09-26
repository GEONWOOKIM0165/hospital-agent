"""Committed, diffable API cache for the evaluation harness.

Same ``get``/``put`` interface as ``main.infra.cache.SqliteCacheStore`` (so it plugs into
``CachedStructuredLLM`` / ``CachedEmbedder`` unchanged), but persisted as one JSONL file per
namespace (``llm.jsonl``, ``embed.jsonl``) that can live in git:

- one entry per line, ``{"key": ..., "value": ...}``, canonical JSON (sorted keys, no spaces);
- lines sorted by key and de-duplicated on ``flush()``, so re-running an evaluation that records
  nothing new leaves the files byte-identical (no diff churn);
- ``put`` appends to the file immediately (crash-safe journal: a live run that dies halfway keeps
  what it paid for); the sorted rewrite happens on ``flush()`` via an atomic replace;
- ``prune_unused()`` (explicit, opt-in) drops entries no call asked for during this process, so after
  a prompt change the committed cache keeps only what the current code needs (git keeps the history).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_NAMESPACE = re.compile(r"^[a-z0-9_]+$")


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class JsonlCacheStore:
    """Thread-safe JSON store backed by ``<directory>/<namespace>.jsonl`` files."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, str]] = {}  # namespace -> key -> canonical JSON value
        self._dirty: set[str] = set()
        self._used: set[tuple[str, str]] = set()
        self._loaded = False

    # --- loading -----------------------------------------------------------------------------
    def _path(self, namespace: str) -> Path:
        if not _NAMESPACE.match(namespace):
            raise ValueError(f"invalid cache namespace {namespace!r}")
        return self.directory / f"{namespace}.jsonl"

    def _load(self) -> None:
        # Caller holds self._lock.
        if self._loaded:
            return
        self._loaded = True
        if not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.jsonl")):
            namespace = path.stem
            if not _NAMESPACE.match(namespace):
                continue
            entries = self._data.setdefault(namespace, {})
            needs_rewrite = False
            previous = ""
            with path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        key, value = str(row["key"]), row["value"]
                    except (json.JSONDecodeError, KeyError, TypeError) as exc:
                        raise ValueError(f"{path.name}:{lineno}: malformed cache line ({exc})") from exc
                    # duplicates or out-of-order lines = an unflushed journal (a run that died before
                    # flush()): the next flush rewrites the file sorted, even if it records nothing new
                    needs_rewrite |= key in entries or key < previous
                    previous = key
                    entries[key] = _dumps(value)  # a later journal line wins
            if needs_rewrite:
                self._dirty.add(namespace)

    # --- CacheStore protocol -------------------------------------------------------------------
    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._lock:
            self._load()
            blob = self._data.get(namespace, {}).get(key)
            if blob is not None:
                self._used.add((namespace, key))
        return default if blob is None else json.loads(blob)

    def put(self, namespace: str, key: str, value: Any) -> None:
        blob = _dumps(value)
        path = self._path(namespace)
        with self._lock:
            self._load()
            self._used.add((namespace, key))
            entries = self._data.setdefault(namespace, {})
            if entries.get(key) == blob:
                return
            entries[key] = blob
            self._dirty.add(namespace)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(_dumps({"key": key, "value": json.loads(blob)}) + "\n")

    # --- maintenance ---------------------------------------------------------------------------
    def count(self, namespace: str | None = None) -> int:
        with self._lock:
            self._load()
            if namespace is None:
                return sum(len(v) for v in self._data.values())
            return len(self._data.get(namespace, {}))

    def namespaces(self) -> list[str]:
        with self._lock:
            self._load()
            return sorted(self._data)

    def unused(self) -> dict[str, int]:
        """Entries per namespace that nothing read or wrote during this process."""
        with self._lock:
            self._load()
            return {
                ns: n
                for ns, entries in sorted(self._data.items())
                if (n := sum((ns, k) not in self._used for k in entries))
            }

    def prune_unused(self) -> dict[str, int]:
        """Drop unused entries (in memory; ``flush()`` persists). Returns what was dropped per namespace."""
        dropped: dict[str, int] = {}
        with self._lock:
            self._load()
            for ns, entries in self._data.items():
                stale = [k for k in entries if (ns, k) not in self._used]
                for k in stale:
                    del entries[k]
                if stale:
                    dropped[ns] = len(stale)
                    self._dirty.add(ns)
        return dict(sorted(dropped.items()))

    def flush(self) -> list[Path]:
        """Rewrite changed namespaces sorted by key (atomic replace). Returns the rewritten files."""
        written: list[Path] = []
        with self._lock:
            self._load()
            for namespace in sorted(self._dirty):
                path = self._path(namespace)
                path.parent.mkdir(parents=True, exist_ok=True)
                entries = self._data.get(namespace, {})
                lines = [
                    '{"key":' + json.dumps(key) + ',"value":' + entries[key] + "}\n"
                    for key in sorted(entries)
                ]
                fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{namespace}.", suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                        fh.writelines(lines)
                    os.replace(tmp, path)
                except BaseException:
                    Path(tmp).unlink(missing_ok=True)
                    raise
                written.append(path)
            self._dirty.clear()
        if written:
            logger.info("eval_cache_flushed files=%s", ",".join(p.name for p in written))
        return written


__all__ = ["JsonlCacheStore"]

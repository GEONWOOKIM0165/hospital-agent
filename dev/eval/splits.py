"""Evaluation splits: where each one's datasets live, and how the harness treats it.

- ``main`` is the development set: its failures may be used to fix the system, and it alone records
  ``baseline.json``.
- Every other split is *blind* (written without looking at the system, never a tuning target): it reads
  ``datasets/<split>/``, records into ``cache/<split>/``, writes ``reports/<split>.md``, is checked against
  the gates only and never updates the baseline.

This is the harness's split registry. ``dev.eval.datasets`` (the dataset package, kept read-only here)
still names only the splits it was written with; the functions below resolve every split from its
``DATASET_DIR`` at call time (tests point it at a temporary folder) and parse the same JSONL format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dev.eval import datasets as _datasets

SPLITS: tuple[str, ...] = ("main", "holdout", "holdout2")
BLIND_SPLITS: tuple[str, ...] = tuple(s for s in SPLITS if s != "main")


def split_dir(split: str) -> Path:
    """``datasets/`` for ``main``, ``datasets/<split>/`` for a blind split."""
    if split == "main":
        return _datasets.DATASET_DIR
    if split in BLIND_SPLITS:
        return _datasets.DATASET_DIR / split
    raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")


def dataset_path(name: str, split: str = "main") -> Path:
    if name not in _datasets.DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {_datasets.DATASETS}")
    return split_dir(split) / f"{name}.jsonl"


def load(name: str, split: str = "main") -> list[dict[str, Any]]:
    """One JSONL dataset of ``split`` (UTF-8, one object per line, blank lines ignored) — the same
    format and errors as ``dev.eval.datasets.load``."""
    path = dataset_path(name, split)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{lineno}: expected a JSON object")
            rows.append(row)
    return rows


__all__ = ["BLIND_SPLITS", "SPLITS", "dataset_path", "load", "split_dir"]

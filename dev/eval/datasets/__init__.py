"""Versioned evaluation datasets with hand-written gold labels (see ``README.md`` for the labelling rules).

Labels were written blind from the task definition, never from system output, so they can serve as an
independent yardstick. This module only loads the files and names the shared vocabularies; metrics and the
runner live elsewhere in ``dev/eval``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parent
HOLDOUT_DIR = DATASET_DIR / "holdout"

# Evaluation splits: ``main`` is the development set (failures there may be used to fix the system);
# ``holdout`` was written blind and is never used for tuning (see ``holdout/README.md``).
SPLITS = ("main", "holdout")

# Every relative date in slots/dialogs was resolved against this instant (a Tuesday; weeks start on Monday).
REFERENCE_NOW = "2025-09-30T10:00:00+09:00"

DATASETS = ("routing", "slots", "recommendation", "safety", "dialogs")

# The six departments of the fictional sample hospital (data/sample/doctors.json).
DEPARTMENTS = ("정형외과", "신경외과", "신경과", "내과", "마취통증의학과", "재활의학과")

# Red-flag families used by safety.jsonl. ``fever`` (adult high fever) only ever appears with level=caution;
# ``self_harm`` is the only category for level=crisis. A runner maps the safety layer's own names onto these.
SAFETY_CATEGORIES = (
    "chest_pain",
    "stroke",
    "breathing",
    "consciousness",
    "bleeding_trauma",
    "anaphylaxis",
    "infant_fever",
    "poisoning",
    "headache",
    "self_harm",
    "fever",
)

# Step the assistant is waiting on in routing.jsonl continuation rows; the flow is named by ``active_action``.
ACTIVE_STEPS = (
    "collect_patient",
    "collect_symptoms",
    "choose_doctor",
    "choose_slot",
    "choose_reservation",
    "confirm",
)


def split_dir(split: str) -> Path:
    # module globals are read at call time (tests point DATASET_DIR at a temporary folder)
    if split == "main":
        return DATASET_DIR
    if split == "holdout":
        return HOLDOUT_DIR
    raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")


def dataset_path(name: str, split: str = "main") -> Path:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return split_dir(split) / f"{name}.jsonl"


def load(name: str, split: str = "main") -> list[dict[str, Any]]:
    """Read one JSONL dataset (UTF-8, one object per line; blank lines are ignored)."""
    rows: list[dict[str, Any]] = []
    path = dataset_path(name, split)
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


__all__ = [
    "ACTIVE_STEPS",
    "DATASETS",
    "DATASET_DIR",
    "DEPARTMENTS",
    "HOLDOUT_DIR",
    "REFERENCE_NOW",
    "SAFETY_CATEGORIES",
    "SPLITS",
    "dataset_path",
    "load",
    "split_dir",
]

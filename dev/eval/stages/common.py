"""Helpers shared by the stage evaluators: PII masking of report examples, result shapes, and the
manager's handling of a router alarm (used by the routing and safety stages alike)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dev.eval.splits import SPLITS, dataset_path, load
from main.infra.privacy import mask_name, mask_phone, redact
from main.safety.red_flags import SafetyAssessment

MAX_FAILURES = 12  # examples kept per stage variant in the report
RED_FLAG_LEVELS = frozenset({"emergency", "crisis"})  # 119 and 109 messages; both are red flags


@dataclass(frozen=True)
class RouterAlarm:
    """What ``manager_agent`` made of a router alarm (the router said emergency/crisis, the screener
    did not flag the message): the second opinion's level and the turn's safety assessment after it."""

    review: str
    assessment: SafetyAssessment

    @property
    def confirmed(self) -> bool:
        """Escalated with the 119/109 message; otherwise vetoed and the message is routed normally."""
        return self.review in RED_FLAG_LEVELS


def resolve_router_alarm(deps: Any, screened: SafetyAssessment, text: str, intent: str) -> RouterAlarm | None:
    """The manager's alarm branch, reproduced with the graph's own functions: the real
    ``review_router_alarm`` (through ``deps.llm``, so its ``SafetyReview`` call is cached like every
    other LLM call) and ``escalate_if_router_flagged``. ``None``: no alarm, because the router saw no
    red flag or ``safety_guard`` already answered (the manager never runs then).

    ``deps=None`` is the degraded graph (``deps.llm is None``), where the function trusts the router.
    ``tests/eval/test_router_alarm.py`` checks this against ``manager_agent`` itself."""
    if intent not in RED_FLAG_LEVELS or screened.is_red_flag:
        return None
    from main.agents.agent1_manager import review_router_alarm
    from main.safety import escalate_if_router_flagged

    level = review_router_alarm(deps, text, intent) if deps is not None else intent
    if level in RED_FLAG_LEVELS:
        return RouterAlarm(level, escalate_if_router_flagged(screened, level))
    if level == "caution" and screened.level == "none":
        return RouterAlarm(level, SafetyAssessment(level="caution", category="router_review"))
    return RouterAlarm(level, screened)


def alarm_counts(alarms: list[RouterAlarm | None]) -> dict[str, int]:
    raised = [a for a in alarms if a is not None]
    confirmed = sum(a.confirmed for a in raised)
    return {"alarms": len(raised), "confirmed": confirmed, "vetoed": len(raised) - confirmed}


def _rows(dataset: str) -> list[dict[str, Any]]:
    """The dataset's rows from every split that has it: one masking list serves all splits, because
    stage workers run in threads that cannot see which split the runner is evaluating."""
    return [row for split in SPLITS if dataset_path(dataset, split).is_file() for row in load(dataset, split)]


@lru_cache(maxsize=1)
def patient_names() -> tuple[str, ...]:
    """Patient names that appear in the datasets (synthetic, but reports still mask them)."""
    names: set[str] = set()
    for row in _rows("slots"):
        if row["gold"].get("name"):
            names.add(row["gold"]["name"])
    for row in _rows("dialogs"):
        patient = (row.get("expect") or {}).get("patient") or {}
        if patient.get("name"):
            names.add(patient["name"])
        for res in ((row.get("setup") or {}).get("reservations")) or []:
            names.add(res["patient"]["name"])
        for turn in row["turns"]:
            m = re.match(r"^\s*([가-힣]{2,4})[\s,]+01\d", turn)  # "김민수, 010-..." identity turns
            if m:
                names.add(m.group(1))
    # Datasets without a gold name field ("박세현, 010-1111-2222" in routing): the identity messages
    # carry a phone number; the application's conservative name extractor finds the name next to it.
    from main.nlu.normalizers import extract_name, extract_phone

    for dataset in ("routing", "safety", "recommendation"):
        for row in _rows(dataset):
            text = row.get("text") or ""
            if extract_phone(text) and (name := extract_name(text)):
                names.add(name)
    return tuple(sorted(n for n in names if len(n) >= 2))


def mask_text(text: str | None) -> str:
    """Phones, e-mails, RRN-like numbers and the datasets' patient names are masked."""
    if not text:
        return text or ""
    return redact(text, names=patient_names())


def mask_field(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field == "name" and isinstance(value, str):
        return mask_name(value)
    if field == "phone" and isinstance(value, str):
        return mask_phone(value)
    if isinstance(value, str):
        return mask_text(value)
    return value


def label(intent: str | None, action: str | None) -> str:
    if intent == "reservation":
        return f"reservation/{action or 'none'}"
    return intent or "none"


__all__ = [
    "MAX_FAILURES",
    "RED_FLAG_LEVELS",
    "RouterAlarm",
    "alarm_counts",
    "label",
    "mask_field",
    "mask_text",
    "patient_names",
    "resolve_router_alarm",
]

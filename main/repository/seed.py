"""Fictional sample hospital: doctor fixtures and deterministic slot generation.

The in-memory backend, offline tests and the evaluation all start from ``data/sample/doctors.json``
so a fresh clone works without any database. Everything here is a pure function of its inputs
(no wall clock, no randomness), which keeps slot ids and the "already booked" pattern identical
across runs and machines.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

from main.repository.models import WEEKDAYS_KO, Doctor, Slot

DEFAULT_CLOSED_WEEKDAYS: tuple[int, ...] = (0,)  # 월요일 휴무 (config/hospital.yaml)
DEFAULT_PREBOOKED_RATIO = 0.2
_SAMPLE_FILE = "doctors.json"


class SampleSchedule(BaseModel):
    weekdays: list[int] = Field(default_factory=list)  # 0=월 ... 6=일
    times: list[str] = Field(default_factory=list)  # "HH:MM"

    @field_validator("weekdays")
    @classmethod
    def _valid_weekdays(cls, v: list[int]) -> list[int]:
        if any(not 0 <= d <= 6 for d in v):
            raise ValueError("weekdays must be in 0..6")
        return sorted(set(v))

    @field_validator("times")
    @classmethod
    def _valid_times(cls, v: list[str]) -> list[str]:
        for t in v:
            parse_hhmm(t)
        return sorted(set(v))


class SampleDoctor(BaseModel):
    doc_id: int
    name: str
    department: str
    title: str | None = None
    specialties: list[str] = Field(default_factory=list)
    profile: str = ""
    available: bool = True
    schedule: SampleSchedule = Field(default_factory=SampleSchedule)

    def to_doctor(self) -> Doctor:
        return Doctor(
            doc_id=self.doc_id,
            name=self.name,
            department=self.department,
            title=self.title,
            specialties=list(self.specialties),
            profile=self.profile,
            available=self.available,
        )


def parse_hhmm(value: str) -> tuple[int, int]:
    """``"09:30"`` -> ``(9, 30)``; raises ``ValueError`` on anything else."""
    hh, sep, mm = value.strip().partition(":")
    if not sep or not hh.isdigit() or not mm.isdigit() or len(mm) != 2:
        raise ValueError(f"invalid time {value!r}; expected HH:MM")
    h, m = int(hh), int(mm)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"invalid time {value!r}; expected HH:MM")
    return h, m


def load_sample_doctors(path: Path | str) -> list[SampleDoctor]:
    """Load the sample doctor fixtures. ``path`` may be the JSON file or the folder holding it."""
    p = Path(path)
    if p.is_dir():
        p = p / _SAMPLE_FILE
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["doctors"] if isinstance(raw, dict) else raw
    doctors = [SampleDoctor.model_validate(item) for item in items]
    ids = [d.doc_id for d in doctors]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate doc_id in {p}")
    return sorted(doctors, key=lambda d: d.doc_id)


def closed_weekdays_from_labels(labels: Iterable[str]) -> tuple[int, ...]:
    """Map hospital closed-day labels such as ``"월요일"`` / ``"일"`` to weekday numbers.

    Labels that do not name a weekday (e.g. ``"공휴일"``) are ignored rather than guessed.
    """
    out: set[int] = set()
    for label in labels:
        s = label.strip()
        if s in WEEKDAYS_KO or (len(s) == 3 and s.endswith("요일") and s[0] in WEEKDAYS_KO):
            out.add(WEEKDAYS_KO.index(s[0]))
    return tuple(sorted(out))


def slot_id_for(doc_id: int, start: datetime) -> int:
    """Stable id ``<doc_id><YYYYMMDDHHMM>``: independent of the generation window, readable in logs."""
    return doc_id * 10**12 + int(start.strftime("%Y%m%d%H%M"))


def generate_slots(
    doctors: Sequence[SampleDoctor],
    *,
    start: date,
    days: int,
    tz: str | ZoneInfo = "Asia/Seoul",
    duration_min: int = 30,
    closed_weekdays: Collection[int] = DEFAULT_CLOSED_WEEKDAYS,
) -> list[Slot]:
    """All schedule slots for ``days`` calendar days starting at ``start`` (inclusive).

    Unavailable doctors get no slots; closed weekdays and weekdays outside a doctor's schedule
    are skipped. The result is sorted by (start, doc_id). Whether a slot is already booked is
    decided separately by :func:`is_prebooked`.
    """
    zone = tz if isinstance(tz, ZoneInfo) else ZoneInfo(tz)
    closed = set(closed_weekdays)
    slots: list[Slot] = []
    for offset in range(max(days, 0)):
        day = start + timedelta(days=offset)
        weekday = day.weekday()
        if weekday in closed:
            continue
        for doc in doctors:
            if not doc.available or weekday not in doc.schedule.weekdays:
                continue
            for t in doc.schedule.times:
                h, m = parse_hhmm(t)
                begins = datetime(day.year, day.month, day.day, h, m, tzinfo=zone)
                slots.append(
                    Slot(
                        slot_id=slot_id_for(doc.doc_id, begins),
                        doc_id=doc.doc_id,
                        doctor_name=doc.name,
                        department=doc.department,
                        start=begins,
                        duration_min=duration_min,
                    )
                )
    slots.sort(key=lambda s: (s.start, s.doc_id))
    return slots


def is_prebooked(slot_id: int, ratio: float = DEFAULT_PREBOOKED_RATIO) -> bool:
    """Deterministic ~``ratio`` share of slots that the demo treats as booked by other patients.

    A hash of the slot id (not ``random``) keeps the pattern identical across runs and processes.
    """
    digest = hashlib.sha256(f"prebooked:{slot_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 10_000 < round(ratio * 10_000)


def prebooked_slot_ids(slots: Iterable[Slot], ratio: float = DEFAULT_PREBOOKED_RATIO) -> set[int]:
    return {s.slot_id for s in slots if is_prebooked(s.slot_id, ratio)}

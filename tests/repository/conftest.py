"""Fixtures for the repository contract suite (same tests for every backend)."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from main.repository.memory_repo import InMemoryRepository
from main.repository.models import Doctor, Patient, Slot
from main.repository.seed import slot_id_for
from main.repository.supabase_repo import SupabaseRepository
from tests.conftest import FROZEN_NOW
from tests.repository.fake_supabase import FakeSupabaseClient, client_from_models

KST = ZoneInfo("Asia/Seoul")


class MutableClock:
    """FrozenClock whose instant tests can move forward."""

    def __init__(self, at: str) -> None:
        self.tz = KST
        self._now = datetime.fromisoformat(at).astimezone(KST)

    def now(self) -> datetime:
        return self._now

    def today(self):
        return self._now.date()

    def advance(self, **delta: float) -> None:
        self._now = self._now + timedelta(**delta)


def at(text: str) -> datetime:
    """``"2025-10-01 09:00"`` -> aware KST datetime."""
    return datetime.fromisoformat(text).replace(tzinfo=KST)


DOCTORS = [
    Doctor(doc_id=11, name="김하늘", department="정형외과", title="교수", specialties=["무릎 관절"]),
    Doctor(doc_id=12, name="이바다", department="정형외과", title="전문의", specialties=["어깨 관절"]),
    Doctor(doc_id=21, name="박산들", department="신경외과", title="전문의", specialties=["척추"]),
    Doctor(doc_id=31, name="최구름", department="신경과", title="전문의", available=False),
    Doctor(doc_id=41, name="정새벽", department="내과", title="원장"),
]
_BY_ID = {d.doc_id: d for d in DOCTORS}


def mk_slot(doc_id: int, when: str) -> Slot:
    start = at(when)
    d = _BY_ID[doc_id]
    return Slot(
        slot_id=slot_id_for(doc_id, start),
        doc_id=doc_id,
        doctor_name=d.name,
        department=d.department,
        start=start,
    )


# now = 2025-09-30 10:00 KST (Tuesday)
PAST_1 = mk_slot(11, "2025-09-29 09:00")
PAST_2 = mk_slot(11, "2025-09-30 09:30")
AT_NOW = mk_slot(12, "2025-09-30 10:00")
TODAY_PM = mk_slot(11, "2025-09-30 14:00")
TODAY_41 = mk_slot(41, "2025-09-30 15:00")
TIE_11 = mk_slot(11, "2025-10-01 09:00")
TIE_12 = mk_slot(12, "2025-10-01 09:00")
TAKEN = mk_slot(12, "2025-10-01 11:00")
UNAVAILABLE = mk_slot(31, "2025-10-01 10:00")
NEURO = mk_slot(21, "2025-10-02 11:00")
MID_OCT = mk_slot(11, "2025-10-15 16:30")
NOV = mk_slot(12, "2025-11-03 10:00")
NEXT_YEAR = mk_slot(11, "2026-01-05 09:00")

SLOTS = [
    PAST_1,
    PAST_2,
    AT_NOW,
    TODAY_PM,
    TODAY_41,
    TIE_11,
    TIE_12,
    TAKEN,
    UNAVAILABLE,
    NEURO,
    MID_OCT,
    NOV,
    NEXT_YEAR,
]
TAKEN_IDS = {TAKEN.slot_id}
# chronological order of every open, offered slot strictly after "now" (AT_NOW has started: not offered)
FUTURE_OPEN = [TODAY_PM, TODAY_41, TIE_11, TIE_12, NEURO, MID_OCT, NOV, NEXT_YEAR]
ALL_DOCS = [d.doc_id for d in DOCTORS]

RepoFactory = Callable[..., object]

BACKENDS = ["memory", "supabase", "supabase-paged"]


def build_repo(
    backend: str,
    clock: MutableClock,
    *,
    doctors: Iterable[Doctor] = DOCTORS,
    slots: Iterable[Slot] = SLOTS,
    taken: Iterable[int] = TAKEN_IDS,
    patients: Iterable[Patient] = (),
):
    doctors, slots, taken, patients = list(doctors), list(slots), set(taken), list(patients)
    random.Random(7).shuffle(slots)  # storage order must never leak into results
    if backend == "memory":
        return InMemoryRepository(doctors, slots, patients=patients, taken_slot_ids=taken, clock=clock)
    # No unique index (like the v1 database): the compare-and-set alone must prevent double booking.
    client = client_from_models(
        doctors,
        slots,
        taken=taken,
        patients=patients,
        reservation_extras=True,
        unique_active_reservation=False,
        now=clock.now(),
    )
    page_size = 2 if backend == "supabase-paged" else 500
    return SupabaseRepository(client, clock=clock, reservation_extras=True, page_size=page_size)


@pytest.fixture
def mclock() -> MutableClock:
    return MutableClock(FROZEN_NOW)


@pytest.fixture(params=BACKENDS)
def backend(request) -> str:
    return request.param


@pytest.fixture
def repo(backend, mclock):
    return build_repo(backend, mclock)


@pytest.fixture
def fake_client_factory() -> Callable[..., FakeSupabaseClient]:
    def make(**kwargs) -> FakeSupabaseClient:
        kwargs.setdefault("now", at("2025-09-30 10:00"))
        return client_from_models(DOCTORS, SLOTS, taken=TAKEN_IDS, **kwargs)

    return make

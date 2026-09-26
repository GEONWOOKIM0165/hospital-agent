"""Sample-hospital seed, slot generation and backend selection."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
import yaml
from pydantic import SecretStr

from main.repository.base import RepositoryError
from main.repository.factory import build_repository
from main.repository.memory_repo import InMemoryRepository, normalize_phone
from main.repository.seed import (
    SampleDoctor,
    closed_weekdays_from_labels,
    generate_slots,
    is_prebooked,
    load_sample_doctors,
    parse_hhmm,
    prebooked_slot_ids,
)
from main.repository.supabase_repo import SupabaseRepository
from tests.repository.fake_supabase import client_from_models

KST = ZoneInfo("Asia/Seoul")
START = date(2025, 9, 30)


@pytest.fixture(scope="module")
def doctors(request):
    from main.config import REPO_ROOT

    return load_sample_doctors(REPO_ROOT / "data" / "sample")


def test_load_sample_doctors(doctors, settings):
    assert len(doctors) == 17
    assert [d.doc_id for d in doctors] == sorted(d.doc_id for d in doctors)
    assert load_sample_doctors(settings.sample_data_dir / "doctors.json") == doctors
    hong = next(d for d in doctors if d.doc_id == 303)
    assert hong.name == "홍길동" and hong.available is False
    assert hong.to_doctor().available is False
    assert {d.department for d in doctors} == {
        "정형외과",
        "신경외과",
        "신경과",
        "내과",
        "마취통증의학과",
        "재활의학과",
    }


def test_generated_slots_follow_schedules(doctors):
    slots = generate_slots(doctors, start=START, days=14, tz="Asia/Seoul")
    by_id = {d.doc_id: d for d in doctors}
    assert slots and len({s.slot_id for s in slots}) == len(slots)
    assert all(s.start.weekday() != 0 for s in slots)  # closed on Monday
    for s in slots:
        doc = by_id[s.doc_id]
        assert s.start.weekday() in doc.schedule.weekdays
        assert f"{s.start:%H:%M}" in doc.schedule.times
        assert s.start.utcoffset() == timedelta(hours=9) and s.duration_min == 30
        assert (s.doctor_name, s.department) == (doc.name, doc.department)
        assert START <= s.start.date() < START + timedelta(days=14)
    assert not any(s.doc_id == 303 for s in slots)
    assert [(s.start, s.doc_id) for s in slots] == sorted((s.start, s.doc_id) for s in slots)
    expected = sum(
        len(d.schedule.times)
        for offset in range(14)
        for d in doctors
        if d.available
        and (START + timedelta(days=offset)).weekday() in d.schedule.weekdays
        and (START + timedelta(days=offset)).weekday() != 0
    )
    assert len(slots) == expected


def test_slot_ids_are_deterministic_and_window_independent(doctors):
    a = generate_slots(doctors, start=START, days=7)
    assert [s.model_dump() for s in a] == [
        s.model_dump() for s in generate_slots(doctors, start=START, days=7)
    ]
    later = generate_slots(doctors, start=START + timedelta(days=2), days=3)
    a_ids = {(s.slot_id, s.start) for s in a}
    assert {(s.slot_id, s.start) for s in later} <= a_ids
    first = a[0]
    assert str(first.slot_id).startswith(str(first.doc_id)) and str(first.slot_id).endswith(
        f"{first.start:%Y%m%d%H%M}"
    )


def test_closed_weekdays_are_configurable(doctors):
    slots = generate_slots(doctors, start=START, days=7, closed_weekdays=(1, 2))
    assert {s.start.weekday() for s in slots}.isdisjoint({1, 2})
    assert 0 not in {s.start.weekday() for s in slots}  # no doctor works Mondays anyway
    assert closed_weekdays_from_labels(["월요일"]) == (0,)
    assert closed_weekdays_from_labels(["일", "토요일", "공휴일", "월요일 오후"]) == (5, 6)


# Works every day, 12 slots a day: with ~20% pre-booked every day still has open slots.
DAY_TIMES = [f"{h:02d}:{m:02d}" for h in (9, 10, 11, 14, 15, 16) for m in (0, 30)]
EVERYDAY = SampleDoctor(
    doc_id=901,
    name="가상의",
    department="내과",
    schedule={"weekdays": [0, 1, 2, 3, 4, 5, 6], "times": DAY_TIMES},
)


def test_monday_is_closed_by_default_even_for_a_doctor_scheduled_on_monday():
    slots = generate_slots([EVERYDAY], start=START, days=14)  # 2025-09-30 is a Tuesday
    assert {s.start.weekday() for s in slots} == {1, 2, 3, 4, 5, 6}
    assert len(slots) == 12 * len(DAY_TIMES)  # 14 days minus two Mondays
    assert {
        s.start.weekday() for s in generate_slots([EVERYDAY], start=START, days=7, closed_weekdays=())
    } == set(range(7))


def write_sample(tmp_path, closed_days: list[str] | None):
    """A one-doctor sample hospital (works every day) plus an optional hospital.yaml."""
    data = tmp_path / "sample"
    data.mkdir()
    (data / "doctors.json").write_text(
        json.dumps({"doctors": [EVERYDAY.model_dump()]}, ensure_ascii=False), encoding="utf-8"
    )
    config = tmp_path / "hospital.yaml"
    if closed_days is not None:
        config.write_text(
            yaml.safe_dump(
                {
                    "name": "가상병원",
                    "website": "https://example.org/",
                    "search_domain": "example.org",
                    "closed_days": closed_days,
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
    return data, config


@pytest.mark.parametrize(
    ("closed_days", "closed"),
    [(["수요일", "일요일"], {2, 6}), ([], set()), (None, {0})],  # None: unreadable config -> Monday
)
def test_from_sample_reads_closed_days_from_the_hospital_config(
    settings, clock, tmp_path, closed_days, closed
):
    data, config = write_sample(tmp_path, closed_days)
    custom = settings.model_copy(update={"sample_data_dir": data, "hospital_config": config})
    repo = InMemoryRepository.from_sample(custom, clock)
    slots = repo.upcoming_slots([901], after=clock.now(), limit=100)
    open_days = {s.start.weekday() for s in slots}
    assert open_days == set(range(7)) - closed


def test_prebooked_pattern_is_stable_and_about_twenty_percent(doctors):
    slots = generate_slots(doctors, start=START, days=28)
    taken = prebooked_slot_ids(slots)
    assert taken == prebooked_slot_ids(slots)
    assert 0.15 <= len(taken) / len(slots) <= 0.25
    assert all(is_prebooked(sid) for sid in taken)
    assert prebooked_slot_ids(slots, ratio=0.0) == set()
    assert len(prebooked_slot_ids(slots, ratio=1.0)) == len(slots)


@pytest.mark.parametrize("bad", ["9", "25:00", "09:60", "0930", "ab:cd", "09:5"])
def test_parse_hhmm_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_hhmm(bad)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("010-1234-5678", "010-1234-5678"),
        ("01012345678", "010-1234-5678"),
        ("010 1234 5678", "010-1234-5678"),
        ("+82 10-1234-5678", "010-1234-5678"),
        ("011-123-4567", "011-123-4567"),
        ("02-123-4567", "02-123-4567"),
        ("0212345678", "02-1234-5678"),
        ("1234", None),
        ("", None),
        ("010-1234-56789", None),
    ],
)
def test_normalize_phone(raw, expected):
    assert normalize_phone(raw) == expected


def test_from_sample_serves_future_open_slots(settings, clock):
    repo = InMemoryRepository.from_sample(settings, clock)
    now = clock.now()
    slots = repo.upcoming_slots([101], after=now, limit=200)
    assert slots and all(s.start > now for s in slots)
    assert [s.start for s in slots] == sorted(s.start for s in slots)
    assert not any(is_prebooked(s.slot_id) for s in slots)
    assert max(s.start.date() for s in slots) < clock.today() + timedelta(days=settings.slot_horizon_days)
    assert repo.upcoming_slots([303], after=now) == []
    assert repo.list_departments() == [
        "정형외과",
        "신경외과",
        "신경과",
        "내과",
        "마취통증의학과",
        "재활의학과",
    ]


def test_memory_and_supabase_agree_on_the_sample_hospital(settings, clock, doctors):
    memory = InMemoryRepository.from_sample(settings, clock)
    slots = generate_slots(doctors, start=clock.today(), days=settings.slot_horizon_days, tz=clock.tz)
    client = client_from_models([d.to_doctor() for d in doctors], slots, taken=prebooked_slot_ids(slots))
    supa = SupabaseRepository(client, clock=clock, page_size=37)
    all_ids = [d.doc_id for d in doctors]
    for after in (clock.now(), datetime(2025, 10, 7, 13, 0, tzinfo=KST)):
        expected = [(s.slot_id, s.start) for s in memory.upcoming_slots(all_ids, after=after, limit=60)]
        assert [(s.slot_id, s.start) for s in supa.upcoming_slots(all_ids, after=after, limit=60)] == expected
    assert supa.list_departments() == memory.list_departments()
    assert [d.model_dump() for d in supa.find_doctors()] == [d.model_dump() for d in memory.find_doctors()]


def test_factory_builds_memory_backend(settings, clock):
    repo = build_repository(settings, clock)
    assert isinstance(repo, InMemoryRepository)
    assert repo.upcoming_slots([101], after=clock.now(), limit=1)


def test_factory_builds_supabase_backend_when_configured(settings, clock, monkeypatch):
    monkeypatch.setattr("supabase.create_client", lambda url, key, options=None: object())
    configured = settings.model_copy(
        update={
            "data_backend": "auto",
            "supabase_url": "https://example.supabase.co",
            "supabase_service_role_key": SecretStr("service-key"),
        }
    )
    assert configured.resolved_data_backend == "supabase"
    assert isinstance(build_repository(configured, clock), SupabaseRepository)


def test_factory_refuses_misconfigured_supabase(settings, clock):
    explicit = settings.model_copy(update={"data_backend": "supabase"})
    with pytest.raises(RepositoryError):
        build_repository(explicit, clock)

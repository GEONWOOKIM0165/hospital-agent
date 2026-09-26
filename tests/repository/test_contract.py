"""HospitalRepository contract: one suite, every backend (memory, Supabase fake, Supabase fake paged)."""

from __future__ import annotations

import threading
import unicodedata
from datetime import UTC, datetime, timedelta

import pytest

from main.repository.models import Patient
from tests.repository.conftest import (
    ALL_DOCS,
    AT_NOW,
    FUTURE_OPEN,
    MID_OCT,
    NEURO,
    NEXT_YEAR,
    NOV,
    PAST_1,
    PAST_2,
    TAKEN,
    TIE_11,
    TIE_12,
    TODAY_41,
    TODAY_PM,
    UNAVAILABLE,
    at,
)

NOW = at("2025-09-30 10:00")


def ids(slots):
    return [s.slot_id for s in slots]


# --- doctors -------------------------------------------------------------------------------
def test_list_departments_in_stable_order(repo):
    first = repo.list_departments()
    assert first == ["정형외과", "신경외과", "신경과", "내과"]
    assert repo.list_departments() == first


def test_find_doctors_filters(repo):
    assert [d.doc_id for d in repo.find_doctors(department="정형외과")] == [11, 12]
    assert [d.doc_id for d in repo.find_doctors(doc_ids=[21, 11])] == [11, 21]
    assert [d.doc_id for d in repo.find_doctors(name=" 김하늘 ")] == [11]
    assert repo.find_doctors(name="없는의사") == []
    assert repo.find_doctors(doc_ids=[]) == []
    assert [d.doc_id for d in repo.find_doctors(department="정형외과", name="이바다")] == [12]
    everyone = repo.find_doctors()
    assert [d.doc_id for d in everyone] == ALL_DOCS
    assert {d.doc_id: d.available for d in everyone}[31] is False
    kim = repo.find_doctors(doc_ids=[11])[0]
    assert (kim.name, kim.department, kim.title, kim.specialties) == (
        "김하늘",
        "정형외과",
        "교수",
        ["무릎 관절"],
    )


# --- schedule --------------------------------------------------------------------------------
def test_upcoming_slots_future_only_ascending(repo):
    slots = repo.upcoming_slots(ALL_DOCS, after=NOW, limit=100)
    assert ids(slots) == ids(FUTURE_OPEN)
    assert all(s.start > NOW for s in slots)
    assert [s.start for s in slots] == sorted(s.start for s in slots)
    assert PAST_1.slot_id not in ids(slots) and PAST_2.slot_id not in ids(slots)
    assert AT_NOW.slot_id not in ids(slots)  # started at exactly "now": book_slot would reject it


def test_upcoming_slots_are_future_only_even_when_after_is_in_the_past(repo, mclock):
    """A date preference such as "오늘" starts at midnight: slots that already began must not leak."""
    assert ids(repo.upcoming_slots(ALL_DOCS, after=at("2025-09-29 00:00"), limit=100)) == ids(FUTURE_OPEN)
    today = repo.upcoming_slots(ALL_DOCS, after=at("2025-09-30 00:00"), before=at("2025-10-01 00:00"))
    assert ids(today) == ids([TODAY_PM, TODAY_41])
    mclock.advance(hours=4, minutes=30)  # 14:30: the 14:00 visit has started
    assert ids(repo.upcoming_slots(ALL_DOCS, after=at("2025-09-30 00:00"), limit=2)) == ids(
        [TODAY_41, TIE_11]
    )
    assert repo.get_slot(TODAY_PM.slot_id) is None
    assert repo.upcoming_slots(ALL_DOCS, after=at("2025-09-30 00:00"), before=at("2025-09-30 14:30")) == []


def test_limit_is_applied_after_sorting(repo):
    assert ids(repo.upcoming_slots(ALL_DOCS, after=NOW, limit=4)) == ids([TODAY_PM, TODAY_41, TIE_11, TIE_12])
    assert ids(repo.upcoming_slots([12], after=NOW, limit=2)) == ids([TIE_12, NOV])
    assert repo.upcoming_slots(ALL_DOCS, after=NOW, limit=0) == []
    assert repo.upcoming_slots([], after=NOW) == []


def test_ties_are_broken_by_doctor_then_slot(repo):
    same_time = repo.upcoming_slots([12, 11], after=at("2025-10-01 09:00"), limit=2)
    assert ids(same_time) == ids([TIE_11, TIE_12])


def test_after_inclusive_before_exclusive(repo):
    window = repo.upcoming_slots(ALL_DOCS, after=at("2025-09-30 14:00"), before=at("2025-10-01 09:00"))
    assert ids(window) == ids([TODAY_PM, TODAY_41])
    assert repo.upcoming_slots(ALL_DOCS, after=NOW, before=NOW) == []


def test_upcoming_slots_across_month_and_year_boundaries(repo):
    assert ids(repo.upcoming_slots(ALL_DOCS, after=at("2025-10-16 00:00"))) == ids([NOV, NEXT_YEAR])
    assert ids(repo.upcoming_slots(ALL_DOCS, after=at("2025-10-15 16:30"), limit=1)) == ids([MID_OCT])
    assert ids(repo.upcoming_slots(ALL_DOCS, after=at("2025-12-31 23:59"))) == ids([NEXT_YEAR])


def test_naive_and_foreign_timezone_bounds_mean_the_same_instant(repo):
    naive = repo.upcoming_slots(ALL_DOCS, after=datetime(2025, 9, 30, 10, 0), limit=3)
    utc = repo.upcoming_slots(ALL_DOCS, after=datetime(2025, 9, 30, 1, 0, tzinfo=UTC), limit=3)
    assert ids(naive) == ids(utc) == ids([TODAY_PM, TODAY_41, TIE_11])
    assert all(s.start.utcoffset() == timedelta(hours=9) for s in naive)


def test_unavailable_doctor_has_no_slots(repo):
    assert repo.upcoming_slots([31], after=NOW) == []
    assert repo.get_slot(UNAVAILABLE.slot_id) is None
    patient = repo.create_patient("홍길동", "010-1234-5678")
    result = repo.book_slot(slot_id=UNAVAILABLE.slot_id, patient=patient, symptoms=[], now=NOW)
    assert (result.ok, result.reason) == (False, "slot_not_found")


def test_get_slot(repo):
    slot = repo.get_slot(NEURO.slot_id)
    assert slot is not None
    assert (slot.doc_id, slot.doctor_name, slot.department, slot.start) == (
        21,
        "박산들",
        "신경외과",
        NEURO.start,
    )
    assert slot.label == "10월 2일(목) 11:00"
    assert repo.get_slot(TAKEN.slot_id) is None
    assert repo.get_slot(123456789) is None
    for started in (PAST_1, PAST_2, AT_NOW):  # open in storage, but no longer offered
        assert repo.get_slot(started.slot_id) is None


# --- patients --------------------------------------------------------------------------------
def test_patient_identity_is_name_plus_phone(repo):
    created = repo.create_patient("홍길동", "01012345678", gender="남")
    assert created.phone == "010-1234-5678" and created.name == "홍길동" and created.gender == "남"
    assert repo.find_patient("홍길동", "010-1234-5678").patient_id == created.patient_id
    assert repo.find_patient(" 홍길동 ", "010 1234 5678").patient_id == created.patient_id
    assert repo.find_patient("홍길동", "+82 10-1234-5678").patient_id == created.patient_id
    assert repo.find_patient("홍길순", "010-1234-5678") is None  # wrong name -> nothing revealed
    assert repo.find_patient("홍길동", "010-9999-9999") is None
    assert repo.find_patient("", "010-1234-5678") is None
    assert repo.find_patient("홍길동", "1234") is None


def test_create_patient_is_idempotent_and_family_phone_is_separate(repo):
    first = repo.create_patient("홍길동", "010-1234-5678")
    again = repo.create_patient("홍길동", "010.1234.5678")
    assert again.patient_id == first.patient_id
    sibling = repo.create_patient("홍길순", "010-1234-5678")
    assert sibling.patient_id != first.patient_id
    assert repo.find_patient("홍길순", "01012345678").patient_id == sibling.patient_id


def test_decomposed_hangul_and_country_code_still_identify_the_patient(repo):
    """macOS/IME input can arrive as NFD jamo; "+82 010-..." is a common way to write a mobile number."""
    created = repo.create_patient("홍길동", "010-1234-5678")
    nfd = unicodedata.normalize("NFD", "홍길동")
    assert nfd != "홍길동"
    assert repo.find_patient(nfd, "+82 010-1234-5678").patient_id == created.patient_id
    assert repo.create_patient(nfd, "010-1234-5678").patient_id == created.patient_id
    assert [d.doc_id for d in repo.find_doctors(name=unicodedata.normalize("NFD", "김하늘"))] == [11]
    assert [d.doc_id for d in repo.find_doctors(department=unicodedata.normalize("NFD", "신경외과"))] == [21]


def test_concurrent_first_visits_converge_on_one_patient(repo):
    barrier = threading.Barrier(5)
    got: list[int] = []

    def create() -> None:
        barrier.wait()
        got.append(repo.create_patient("홍길동", "010-1234-5678").patient_id)

    threads = [threading.Thread(target=create) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(got) == 5 and len(set(got)) == 1
    assert repo.find_patient("홍길동", "010-1234-5678").patient_id == got[0]


@pytest.mark.parametrize(
    ("name", "phone"), [("", "010-1234-5678"), ("   ", "010-1234-5678"), ("홍길동", "12345")]
)
def test_create_patient_rejects_invalid_identity(repo, name, phone):
    with pytest.raises(ValueError):
        repo.create_patient(name, phone)


# --- booking ---------------------------------------------------------------------------------
def test_book_slot_success(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    result = repo.book_slot(
        slot_id=NEURO.slot_id, patient=patient, symptoms=["허리 통증", "다리 저림"], now=NOW
    )
    assert result.ok and result.reason is None
    r = result.reservation
    assert (r.patient_id, r.patient_name, r.doc_id, r.doctor_name, r.department) == (
        patient.patient_id,
        "홍길동",
        21,
        "박산들",
        "신경외과",
    )
    assert (r.start, r.status, r.slot_id, r.symptoms) == (
        NEURO.start,
        "확정",
        NEURO.slot_id,
        ["허리 통증", "다리 저림"],
    )
    assert repo.get_slot(NEURO.slot_id) is None
    assert NEURO.slot_id not in ids(repo.upcoming_slots(ALL_DOCS, after=NOW, limit=100))
    listed = repo.list_reservations(patient.patient_id)
    assert [x.reservation_id for x in listed] == [r.reservation_id]
    assert listed[0].symptoms == ["허리 통증", "다리 저림"] and listed[0].slot_id == NEURO.slot_id


def test_booking_a_string_symptom_keeps_it_whole(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    result = repo.book_slot(slot_id=TODAY_PM.slot_id, patient=patient, symptoms="무릎 통증", now=NOW)
    assert result.reservation.symptoms == ["무릎 통증"]


def test_booked_or_taken_slot_is_rejected(repo):
    a = repo.create_patient("홍길동", "010-1234-5678")
    b = repo.create_patient("김철수", "010-2222-3333")
    assert repo.book_slot(slot_id=TODAY_PM.slot_id, patient=a, symptoms=[], now=NOW).ok
    second = repo.book_slot(slot_id=TODAY_PM.slot_id, patient=b, symptoms=[], now=NOW)
    assert (second.ok, second.reason, second.reservation) == (False, "slot_taken", None)
    pre_taken = repo.book_slot(slot_id=TAKEN.slot_id, patient=b, symptoms=[], now=NOW)
    assert (pre_taken.ok, pre_taken.reason) == (False, "slot_taken")


def test_past_slot_is_rejected(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    for slot in (PAST_1, PAST_2, AT_NOW):  # a slot starting exactly now is too late as well
        result = repo.book_slot(slot_id=slot.slot_id, patient=patient, symptoms=[], now=NOW)
        assert (result.ok, result.reason) == (False, "slot_in_past")
    # the caller's ``now`` decides for book_slot: the same slot is bookable at an earlier instant
    early = repo.book_slot(slot_id=AT_NOW.slot_id, patient=patient, symptoms=[], now=at("2025-09-30 09:59"))
    assert early.ok


def test_reason_codes_are_checked_in_the_documented_order(repo):
    """slot_not_found > slot_in_past > slot_taken > patient_not_found, identically on every backend."""
    ghost = Patient(patient_id=99999, name="유령", phone="010-0000-0000")
    later = at("2025-10-02 00:00")  # after TAKEN (10-01 11:00) started
    assert (
        repo.book_slot(slot_id=TAKEN.slot_id, patient=ghost, symptoms=[], now=later).reason == "slot_in_past"
    )
    assert repo.book_slot(slot_id=TAKEN.slot_id, patient=ghost, symptoms=[], now=NOW).reason == "slot_taken"
    assert repo.book_slot(slot_id=UNAVAILABLE.slot_id, patient=ghost, symptoms=[], now=later).reason == (
        "slot_not_found"
    )


def test_unknown_slot_and_unknown_patient(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    assert repo.book_slot(slot_id=42, patient=patient, symptoms=[], now=NOW).reason == "slot_not_found"
    ghost = Patient(patient_id=99999, name="유령", phone="010-0000-0000")
    result = repo.book_slot(slot_id=NEURO.slot_id, patient=ghost, symptoms=[], now=NOW)
    assert (result.ok, result.reason) == (False, "patient_not_found")
    assert repo.get_slot(NEURO.slot_id) is not None  # nothing was locked


def test_reservation_uses_the_stored_patient_name(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    tampered = patient.model_copy(update={"name": "다른사람"})
    result = repo.book_slot(slot_id=NEURO.slot_id, patient=tampered, symptoms=[], now=NOW)
    assert result.reservation.patient_name == "홍길동"


def race(repo, slot_id: int, patients: list[Patient]) -> list:
    """All patients try to book one slot at the same instant."""
    fake = getattr(repo, "_client", None)
    if fake is not None:  # Supabase fake: a real round trip per request makes the threads interleave
        fake.latency = 0.002
    barrier = threading.Barrier(len(patients))
    results: list = [None] * len(patients)

    def book(i: int) -> None:
        barrier.wait()
        results[i] = repo.book_slot(slot_id=slot_id, patient=patients[i], symptoms=[], now=NOW)

    threads = [threading.Thread(target=book, args=(i,)) for i in range(len(patients))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    if fake is not None:
        fake.latency = 0.0
    return results


def test_double_booking_race_exactly_one_wins(repo):
    patients = [repo.create_patient(f"환자{chr(0xAC00 + i)}", f"010-5555-{1000 + i}") for i in range(6)]
    for slot in (TODAY_PM, TIE_11, MID_OCT, NOV):
        results = race(repo, slot.slot_id, patients)
        assert sum(r.ok for r in results) == 1
        assert sorted(r.reason for r in results if not r.ok) == ["slot_taken"] * (len(patients) - 1)
    booked = [r for p in patients for r in repo.list_reservations(p.patient_id)]
    assert len(booked) == 4 and len({r.slot_id for r in booked}) == 4


# --- reservations --------------------------------------------------------------------------
def test_list_reservations_newest_first_and_active_only(repo):
    patient = repo.create_patient("홍길동", "010-1234-5678")
    made = [
        repo.book_slot(slot_id=s.slot_id, patient=patient, symptoms=[], now=NOW).reservation
        for s in (TODAY_PM, NOV, TIE_11)
    ]
    assert [r.start for r in repo.list_reservations(patient.patient_id)] == [
        NOV.start,
        TIE_11.start,
        TODAY_PM.start,
    ]
    assert repo.cancel_reservation(made[2].reservation_id, patient_id=patient.patient_id)
    active = repo.list_reservations(patient.patient_id)
    assert [r.slot_id for r in active] == [NOV.slot_id, TODAY_PM.slot_id]
    everything = repo.list_reservations(patient.patient_id, active_only=False)
    assert [(r.slot_id, r.status) for r in everything] == [
        (NOV.slot_id, "확정"),
        (TIE_11.slot_id, "취소"),
        (TODAY_PM.slot_id, "확정"),
    ]
    assert repo.list_reservations(987654) == []
    stranger = repo.create_patient("김철수", "010-2222-3333")
    assert repo.list_reservations(stranger.patient_id, active_only=False) == []


def test_cancel_by_non_owner_is_rejected(repo):
    owner = repo.create_patient("홍길동", "010-1234-5678")
    other = repo.create_patient("김철수", "010-2222-3333")
    res = repo.book_slot(slot_id=NEURO.slot_id, patient=owner, symptoms=[], now=NOW).reservation
    assert repo.cancel_reservation(res.reservation_id, patient_id=other.patient_id) is False
    assert repo.list_reservations(owner.patient_id)[0].status == "확정"
    assert repo.get_slot(NEURO.slot_id) is None
    assert repo.cancel_reservation(424242, patient_id=owner.patient_id) is False


def test_cancel_reopens_future_slot(repo):
    owner = repo.create_patient("홍길동", "010-1234-5678")
    other = repo.create_patient("김철수", "010-2222-3333")
    res = repo.book_slot(slot_id=NEURO.slot_id, patient=owner, symptoms=["두통"], now=NOW).reservation
    assert repo.cancel_reservation(res.reservation_id, patient_id=owner.patient_id) is True
    assert repo.get_slot(NEURO.slot_id) is not None
    assert NEURO.slot_id in ids(repo.upcoming_slots(ALL_DOCS, after=NOW, limit=100))
    assert repo.list_reservations(owner.patient_id) == []
    assert (
        repo.cancel_reservation(res.reservation_id, patient_id=owner.patient_id) is False
    )  # already cancelled
    assert repo.book_slot(slot_id=NEURO.slot_id, patient=other, symptoms=[], now=NOW).ok


def test_cancelling_a_past_reservation_keeps_the_slot_closed(repo, mclock):
    owner = repo.create_patient("홍길동", "010-1234-5678")
    res = repo.book_slot(slot_id=TIE_11.slot_id, patient=owner, symptoms=[], now=NOW).reservation
    mclock.advance(days=1, hours=2)  # 2025-10-01 12:00: the 09:00 visit is over
    assert repo.cancel_reservation(res.reservation_id, patient_id=owner.patient_id) is True
    assert repo.list_reservations(owner.patient_id, active_only=False)[0].status == "취소"
    assert repo.get_slot(TIE_11.slot_id) is None
    # Had the slot been reopened, a booking evaluated at an earlier instant would now succeed.
    other = repo.create_patient("김철수", "010-2222-3333")
    assert repo.book_slot(slot_id=TIE_11.slot_id, patient=other, symptoms=[], now=NOW).reason == "slot_taken"

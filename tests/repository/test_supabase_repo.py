"""Supabase-only behaviour: query shape, compensation paths, schema mapping, error hygiene."""

from __future__ import annotations

import logging
import threading

import pytest

from main.config import Settings
from main.repository.base import RepositoryError
from main.repository.models import Patient
from main.repository.supabase_repo import SupabaseRepository, SupabaseStorageError
from tests.repository.conftest import (
    ALL_DOCS,
    DOCTORS,
    FUTURE_OPEN,
    NEURO,
    PAST_2,
    SLOTS,
    TAKEN_IDS,
    TIE_11,
    TODAY_PM,
    UNAVAILABLE,
    at,
    mk_slot,
)
from tests.repository.fake_supabase import client_from_models

NOW = at("2025-09-30 10:00")
PII = ("홍길동", "010-1234-5678", "01012345678")


def supabase_settings(**overrides) -> Settings:
    """Explicit values so a developer's exported SUPABASE_* variables cannot leak into the test."""
    values = {"supabase_url": None, "supabase_anon_key": None, "supabase_service_role_key": None}
    return Settings(**(values | overrides))


def make_repo(fake_client_factory, mclock, *, client_kwargs=None, **repo_kwargs):
    client = fake_client_factory(**(client_kwargs or {}))
    return client, SupabaseRepository(client, clock=mclock, **repo_kwargs)


def slot_row(client, slot_id):
    return next(r for r in client.rows("가용일정") if r["일정ID"] == slot_id)


def book(repo, slot, name="홍길동", phone="010-1234-5678", symptoms=("무릎 통증",)):
    patient = repo.create_patient(name, phone)
    return patient, repo.book_slot(slot_id=slot.slot_id, patient=patient, symptoms=list(symptoms), now=NOW)


# --- query shape -----------------------------------------------------------------------------
def test_slots_of_many_doctors_come_from_one_ordered_query(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    repo.upcoming_slots(ALL_DOCS, after=NOW, limit=5)
    (call,) = client.calls_to("가용일정", "select")
    kinds = {f[0]: f for f in call.filters}
    assert kinds["in"][1] == "DocID_응급실포함" and kinds["in"][2] == [
        11,
        12,
        21,
        41,
    ]  # unavailable 31 dropped
    assert ("eq", "예약가능여부", "Y") in call.filters
    assert "or" in kinds  # day-level future filter runs in the database
    assert [c for c, _ in call.orders][:5] == ["진료년", "진료월", "진료일", "진료시", "진료분"]
    assert call.limit is None and call.range == (0, 499)  # never LIMIT before the exact sort


def test_database_prefilter_starts_today_when_after_is_in_the_past(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    repo.upcoming_slots(ALL_DOCS, after=at("2024-01-01 00:00"))
    call = client.calls_to("가용일정", "select")[0]
    (day_filter,) = [f[2] for f in call.filters if f[0] == "or"]
    assert (
        day_filter
        == "진료년.gt.2025,and(진료년.eq.2025,진료월.gt.9),and(진료년.eq.2025,진료월.eq.9,진료일.gte.30)"
    )


def test_python_sort_does_not_trust_server_order(fake_client_factory, mclock):
    _, repo = make_repo(fake_client_factory, mclock, client_kwargs={"ignore_order": True, "shuffle_seed": 3})
    got = repo.upcoming_slots(ALL_DOCS, after=NOW, limit=100)
    assert [s.slot_id for s in got] == [s.slot_id for s in FUTURE_OPEN]


@pytest.mark.parametrize("page_size", [1, 2, 3, 7, 500])
def test_pagination_gives_identical_results(fake_client_factory, mclock, page_size):
    _, repo = make_repo(fake_client_factory, mclock, page_size=page_size)
    for limit in (1, 3, 100):
        got = repo.upcoming_slots(ALL_DOCS, after=NOW, limit=limit)
        assert [s.slot_id for s in got] == [s.slot_id for s in FUTURE_OPEN[:limit]]


@pytest.mark.parametrize("max_rows", [5, 6, 7])  # >= the 5 doctors, < the 10 candidate slot rows
def test_server_row_cap_below_page_size_does_not_truncate(fake_client_factory, mclock, max_rows):
    """PostgREST "Max rows" may return fewer rows than asked for; that is not the end of the data."""
    _, repo = make_repo(fake_client_factory, mclock, client_kwargs={"max_rows": max_rows})
    got = repo.upcoming_slots(ALL_DOCS, after=NOW, limit=100)
    assert [s.slot_id for s in got] == [s.slot_id for s in FUTURE_OPEN]


def test_paging_stops_early_once_enough_slots(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock, page_size=2)
    repo.upcoming_slots(ALL_DOCS, after=NOW, limit=2)
    assert len(client.calls_to("가용일정", "select")) <= 2


def test_slot_reopened_between_pages_is_not_listed_twice(mclock):
    """Offset paging: a slot that reopens before the current offset shifts an already-read row into
    the next page. The listing must still hold distinct slots in order."""
    early, b, c, d = (mk_slot(11, f"2025-10-01 {h}") for h in ("09:00", "10:00", "11:00", "14:00"))
    client = client_from_models(DOCTORS, [early, b, c, d], taken={early.slot_id})
    repo = SupabaseRepository(client, clock=mclock, page_size=1)

    def reopen_before_second_page(q) -> bool:
        if q.op == "select" and q._range == (1, 1):
            next(r for r in client.tables["가용일정"] if r["일정ID"] == early.slot_id)["예약가능여부"] = "Y"
        return False  # never an actual failure: used as a hook

    client.fail("select", "가용일정", when=reopen_before_second_page)
    got = repo.upcoming_slots([11], after=NOW, limit=3)
    assert [s.slot_id for s in got] == [b.slot_id, c.slot_id, d.slot_id]


# --- booking compensation ----------------------------------------------------------------
def test_insert_failure_reverts_the_lock(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("insert", "예약정보")
    _, result = book(repo, NEURO)
    assert (result.ok, result.reason) == (False, "storage_error")
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "Y"
    assert client.rows("예약정보") == []
    assert repo.get_slot(NEURO.slot_id) is not None


def test_empty_insert_response_is_a_failure_and_reverts(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("insert", "예약정보", mode="empty")
    _, result = book(repo, NEURO)
    assert result.reason == "storage_error"
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "Y"


def test_failed_revert_is_detected_and_logged_without_pii(fake_client_factory, mclock, caplog):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("insert", "예약정보")
    client.fail("update", "가용일정", when=lambda q: q.payload == {"예약가능여부": "Y"})
    with caplog.at_level(logging.DEBUG, logger="main.repository"):
        _, result = book(repo, NEURO)
    assert result.reason == "storage_error"
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "N"  # stays locked: safe, flagged for ops
    assert "NOT verified" in caplog.text
    assert not any(p in caplog.text for p in PII)


def test_lost_insert_response_is_recovered_not_double_compensated(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("insert", "예약정보", mode="apply_then_raise")
    patient, result = book(repo, NEURO)
    assert result.ok and result.reservation.patient_id == patient.patient_id
    assert len(client.rows("예약정보")) == 1
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "N"


def test_unknown_booking_outcome_keeps_the_slot_closed(fake_client_factory, mclock):
    """Insert failed AND the follow-up check failed: we cannot know, so never reopen the slot."""
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("insert", "예약정보", mode="apply_then_raise")
    client.fail("select", "예약정보")
    _, result = book(repo, NEURO)
    assert result.reason == "storage_error"
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "N"
    assert not [c for c in client.calls_to("가용일정", "update") if c.payload == {"예약가능여부": "Y"}]


def test_unique_violation_keeps_the_slot_closed(fake_client_factory, mclock):
    """Legacy inconsistency: the slot says open but an active reservation already holds the time."""
    client, repo = make_repo(fake_client_factory, mclock, client_kwargs={"unique_active_reservation": True})
    first, _ = book(repo, NEURO)
    client.tables["가용일정"][[r["일정ID"] for r in client.tables["가용일정"]].index(NEURO.slot_id)][
        "예약가능여부"
    ] = "Y"
    _, result = book(repo, NEURO, name="김철수", phone="010-2222-3333")
    assert (result.ok, result.reason) == (False, "slot_taken")
    assert slot_row(client, NEURO.slot_id)["예약가능여부"] == "N"
    assert len(client.rows("예약정보")) == 1


def test_cas_touching_no_row_means_taken(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("update", "가용일정", mode="empty")  # someone else won between read and CAS
    _, result = book(repo, NEURO)
    assert (result.ok, result.reason) == (False, "slot_taken")
    assert client.rows("예약정보") == []


def test_cas_guard_rejects_a_slot_taken_between_read_and_lock(fake_client_factory, mclock):
    """Deterministic interleaving: another request closes the slot right after our read."""
    client, repo = make_repo(fake_client_factory, mclock, client_kwargs={"unique_active_reservation": False})
    patient = repo.create_patient("홍길동", "010-1234-5678")

    def someone_else_wins(q) -> bool:
        if q.payload == {"예약가능여부": "N"}:
            next(r for r in client.tables["가용일정"] if r["일정ID"] == NEURO.slot_id)["예약가능여부"] = "N"
        return False  # a hook, not a failure

    client.fail("update", "가용일정", when=someone_else_wins)
    result = repo.book_slot(slot_id=NEURO.slot_id, patient=patient, symptoms=[], now=NOW)
    assert (result.ok, result.reason) == (False, "slot_taken")
    assert client.rows("예약정보") == []


def test_race_is_decided_by_cas_even_without_unique_index(mclock):
    client = client_from_models(
        DOCTORS, SLOTS, taken=TAKEN_IDS, unique_active_reservation=False, latency=0.002
    )
    repo = SupabaseRepository(client, clock=mclock)
    patients = [
        repo.create_patient(n, f"010-7777-{1000 + i}") for i, n in enumerate(["가나", "다라", "마바", "사아"])
    ]
    barrier = threading.Barrier(len(patients))
    results = []

    def run(p):
        barrier.wait()
        results.append(repo.book_slot(slot_id=TODAY_PM.slot_id, patient=p, symptoms=[], now=NOW))

    threads = [threading.Thread(target=run, args=(p,)) for p in patients]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert sum(r.ok for r in results) == 1
    assert len(client.rows("예약정보")) == 1


def test_storage_error_during_booking_is_a_result_not_an_exception(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    patient = repo.create_patient("홍길동", "010-1234-5678")
    client.fail("select", "가용일정")
    result = repo.book_slot(slot_id=NEURO.slot_id, patient=patient, symptoms=[], now=NOW)
    assert (result.ok, result.reason) == (False, "storage_error")


# --- schema mapping ------------------------------------------------------------------------
def test_reservation_row_matches_the_v1_schema(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)  # default: no optional columns
    patient, result = book(repo, NEURO, symptoms=["허리 통증"])
    (row,) = client.rows("예약정보")
    assert row["환자ID"] == patient.patient_id and row["환자명"] == "홍길동"
    assert (row["진료일자"], row["진료시간"], row["종료시간"]) == ("2025-10-02", "11:00", "11:30")
    assert (row["DocID"], row["예약구분"], row["예약상태"]) == (21, "외래 진료", "확정")
    assert (row["예약시간"], row["예약일자"], row["수정일자"]) == ("10:00", "2025-09-30", "2025-09-30")
    assert "일정ID" not in row and "증상" not in row
    # the booking result still reports what was booked
    assert result.reservation.slot_id == NEURO.slot_id and result.reservation.symptoms == ["허리 통증"]
    listed = repo.list_reservations(patient.patient_id)[0]
    assert (listed.slot_id, listed.symptoms, listed.doctor_name) == (None, [], "박산들")


def test_optional_columns_are_written_when_enabled(fake_client_factory, mclock):
    client, repo = make_repo(
        fake_client_factory, mclock, client_kwargs={"reservation_extras": True}, reservation_extras=True
    )
    book(repo, NEURO, symptoms=["허리 통증", "다리 저림"])
    (row,) = client.rows("예약정보")
    assert (row["일정ID"], row["증상"]) == (NEURO.slot_id, "허리 통증, 다리 저림")


def test_patient_insert_never_writes_a_password(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    repo.create_patient("홍길동", "01012345678", gender="남")
    (insert,) = client.calls_to("환자정보", "insert")
    assert "환자PWD" not in insert.payload
    assert insert.payload["전화번호"] == "010-1234-5678"
    for call in client.calls_to("환자정보", "select"):
        assert "환자PWD" not in call.columns and "*" not in call.columns


def stale_first_lookup(repo) -> None:
    """Make the next ``find_patient`` miss, as if another request's insert had not landed yet."""
    real = repo.find_patient
    state = {"stale": True}

    def lookup(name, phone):
        if state.pop("stale", False):
            return None
        return real(name, phone)

    repo.find_patient = lookup


def test_create_patient_race_lost_to_unique_index_returns_the_existing_record(fake_client_factory, mclock):
    """Our lookup ran before the other request's insert landed; our insert then hits 23505."""
    client, repo = make_repo(fake_client_factory, mclock)
    first = repo.create_patient("홍길동", "010-1234-5678")
    stale_first_lookup(repo)
    again = repo.create_patient("홍길동", "010-1234-5678")
    assert again.patient_id == first.patient_id and len(client.rows("환자정보")) == 1


def test_create_patient_without_unique_index_converges_on_the_lowest_id(fake_client_factory, mclock):
    """v1 databases lack the (이름, 전화번호) index: a duplicate row may be inserted, but every caller
    gets the canonical record, so reservations never scatter over two ids."""
    client, repo = make_repo(fake_client_factory, mclock, client_kwargs={"unique_patient_identity": False})
    first = repo.create_patient("홍길동", "010-1234-5678")
    stale_first_lookup(repo)
    assert repo.create_patient("홍길동", "010-1234-5678").patient_id == first.patient_id
    assert len(client.rows("환자정보")) == 2  # our insert landed too, yet the lowest id wins
    assert repo.find_patient("홍길동", "010-1234-5678").patient_id == first.patient_id


def test_legacy_phone_formats_match(mclock):
    legacy = Patient(patient_id=7, name="홍길동", phone="01012345678")
    client = client_from_models(DOCTORS, SLOTS, patients=[legacy])
    repo = SupabaseRepository(client, clock=mclock)
    found = repo.find_patient("홍길동", "010-1234-5678")
    assert found is not None and found.patient_id == 7 and found.phone == "010-1234-5678"
    assert repo.create_patient("홍길동", "010 1234 5678").patient_id == 7
    assert len(client.rows("환자정보")) == 1


def test_time_columns_with_seconds_and_unknown_status_rows(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    patient = repo.create_patient("홍길동", "010-1234-5678")
    base = {"환자ID": patient.patient_id, "환자명": "홍길동", "DocID": 11, "예약구분": "외래 진료"}
    client.tables["예약정보"] += [
        {**base, "예약ID": 1, "진료일자": "2025-10-01", "진료시간": "09:00:00", "예약상태": "확정"},
        {**base, "예약ID": 2, "진료일자": "2025-10-08", "진료시간": "09:30:00", "예약상태": "완료"},
    ]
    client.tables["예약정보"] = [client._full_row("예약정보", r) for r in client.tables["예약정보"]]
    everything = repo.list_reservations(patient.patient_id, active_only=False)
    assert [(r.reservation_id, r.start) for r in everything] == [(1, at("2025-10-01 09:00"))]


def test_cancel_reopens_slot_by_doctor_date_and_time(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)  # no 일정ID column in 예약정보
    patient, result = book(repo, TIE_11)
    assert repo.cancel_reservation(result.reservation.reservation_id, patient_id=patient.patient_id)
    reopen = [c for c in client.calls_to("가용일정", "update") if c.payload == {"예약가능여부": "Y"}]
    assert len(reopen) == 1
    assert {(op, col) for op, col, _ in reopen[0].filters} >= {
        ("eq", "DocID_응급실포함"),
        ("eq", "진료년"),
        ("eq", "진료월"),
        ("eq", "진료일"),
        ("eq", "진료시"),
        ("eq", "진료분"),
    }
    assert slot_row(client, TIE_11.slot_id)["예약가능여부"] == "Y"


def test_cancel_leaves_slot_closed_while_another_active_reservation_holds_it(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock, client_kwargs={"unique_active_reservation": False})
    patient, result = book(repo, TIE_11)
    duplicate = {**client.rows("예약정보")[0], "예약ID": 99, "환자ID": 12345}  # legacy duplicate row
    client.tables["예약정보"].append(duplicate)
    assert repo.cancel_reservation(result.reservation.reservation_id, patient_id=patient.patient_id)
    assert slot_row(client, TIE_11.slot_id)["예약가능여부"] == "N"


def test_cancel_of_other_patients_reservation_touches_nothing(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    _, result = book(repo, TIE_11)
    stranger = repo.create_patient("김철수", "010-2222-3333")
    before = len(client.calls_to("예약정보", "update"))
    assert repo.cancel_reservation(result.reservation.reservation_id, patient_id=stranger.patient_id) is False
    assert len(client.calls_to("예약정보", "update")) == before


# --- rpc -------------------------------------------------------------------------------------
def test_rpc_booking_path(fake_client_factory, mclock):
    client, repo = make_repo(
        fake_client_factory,
        mclock,
        client_kwargs={"reservation_extras": True},
        reservation_extras=True,
        use_rpc=True,
    )
    patient, result = book(repo, NEURO, symptoms=["두통"])
    assert (
        result.ok and result.reservation.slot_id == NEURO.slot_id and result.reservation.symptoms == ["두통"]
    )
    assert result.reservation.start == NEURO.start and result.reservation.doctor_name == "박산들"
    assert [c.table for c in client.calls if c.op == "rpc"] == ["book_slot"]
    again = repo.book_slot(slot_id=NEURO.slot_id, patient=patient, symptoms=[], now=NOW)
    assert again.reason == "slot_taken"
    past = repo.book_slot(slot_id=PAST_2.slot_id, patient=patient, symptoms=[], now=NOW)
    assert past.reason == "slot_in_past"


def test_rpc_rejections_use_the_same_reason_codes(fake_client_factory, mclock):
    client, repo = make_repo(
        fake_client_factory,
        mclock,
        client_kwargs={"reservation_extras": True},
        reservation_extras=True,
        use_rpc=True,
    )
    patient = repo.create_patient("홍길동", "010-1234-5678")
    ghost = Patient(patient_id=99999, name="유령", phone="010-0000-0000")
    cases = [(UNAVAILABLE, patient, "slot_not_found"), (NEURO, ghost, "patient_not_found")]
    for slot, who, reason in cases:
        result = repo.book_slot(slot_id=slot.slot_id, patient=who, symptoms=[], now=NOW)
        assert (result.ok, result.reason) == (False, reason)
    assert repo.book_slot(slot_id=42, patient=patient, symptoms=[], now=NOW).reason == "slot_not_found"
    assert slot_row(client, UNAVAILABLE.slot_id)["예약가능여부"] == "Y" and client.rows("예약정보") == []


def test_rpc_unexpected_result_is_a_storage_error(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock, use_rpc=True)
    patient = repo.create_patient("홍길동", "010-1234-5678")
    for reply in ({"ok": False, "reason": "column 전화번호 does not exist"}, {"ok": False}, None):
        client.rpc_handlers["book_slot"] = lambda _c, _p, r=reply: r
        result = repo.book_slot(slot_id=NEURO.slot_id, patient=patient, symptoms=[], now=NOW)
        assert (result.ok, result.reason) == (False, "storage_error")


def test_rpc_booking_reports_symptoms_even_without_the_optional_columns(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock, use_rpc=True)  # 증상/일정ID not in 예약정보
    _, result = book(repo, NEURO, symptoms=[" 허리  통증 ", "허리 통증"])
    assert result.ok and result.reservation.symptoms == ["허리 통증"]
    assert result.reservation.slot_id == NEURO.slot_id
    assert client.calls_to("book_slot", "rpc")[0].payload["p_symptoms"] == "허리 통증"


# --- error hygiene & construction ------------------------------------------------------------
def test_storage_errors_are_sanitized(fake_client_factory, mclock):
    client, repo = make_repo(fake_client_factory, mclock)
    client.fail("select", "의사", code="42501")
    with pytest.raises(SupabaseStorageError) as info:
        repo.find_doctors()
    message = str(info.value)
    assert "code=42501" in message and not any(p in message for p in PII)
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert isinstance(info.value, RepositoryError)


def test_from_settings_prefers_the_service_role_key(monkeypatch, caplog):
    captured = {}

    def fake_create_client(url, key, options=None):
        captured.update(url=url, key=key, options=options)
        return object()

    monkeypatch.setattr("supabase.create_client", fake_create_client)
    both = supabase_settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
        supabase_service_role_key="service-key",
    )
    assert isinstance(SupabaseRepository.from_settings(both), SupabaseRepository)
    assert captured["key"] == "service-key" and captured["options"].persist_session is False

    anon_only = supabase_settings(supabase_url="https://example.supabase.co", supabase_anon_key="anon-key")
    with caplog.at_level(logging.WARNING, logger="main.repository"):
        SupabaseRepository.from_settings(anon_only)
    assert captured["key"] == "anon-key" and "anon key" in caplog.text
    assert "anon-key" not in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"supabase_url": "https://example.supabase.co"},
        {"supabase_url": "https://x.co", "supabase_anon_key": "  "},
    ],
)
def test_from_settings_requires_credentials(kwargs):
    with pytest.raises(RepositoryError):
        SupabaseRepository.from_settings(supabase_settings(**kwargs))

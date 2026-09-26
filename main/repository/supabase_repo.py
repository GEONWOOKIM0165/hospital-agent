"""Supabase (PostgREST) ``HospitalRepository`` over the existing project's fixed Korean schema.

**Server-side only.** ``from_settings`` prefers the service-role key, which bypasses Row Level
Security; this object must never be shipped to a browser or exposed to the LLM as a tool. With the
anon key, RLS may hide rows, and the booking compare-and-set then sees every slot as taken.

Korean table and column names are defined once below (they mirror what v1 read and wrote; see
``supabase/schema.sql`` for the reference DDL). Why the queries look the way they do:

- ``가용일정`` has no timestamp column, so slots are filtered server-side at day granularity,
  ordered by (년, 월, 일, 시, 분), paged, then filtered/sorted exactly in Python and only then limited.
  Slots that already started are never offered. v1 limited before sorting and returned arbitrary
  or past slots.
- Booking = CAS ``update(예약가능여부='N') where 일정ID=? and 예약가능여부='Y'`` that must touch exactly
  one row, then the reservation insert. If the insert fails we first check whether it landed anyway
  (ambiguous network failure), and only then revert the lock and read it back to verify.
- Storage errors become :class:`SupabaseStorageError` carrying only the error class and SQLSTATE /
  PostgREST code; raw messages can contain row values (names, phone numbers) and are dropped.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from main.clock import Clock
from main.config import Settings
from main.repository.base import RepositoryError
from main.repository.memory_repo import (
    as_aware,
    clean_symptoms,
    clean_text,
    normalize_name,
    normalize_phone,
    phone_digits,
)
from main.repository.models import BookingResult, Doctor, Patient, Reservation, Slot

logger = logging.getLogger(__name__)

# --- schema (the only place Korean names appear) ----------------------------------------------
T_DOCTOR = "의사"
T_SLOT = "가용일정"
T_PATIENT = "환자정보"
T_RESERVATION = "예약정보"

D_ID, D_NAME, D_DEPT = "DocID", "의료진명", "진료과"
D_TITLE, D_SPECIALTIES, D_AVAILABLE = "직함", "전문분야", "진료가능여부"  # optional columns
D_PROFILE = "소개"  # optional column

S_ID, S_DOC, S_OPEN = "일정ID", "DocID_응급실포함", "예약가능여부"
S_YEAR, S_MONTH, S_DAY, S_HOUR, S_MINUTE = "진료년", "진료월", "진료일", "진료시", "진료분"
S_TIME_COLUMNS = (S_YEAR, S_MONTH, S_DAY, S_HOUR, S_MINUTE)
SLOT_COLUMNS = (S_ID, S_DOC, S_OPEN, *S_TIME_COLUMNS)
OPEN, CLOSED = "Y", "N"

P_ID, P_NAME, P_PHONE, P_GENDER = "환자ID", "이름", "전화번호", "성별"
P_BIRTH, P_EMAIL, P_ADDRESS = "생년월일", "이메일", "주소"
PATIENT_COLUMNS = (P_ID, P_NAME, P_PHONE, P_GENDER)  # never select or write 환자PWD

R_ID, R_PATIENT, R_PATIENT_NAME = "예약ID", "환자ID", "환자명"
R_BOOKED_TIME, R_DATE, R_TIME, R_END = "예약시간", "진료일자", "진료시간", "종료시간"
R_DOC, R_KIND, R_STATUS, R_CREATED, R_UPDATED = "DocID", "예약구분", "예약상태", "예약일자", "수정일자"
R_SLOT, R_SYMPTOMS = "일정ID", "증상"  # optional extras (reservation_extras=True)
RESERVATION_COLUMNS = (R_ID, R_PATIENT, R_PATIENT_NAME, R_DATE, R_TIME, R_DOC, R_STATUS)
KIND_OUTPATIENT = "외래 진료"
STATUS_CONFIRMED, STATUS_CANCELLED = "확정", "취소"

BOOK_SLOT_RPC = "book_slot"  # supabase/functions.sql
RPC_REASONS = frozenset({"slot_not_found", "slot_in_past", "slot_taken", "patient_not_found"})
UNIQUE_VIOLATION = "23505"
_SAFE_CODE = re.compile(r"^[A-Z0-9]{3,10}$")
_LIST_SPLIT = re.compile(r"\s*[,;|]\s*")


class SupabaseStorageError(RepositoryError):
    """A failed PostgREST call. ``code`` is the SQLSTATE / PostgREST code when one is known."""

    def __init__(self, action: str, exc: BaseException) -> None:
        raw = getattr(exc, "code", None)
        self.code: str | None = raw if isinstance(raw, str) and _SAFE_CODE.match(raw) else None
        suffix = f" code={self.code}" if self.code else ""
        super().__init__(f"supabase {action} failed ({type(exc).__name__}{suffix})")


class SupabaseRepository:
    def __init__(
        self,
        client: Any,
        *,
        tz: str = "Asia/Seoul",
        clock: Clock | None = None,
        reservation_extras: bool = False,
        use_rpc: bool = False,
        slot_duration_min: int = 30,
        page_size: int = 500,
        max_pages: int = 20,
    ) -> None:
        """``client`` is a ``supabase.Client`` (or anything with the same query-builder surface).

        ``reservation_extras`` also persists ``일정ID`` and ``증상`` in ``예약정보``; enable it only once
        those columns exist (they are not in the v1 schema). ``use_rpc`` books through the
        ``book_slot`` Postgres function from ``supabase/functions.sql`` (one transaction) instead of
        the client-side CAS; the function uses the database clock.
        """
        self._client = client
        self._tz = ZoneInfo(tz)
        self._clock = clock
        self._extras = reservation_extras
        self._use_rpc = use_rpc
        self._duration = slot_duration_min
        self._page_size = max(page_size, 1)
        self._max_pages = max(max_pages, 1)

    @classmethod
    def from_settings(cls, settings: Settings, *, clock: Clock | None = None) -> SupabaseRepository:
        """Build a client from settings, preferring the service-role key (server-side only)."""
        key = _first_secret(settings.supabase_service_role_key, settings.supabase_anon_key)
        if not settings.supabase_url or key is None:
            raise RepositoryError("Supabase backend needs SUPABASE_URL and a service-role or anon key")
        if _first_secret(settings.supabase_service_role_key) is None:
            logger.warning("supabase: anon key in use; RLS may hide rows and block bookings")
        from supabase import ClientOptions, create_client  # lazy: only the supabase backend needs it

        try:
            client = create_client(
                settings.supabase_url,
                key,
                options=ClientOptions(auto_refresh_token=False, persist_session=False),
            )
        except Exception as exc:
            raise RepositoryError(f"supabase client init failed ({type(exc).__name__})") from None
        return cls(client, tz=settings.timezone, clock=clock)

    # --- doctors -------------------------------------------------------------------------
    def list_departments(self) -> list[str]:
        rows = self._run(self._client.table(T_DOCTOR).select(D_ID, D_DEPT).order(D_ID), "list departments")
        rows.sort(key=lambda r: _as_int(r.get(D_ID)) or 0)
        return list(dict.fromkeys(str(r[D_DEPT]).strip() for r in rows if r.get(D_DEPT)))

    def find_doctors(
        self, *, department: str | None = None, doc_ids: Sequence[int] | None = None, name: str | None = None
    ) -> list[Doctor]:
        if doc_ids is not None and not list(doc_ids):
            return []
        query = self._client.table(T_DOCTOR).select("*")  # "*" tolerates the optional columns
        if department is not None:
            query = query.eq(D_DEPT, clean_text(department))
        if doc_ids is not None:
            query = query.in_(D_ID, sorted({int(i) for i in doc_ids}))
        if name is not None:
            query = query.eq(D_NAME, normalize_name(name))
        rows = self._run(query.order(D_ID), "find doctors")
        doctors = [d for d in (_doctor_from_row(r) for r in rows) if d is not None]
        return sorted(doctors, key=lambda d: d.doc_id)

    # --- schedule ------------------------------------------------------------------------
    def upcoming_slots(
        self,
        doc_ids: Sequence[int],
        *,
        after: datetime,
        before: datetime | None = None,
        limit: int = 20,
    ) -> list[Slot]:
        """Open slots of available doctors with ``after <= start < before``, ascending, then limited.

        Future-only whatever ``after`` says: a slot with ``start <= now`` (the ``slot_in_past``
        boundary of ``book_slot``) is never offered.
        """
        ids = sorted({int(i) for i in doc_ids})
        lo = as_aware(after, self._tz).astimezone(self._tz)
        hi = as_aware(before, self._tz).astimezone(self._tz) if before is not None else None
        now = self._now()
        floor = max(lo, now)
        if limit <= 0 or not ids or (hi is not None and hi <= floor):
            return []
        doctors = {d.doc_id: d for d in self.find_doctors(doc_ids=ids) if d.available}
        if not doctors:
            return []

        found: list[Slot] = []
        seen: set[int] = set()  # offset paging repeats a row when a slot reopens between pages
        offset = 0
        for _ in range(self._max_pages):
            query = (
                self._client.table(T_SLOT)
                .select(*SLOT_COLUMNS)
                .in_(S_DOC, sorted(doctors))
                .eq(S_OPEN, OPEN)
                .or_(_on_or_after_day(floor.date()))
            )
            if hi is not None:
                query = query.lte(S_YEAR, hi.year)
            for column in (*S_TIME_COLUMNS, S_DOC, S_ID):  # same total order as the Python sort key
                query = query.order(column)
            rows = self._run(query.range(offset, offset + self._page_size - 1), "list slots")
            if not rows:
                break
            # Advance by what arrived, not by page_size: PostgREST's max-rows setting may cap every
            # page below page_size, so a short page does not mean the data is exhausted.
            offset += len(rows)
            last_start: datetime | None = None
            for row in rows:
                slot = self._slot_from_row(row, doctors)
                if slot is None:
                    continue
                last_start = slot.start
                if slot.slot_id in seen:
                    continue
                seen.add(slot.slot_id)
                if lo <= slot.start and now < slot.start and (hi is None or slot.start < hi):
                    found.append(slot)
            # Rows arrive in ascending order, so later pages can only hold later slots.
            if len(found) >= limit:
                break
            if hi is not None and last_start is not None and last_start >= hi:
                break
        else:
            logger.warning("supabase: slot listing stopped after %s pages", self._max_pages)
        found.sort(key=_slot_order)
        return found[:limit]

    def get_slot(self, slot_id: int) -> Slot | None:
        """The slot while ``upcoming_slots`` could still offer it: open, doctor available, not started."""
        row = self._slot_row(slot_id)
        if row is None or row.get(S_OPEN) != OPEN:
            return None
        doc_id = _as_int(row.get(S_DOC))
        slot = self._slot_from_row(row, self._available_doctors(doc_id))
        return slot if slot is not None and self._now() < slot.start else None

    # --- patients ------------------------------------------------------------------------
    def find_patient(self, name: str, phone: str) -> Patient | None:
        """Name is matched in SQL, phone digits in Python, so legacy rows stored as ``01012345678``
        or ``010-1234-5678`` both match. Rows of same-name patients never leave this method."""
        clean_name, clean_phone = normalize_name(name), normalize_phone(phone)
        if not clean_name or clean_phone is None:
            return None
        rows = self._run(
            self._client.table(T_PATIENT).select(*PATIENT_COLUMNS).eq(P_NAME, clean_name).order(P_ID),
            "find patient",
        )
        wanted = phone_digits(clean_phone)
        for row in rows:
            if phone_digits(str(row.get(P_PHONE) or "")) == wanted:
                return _patient_from_row(row)
        return None

    def create_patient(self, name: str, phone: str, gender: str | None = None) -> Patient:
        """Idempotent for the same name + phone. Never writes ``환자PWD``."""
        clean_name, clean_phone = normalize_name(name), normalize_phone(phone)
        if not clean_name or clean_phone is None:
            raise ValueError("a patient needs a non-empty name and a valid phone number")
        existing = self.find_patient(clean_name, clean_phone)
        if existing is not None:
            return existing
        row = {
            P_NAME: clean_name,
            P_PHONE: clean_phone,
            P_GENDER: gender or None,
            # Same shape v1 inserted, minus the plaintext password.
            P_BIRTH: None,
            P_EMAIL: "",
            P_ADDRESS: "",
        }
        try:
            inserted = self._run(self._client.table(T_PATIENT).insert(row), "create patient")
        except SupabaseStorageError as exc:
            if exc.code != UNIQUE_VIOLATION:
                raise
            inserted = []  # a concurrent request created the same patient first
        # Re-read instead of trusting our own row: without the (이름, 전화번호) unique index two
        # concurrent first visits can both insert, and every caller must converge on one record
        # (find_patient picks the lowest 환자ID) or later lookups miss their reservations.
        try:
            canonical = self.find_patient(clean_name, clean_phone)
        except RepositoryError:
            if not inserted:
                raise
            canonical = None
        if canonical is not None:
            return canonical
        if inserted:
            return _patient_from_row(inserted[0])
        raise RepositoryError("supabase create patient returned no row")

    # --- reservations --------------------------------------------------------------------
    def book_slot(
        self, *, slot_id: int, patient: Patient, symptoms: Sequence[str], now: datetime
    ) -> BookingResult:
        """Never raises for storage problems: they come back as ``reason="storage_error"``."""
        moment = as_aware(now, self._tz).astimezone(self._tz)
        try:
            if self._use_rpc:
                return self._book_via_rpc(slot_id, patient, symptoms)
            return self._book_with_cas(slot_id, patient, clean_symptoms(symptoms), moment)
        except RepositoryError as exc:
            logger.error("supabase: booking failed slot_id=%s (%s)", slot_id, exc)
            return BookingResult(ok=False, reason="storage_error")

    def list_reservations(self, patient_id: int, *, active_only: bool = True) -> list[Reservation]:
        """Newest (latest start) first. ``active_only`` keeps status ``확정``; time filtering is the caller's job."""
        query = (
            self._client.table(T_RESERVATION).select(*self._reservation_columns()).eq(R_PATIENT, patient_id)
        )
        if active_only:
            query = query.eq(R_STATUS, STATUS_CONFIRMED)
        rows = self._run(query.order(R_DATE, desc=True).order(R_TIME, desc=True), "list reservations")
        doctors = {d.doc_id: d for d in self._doctors_for_rows(rows)}
        found = [r for r in (self._reservation_from_row(row, doctors) for row in rows) if r is not None]
        return sorted(found, key=lambda r: (r.start, r.reservation_id), reverse=True)

    def cancel_reservation(self, reservation_id: int, *, patient_id: int) -> bool:
        """True only when this call cancelled an active reservation owned by ``patient_id``.

        The matching ``가용일정`` row (DocID + date + time) is reopened only if the visit has not
        started and no other active reservation still holds that time.
        """
        rows = self._run(
            self._client.table(T_RESERVATION)
            .select(*self._reservation_columns())
            .eq(R_ID, reservation_id)
            .eq(R_PATIENT, patient_id)
            .limit(1),
            "read reservation",
        )
        if not rows or rows[0].get(R_STATUS) != STATUS_CONFIRMED:
            return False
        row = rows[0]
        now = self._now()
        updated = self._run(
            self._client.table(T_RESERVATION)
            .update({R_STATUS: STATUS_CANCELLED, R_UPDATED: now.date().isoformat()})
            .eq(R_ID, reservation_id)
            .eq(R_PATIENT, patient_id)
            .eq(R_STATUS, STATUS_CONFIRMED),
            "cancel reservation",
        )
        if len(updated) != 1:
            return False  # cancelled concurrently
        start = self._reservation_start(row)
        if start is not None and start > now:
            try:
                self._release_reservation_slot(row, start)
            except RepositoryError as exc:
                logger.warning(
                    "supabase: reservation %s cancelled but slot not reopened (%s)", reservation_id, exc
                )
        logger.info("reservation cancelled reservation_id=%s", reservation_id)
        return True

    # --- booking internals ---------------------------------------------------------------
    def _book_with_cas(
        self, slot_id: int, patient: Patient, symptoms: list[str], moment: datetime
    ) -> BookingResult:
        row = self._slot_row(slot_id)
        doc_id = _as_int(row.get(S_DOC)) if row else None
        doctors = self._available_doctors(doc_id)
        slot = self._slot_from_row(row, doctors) if row else None
        if row is None or slot is None:
            return BookingResult(ok=False, reason="slot_not_found")
        if slot.start <= moment:
            return BookingResult(ok=False, reason="slot_in_past")
        if row.get(S_OPEN) != OPEN:
            return BookingResult(ok=False, reason="slot_taken")
        patient_rows = self._run(
            self._client.table(T_PATIENT).select(*PATIENT_COLUMNS).eq(P_ID, patient.patient_id).limit(1),
            "read patient",
        )
        if not patient_rows:
            return BookingResult(ok=False, reason="patient_not_found")
        stored = _patient_from_row(patient_rows[0])

        locked = self._run(
            self._client.table(T_SLOT).update({S_OPEN: CLOSED}).eq(S_ID, slot_id).eq(S_OPEN, OPEN),
            "lock slot",
        )
        if not locked:
            return BookingResult(ok=False, reason="slot_taken")
        if len(locked) > 1:  # 일정ID is not unique: never keep a lock we do not understand
            self._release_slot(slot_id)
            logger.error("supabase: CAS touched %s rows for slot_id=%s", len(locked), slot_id)
            return BookingResult(ok=False, reason="storage_error")

        payload = self._reservation_payload(slot, stored, symptoms, moment)
        inserted: list[dict[str, Any]] = []
        try:
            inserted = self._run(self._client.table(T_RESERVATION).insert(payload), "insert reservation")
        except SupabaseStorageError as exc:
            if exc.code == UNIQUE_VIOLATION:
                # An active reservation already holds this time: the slot must stay closed.
                logger.warning("supabase: slot_id=%s was open but already reserved; kept closed", slot_id)
                return BookingResult(ok=False, reason="slot_taken")
            logger.warning("supabase: reservation insert failed for slot_id=%s (%s)", slot_id, exc)
        doctor_map = {slot.doc_id: doctors[slot.doc_id]}
        reservation = self._reservation_from_row(inserted[0], doctor_map) if inserted else None
        if reservation is None:
            try:  # did an insert that reported failure land anyway? (lost response)
                reservation = self._find_booked(slot, stored.patient_id, doctor_map)
            except RepositoryError:
                # Unknown outcome: keep the slot closed. Losing one slot beats a double booking.
                logger.error("supabase: booking outcome unknown for slot_id=%s; slot kept closed", slot_id)
                return BookingResult(ok=False, reason="storage_error")
        if reservation is not None:
            return BookingResult(ok=True, reservation=_with_booking(reservation, slot.slot_id, symptoms))

        if not self._release_slot(slot_id):
            logger.error("supabase: lock revert NOT verified for slot_id=%s; manual check needed", slot_id)
        return BookingResult(ok=False, reason="storage_error")

    def _book_via_rpc(self, slot_id: int, patient: Patient, symptoms: Sequence[str]) -> BookingResult:
        cleaned = clean_symptoms(symptoms)
        params = {
            "p_slot_id": slot_id,
            "p_patient_id": patient.patient_id,
            "p_symptoms": ", ".join(cleaned) or None,
        }
        rows = self._run(self._client.rpc(BOOK_SLOT_RPC, params), "book_slot rpc")
        result = rows[0] if rows else {}
        if not result.get("ok"):
            reason = result.get("reason")
            if reason not in RPC_REASONS:  # only the documented reason codes reach the graph
                raise RepositoryError("book_slot rpc returned an unexpected result")
            return BookingResult(ok=False, reason=str(reason))
        row = result.get("reservation") or {}
        doctors = {d.doc_id: d for d in self._doctors_for_rows([row])}
        reservation = self._reservation_from_row(row, doctors)
        if reservation is None:
            raise RepositoryError("book_slot rpc returned an unreadable reservation")
        return BookingResult(ok=True, reservation=_with_booking(reservation, slot_id, cleaned))

    def _reservation_payload(
        self, slot: Slot, patient: Patient, symptoms: list[str], moment: datetime
    ) -> dict[str, Any]:
        begins = slot.start.astimezone(self._tz)
        payload: dict[str, Any] = {
            R_PATIENT: patient.patient_id,
            R_PATIENT_NAME: patient.name,
            R_BOOKED_TIME: f"{moment:%H:%M}",  # when the booking was made, paired with 예약일자
            R_DATE: begins.date().isoformat(),
            R_TIME: f"{begins:%H:%M}",
            R_END: f"{begins + timedelta(minutes=slot.duration_min):%H:%M}",
            R_DOC: slot.doc_id,
            R_KIND: KIND_OUTPATIENT,
            R_STATUS: STATUS_CONFIRMED,
            R_CREATED: moment.date().isoformat(),
            R_UPDATED: moment.date().isoformat(),
        }
        if self._extras:
            payload[R_SLOT] = slot.slot_id
            payload[R_SYMPTOMS] = ", ".join(symptoms) or None
        return payload

    def _find_booked(self, slot: Slot, patient_id: int, doctors: dict[int, Doctor]) -> Reservation | None:
        """This patient's active reservation at the slot's time, if any (raises on storage errors)."""
        rows = self._active_reservations_at(slot.doc_id, slot.start, patient_id=patient_id)
        found = [r for r in (self._reservation_from_row(row, doctors) for row in rows) if r is not None]
        return min(found, key=lambda r: r.reservation_id) if found else None

    def _release_slot(self, slot_id: int) -> bool:
        """Reopen a slot this process locked, then read it back; True only if verified open."""
        with contextlib.suppress(RepositoryError):  # the read-back below decides
            self._run(
                self._client.table(T_SLOT).update({S_OPEN: OPEN}).eq(S_ID, slot_id).eq(S_OPEN, CLOSED),
                "revert slot lock",
            )
        try:
            row = self._slot_row(slot_id)
        except RepositoryError:
            return False
        return row is not None and row.get(S_OPEN) == OPEN

    def _release_reservation_slot(self, row: dict[str, Any], start: datetime) -> None:
        doc_id = _as_int(row.get(R_DOC))
        if doc_id is None:
            return
        if self._active_reservations_at(doc_id, start):
            logger.warning("supabase: another active reservation holds the time; slot left closed")
            return
        query = self._client.table(T_SLOT).update({S_OPEN: OPEN}).eq(S_DOC, doc_id)
        for column, value in zip(S_TIME_COLUMNS, _time_parts(start), strict=True):
            query = query.eq(column, value)
        released = self._run(query.eq(S_OPEN, CLOSED), "reopen slot")
        if not released:
            logger.warning(
                "supabase: no closed 가용일정 row matched a cancelled reservation (doc_id=%s)", doc_id
            )

    def _active_reservations_at(
        self, doc_id: int, start: datetime, *, patient_id: int | None = None
    ) -> list[dict[str, Any]]:
        begins = start.astimezone(self._tz)
        query = (
            self._client.table(T_RESERVATION)
            .select(*self._reservation_columns())
            .eq(R_DOC, doc_id)
            .eq(R_DATE, begins.date().isoformat())
            .eq(R_STATUS, STATUS_CONFIRMED)
        )
        if patient_id is not None:
            query = query.eq(R_PATIENT, patient_id)
        rows = self._run(query, "read reservations at slot")
        # 진료시간 may come back as "HH:MM" (text) or "HH:MM:SS" (time): compare parsed values.
        return [r for r in rows if self._reservation_start(r) == begins]

    # --- row mapping -----------------------------------------------------------------------
    def _run(self, builder: Any, action: str) -> list[dict[str, Any]]:
        try:
            response = builder.execute()
        except Exception as exc:
            raise SupabaseStorageError(action, exc) from None
        data = getattr(response, "data", None)
        if data is None:
            return []
        if isinstance(data, dict):
            return [data]
        return [dict(r) for r in data]

    def _now(self) -> datetime:
        return self._clock.now().astimezone(self._tz) if self._clock else datetime.now(self._tz)

    def _available_doctors(self, doc_id: int | None) -> dict[int, Doctor]:
        if doc_id is None:
            return {}
        return {d.doc_id: d for d in self.find_doctors(doc_ids=[doc_id]) if d.available}

    def _slot_row(self, slot_id: int) -> dict[str, Any] | None:
        rows = self._run(
            self._client.table(T_SLOT).select(*SLOT_COLUMNS).eq(S_ID, slot_id).limit(1), "read slot"
        )
        return rows[0] if rows else None

    def _slot_from_row(self, row: dict[str, Any], doctors: dict[int, Doctor]) -> Slot | None:
        try:
            slot_id, doc_id = int(row[S_ID]), int(row[S_DOC])
            y, mo, d, h, mi = (int(row[c]) for c in S_TIME_COLUMNS)
            begins = datetime(y, mo, d, h, mi, tzinfo=self._tz)
        except (KeyError, TypeError, ValueError):
            logger.warning("supabase: skipping malformed 가용일정 row")
            return None
        doctor = doctors.get(doc_id)
        if doctor is None:
            return None
        return Slot(
            slot_id=slot_id,
            doc_id=doc_id,
            doctor_name=doctor.name,
            department=doctor.department,
            start=begins,
            duration_min=self._duration,
        )

    def _reservation_columns(self) -> tuple[str, ...]:
        return (*RESERVATION_COLUMNS, R_SLOT, R_SYMPTOMS) if self._extras else RESERVATION_COLUMNS

    def _reservation_start(self, row: dict[str, Any]) -> datetime | None:
        try:
            day = date.fromisoformat(str(row[R_DATE])[:10])
            hh, mm = str(row[R_TIME]).split(":")[:2]
            return datetime(day.year, day.month, day.day, int(hh), int(mm), tzinfo=self._tz)
        except (KeyError, TypeError, ValueError):
            return None

    def _reservation_from_row(self, row: dict[str, Any], doctors: dict[int, Doctor]) -> Reservation | None:
        start = self._reservation_start(row)
        status = row.get(R_STATUS)
        rid, pid, doc_id = _as_int(row.get(R_ID)), _as_int(row.get(R_PATIENT)), _as_int(row.get(R_DOC))
        if start is None or rid is None or pid is None or doc_id is None:
            logger.warning("supabase: skipping malformed 예약정보 row")
            return None
        if status not in (STATUS_CONFIRMED, STATUS_CANCELLED):
            logger.warning("supabase: skipping 예약정보 row with unsupported status")
            return None
        doctor = doctors.get(doc_id)
        return Reservation(
            reservation_id=rid,
            patient_id=pid,
            patient_name=str(row.get(R_PATIENT_NAME) or ""),
            doc_id=doc_id,
            doctor_name=doctor.name if doctor else None,
            department=doctor.department if doctor else None,
            start=start,
            status=status,
            slot_id=_as_int(row.get(R_SLOT)) if self._extras else None,
            symptoms=_split_list(row.get(R_SYMPTOMS)) if self._extras else [],
        )

    def _doctors_for_rows(self, rows: Iterable[dict[str, Any]]) -> list[Doctor]:
        ids = {i for i in (_as_int(r.get(R_DOC)) for r in rows) if i is not None}
        return self.find_doctors(doc_ids=sorted(ids)) if ids else []


# --- pure helpers ---------------------------------------------------------------------------
def _first_secret(*secrets: Any) -> str | None:
    for s in secrets:
        value = s.get_secret_value().strip() if s is not None else ""
        if value:
            return value
    return None


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _split_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return [str(v).strip() for v in value if str(v).strip()]
    return [p for p in _LIST_SPLIT.split(str(value).strip()) if p]


def _parse_flag(value: Any, *, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().upper() in {"Y", "YES", "TRUE", "1"}


def _doctor_from_row(row: dict[str, Any]) -> Doctor | None:
    doc_id = _as_int(row.get(D_ID))
    name, dept = str(row.get(D_NAME) or "").strip(), str(row.get(D_DEPT) or "").strip()
    if doc_id is None or not name or not dept:
        logger.warning("supabase: skipping malformed 의사 row")
        return None
    return Doctor(
        doc_id=doc_id,
        name=name,
        department=dept,
        title=(str(row[D_TITLE]).strip() or None) if row.get(D_TITLE) else None,
        specialties=_split_list(row.get(D_SPECIALTIES)),
        profile=str(row.get(D_PROFILE) or "").strip(),
        available=_parse_flag(row.get(D_AVAILABLE), default=True),
    )


def _patient_from_row(row: dict[str, Any]) -> Patient:
    raw_phone = str(row.get(P_PHONE) or "")
    return Patient(
        patient_id=int(row[P_ID]),
        name=normalize_name(str(row.get(P_NAME) or "")),
        phone=normalize_phone(raw_phone) or raw_phone,
        gender=row.get(P_GENDER) or None,
    )


def _with_booking(reservation: Reservation, slot_id: int, symptoms: list[str]) -> Reservation:
    """The booking call knows the slot and symptoms even when the schema cannot store them."""
    return reservation.model_copy(update={"slot_id": slot_id, "symptoms": list(symptoms)})


def _slot_order(slot: Slot) -> tuple[datetime, int, int]:
    return slot.start, slot.doc_id, slot.slot_id


def _time_parts(moment: datetime) -> tuple[int, int, int, int, int]:
    return moment.year, moment.month, moment.day, moment.hour, moment.minute


def _on_or_after_day(day: date) -> str:
    """PostgREST ``or`` filter for (진료년, 진료월, 진료일) >= ``day`` (no timestamp column exists)."""
    y, m, d = day.year, day.month, day.day
    return (
        f"{S_YEAR}.gt.{y},"
        f"and({S_YEAR}.eq.{y},{S_MONTH}.gt.{m}),"
        f"and({S_YEAR}.eq.{y},{S_MONTH}.eq.{m},{S_DAY}.gte.{d})"
    )

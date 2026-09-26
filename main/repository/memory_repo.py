"""In-memory ``HospitalRepository``: the offline demo backend and the reference implementation.

It powers ``DATA_BACKEND=memory``, the offline tests and the evaluation, so it must follow the
port's semantics exactly (the same contract test suite runs against the Supabase backend):
identity = name + phone, open future slots in ascending order, compare-and-set booking.

All state sits behind one ``threading.Lock``; models are copied in and out so callers can never
mutate repository state by accident.
"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from collections.abc import Iterable, Sequence
from datetime import datetime
from itertools import count
from zoneinfo import ZoneInfo

import yaml

from main.clock import Clock, SystemClock
from main.config import Settings
from main.repository.models import BookingResult, Doctor, Patient, Reservation, Slot
from main.repository.seed import (
    DEFAULT_CLOSED_WEEKDAYS,
    SampleDoctor,
    closed_weekdays_from_labels,
    generate_slots,
    load_sample_doctors,
    prebooked_slot_ids,
)

logger = logging.getLogger(__name__)

_NON_DIGITS = re.compile(r"\D+")


# --- identity helpers (shared with supabase_repo) -------------------------------------------
def phone_digits(phone: str | None) -> str:
    """Digits only, with a Korean country code folded back to the local form.

    ``+82 10-...`` and the common ``+82 010-...`` both become ``010...`` (no local number starts with 82).
    """
    digits = _NON_DIGITS.sub("", phone or "")
    if digits.startswith("820") and len(digits) in (11, 12, 13):
        digits = digits[2:]
    elif digits.startswith("82") and len(digits) in (10, 11, 12):
        digits = "0" + digits[2:]
    return digits


def normalize_phone(phone: str | None) -> str | None:
    """``"01012345678"`` / ``"010 1234 5678"`` / ``"+82-10-1234-5678"`` -> ``"010-1234-5678"``.

    Returns ``None`` for anything that is not a plausible Korean number (9-11 digits, leading 0).
    """
    d = phone_digits(phone)
    if d.startswith("02") and len(d) in (9, 10):  # Seoul landline: 02-XXX-XXXX / 02-XXXX-XXXX
        return f"{d[:2]}-{d[2:-4]}-{d[-4:]}"
    if d.startswith("0") and not d.startswith("02") and len(d) in (10, 11):
        return f"{d[:3]}-{d[3:-4]}-{d[-4:]}"
    return None


def clean_text(value: str | None) -> str:
    """NFC-normalise, strip and collapse inner whitespace.

    NFC matters for Korean: macOS and some IMEs send Hangul decomposed into jamo (NFD), which looks
    identical on screen but never compares equal to the composed syllables stored in the database.
    """
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def normalize_name(name: str | None) -> str:
    """:func:`clean_text`; otherwise the name must match exactly."""
    return clean_text(name)


def clean_symptoms(symptoms: Sequence[str] | str | None) -> list[str]:
    """Trimmed, de-duplicated symptom phrases. A bare string is one phrase (v1 split it per character)."""
    items = [symptoms] if isinstance(symptoms, str) else list(symptoms or ())
    out: list[str] = []
    for s in items:
        text = clean_text(str(s))
        if text and text not in out:
            out.append(text)
    return out


def as_aware(moment: datetime, tz: ZoneInfo) -> datetime:
    """Naive datetimes are interpreted in the hospital timezone, never as UTC."""
    return moment if moment.tzinfo else moment.replace(tzinfo=tz)


class InMemoryRepository:
    def __init__(
        self,
        doctors: Iterable[Doctor | SampleDoctor],
        slots: Iterable[Slot],
        *,
        patients: Iterable[Patient] = (),
        taken_slot_ids: Iterable[int] = (),
        clock: Clock | None = None,
        tz: str = "Asia/Seoul",
    ) -> None:
        self._clock: Clock = clock or SystemClock(tz)
        self._tz = self._clock.tz
        self._lock = threading.Lock()

        self._doctors: dict[int, Doctor] = {}
        for d in doctors:
            doc = d.to_doctor() if isinstance(d, SampleDoctor) else d.model_copy(deep=True)
            if doc.doc_id in self._doctors:
                raise ValueError(f"duplicate doc_id {doc.doc_id}")
            self._doctors[doc.doc_id] = doc

        self._slots: dict[int, Slot] = {}
        for s in slots:
            if s.slot_id in self._slots:
                raise ValueError(f"duplicate slot_id {s.slot_id}")
            if s.doc_id not in self._doctors:
                raise ValueError(f"slot {s.slot_id} references unknown doc_id {s.doc_id}")
            self._slots[s.slot_id] = s.model_copy(update={"start": as_aware(s.start, self._tz)})
        self._taken: set[int] = {sid for sid in taken_slot_ids if sid in self._slots}

        self._patients: dict[int, Patient] = {}
        self._patient_index: dict[tuple[str, str], int] = {}
        for p in patients:
            self._add_patient(p.model_copy())
        self._patient_ids = count(max(self._patients, default=0) + 1)

        self._reservations: dict[int, Reservation] = {}
        self._reservation_ids = count(1)

    @classmethod
    def from_sample(cls, settings: Settings, clock: Clock) -> InMemoryRepository:
        """The fictional sample hospital with ``slot_horizon_days`` of slots starting today (~20% pre-booked)."""
        doctors = load_sample_doctors(settings.sample_data_dir)
        slots = generate_slots(
            doctors,
            start=clock.today(),
            days=settings.slot_horizon_days,
            tz=clock.tz,
            closed_weekdays=_closed_weekdays(settings),
        )
        return cls(doctors, slots, taken_slot_ids=prebooked_slot_ids(slots), clock=clock)

    # --- doctors -------------------------------------------------------------------------
    def list_departments(self) -> list[str]:
        """Departments in order of first appearance by ``doc_id`` (stable across calls and backends)."""
        with self._lock:
            ordered = sorted(self._doctors.values(), key=lambda d: d.doc_id)
        return list(dict.fromkeys(d.department for d in ordered))

    def find_doctors(
        self, *, department: str | None = None, doc_ids: Sequence[int] | None = None, name: str | None = None
    ) -> list[Doctor]:
        wanted_ids = set(doc_ids) if doc_ids is not None else None
        wanted_name = normalize_name(name) if name is not None else None
        wanted_dept = clean_text(department) if department is not None else None
        with self._lock:
            found = [
                d.model_copy(deep=True)
                for d in self._doctors.values()
                if (wanted_ids is None or d.doc_id in wanted_ids)
                and (wanted_dept is None or clean_text(d.department) == wanted_dept)
                and (wanted_name is None or normalize_name(d.name) == wanted_name)
            ]
        return sorted(found, key=lambda d: d.doc_id)

    # --- schedule ------------------------------------------------------------------------
    def upcoming_slots(
        self,
        doc_ids: Sequence[int],
        *,
        after: datetime,
        before: datetime | None = None,
        limit: int = 20,
    ) -> list[Slot]:
        """Open slots of available doctors with ``after <= start < before``: sorted first, then limited.

        Future-only whatever ``after`` says: a slot that has started (``start <= clock.now()``, the
        same boundary ``book_slot`` rejects as ``slot_in_past``) is never offered.
        """
        if limit <= 0:
            return []
        lo = as_aware(after, self._tz)
        hi = as_aware(before, self._tz) if before is not None else None
        now = self._clock.now()
        ids = set(doc_ids)
        with self._lock:
            matches = [
                s
                for s in self._slots.values()
                if s.doc_id in ids
                and s.slot_id not in self._taken
                and self._doctors[s.doc_id].available
                and lo <= s.start
                and now < s.start
                and (hi is None or s.start < hi)
            ]
        matches.sort(key=lambda s: (s.start, s.doc_id, s.slot_id))
        return [s.model_copy() for s in matches[:limit]]

    def get_slot(self, slot_id: int) -> Slot | None:
        """The slot while ``upcoming_slots`` could still offer it: open, doctor available, not started."""
        now = self._clock.now()
        with self._lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot_id in self._taken or not self._doctors[slot.doc_id].available:
                return None
            return slot.model_copy() if now < slot.start else None

    # --- patients ------------------------------------------------------------------------
    def find_patient(self, name: str, phone: str) -> Patient | None:
        key = _identity_key(name, phone)
        if key is None:
            return None
        with self._lock:
            pid = self._patient_index.get(key)
            return self._patients[pid].model_copy() if pid is not None else None

    def create_patient(self, name: str, phone: str, gender: str | None = None) -> Patient:
        """Idempotent for the same name + phone: the existing record is returned unchanged."""
        clean_name, clean_phone = normalize_name(name), normalize_phone(phone)
        if not clean_name or clean_phone is None:
            raise ValueError("a patient needs a non-empty name and a valid phone number")
        with self._lock:
            existing = self._patient_index.get((clean_name, phone_digits(clean_phone)))
            if existing is not None:
                return self._patients[existing].model_copy()
            patient = Patient(
                patient_id=next(self._patient_ids), name=clean_name, phone=clean_phone, gender=gender or None
            )
            self._add_patient(patient)
            return patient.model_copy()

    # --- reservations --------------------------------------------------------------------
    def book_slot(
        self, *, slot_id: int, patient: Patient, symptoms: Sequence[str], now: datetime
    ) -> BookingResult:
        """Check-and-take under the lock, so two concurrent bookings of one slot cannot both win."""
        moment = as_aware(now, self._tz)
        with self._lock:
            slot = self._slots.get(slot_id)
            if slot is None or not self._doctors[slot.doc_id].available:  # no longer offered
                return BookingResult(ok=False, reason="slot_not_found")
            if slot.start <= moment:
                return BookingResult(ok=False, reason="slot_in_past")
            if slot_id in self._taken:
                return BookingResult(ok=False, reason="slot_taken")
            stored = self._patients.get(patient.patient_id)
            if stored is None:
                return BookingResult(ok=False, reason="patient_not_found")
            self._taken.add(slot_id)
            reservation = Reservation(
                reservation_id=next(self._reservation_ids),
                patient_id=stored.patient_id,
                patient_name=stored.name,  # the stored record is the source of truth
                doc_id=slot.doc_id,
                doctor_name=slot.doctor_name,
                department=slot.department,
                start=slot.start,
                status="확정",
                slot_id=slot.slot_id,
                symptoms=clean_symptoms(symptoms),
            )
            self._reservations[reservation.reservation_id] = reservation
        logger.info("booking ok slot_id=%s reservation_id=%s", slot_id, reservation.reservation_id)
        return BookingResult(ok=True, reservation=reservation.model_copy(deep=True))

    def list_reservations(self, patient_id: int, *, active_only: bool = True) -> list[Reservation]:
        """Newest (latest start) first. ``active_only`` keeps status ``확정``; time filtering is the caller's job."""
        with self._lock:
            rows = [
                r.model_copy(deep=True)
                for r in self._reservations.values()
                if r.patient_id == patient_id and (not active_only or r.status == "확정")
            ]
        return sorted(rows, key=lambda r: (r.start, r.reservation_id), reverse=True)

    def cancel_reservation(self, reservation_id: int, *, patient_id: int) -> bool:
        """True only when this call cancelled an active reservation owned by ``patient_id``.

        The slot is reopened only if it has not started yet, so a past slot never becomes bookable.
        """
        now = self._clock.now()
        with self._lock:
            res = self._reservations.get(reservation_id)
            if res is None or res.patient_id != patient_id or res.status != "확정":
                return False
            self._reservations[reservation_id] = res.model_copy(update={"status": "취소"})
            if res.slot_id is not None and res.slot_id in self._slots and res.start > now:
                self._taken.discard(res.slot_id)
        logger.info("reservation cancelled reservation_id=%s", reservation_id)
        return True

    # --- internals -----------------------------------------------------------------------
    def _add_patient(self, patient: Patient) -> None:
        key = _identity_key(patient.name, patient.phone)
        if key is None:
            raise ValueError(f"patient {patient.patient_id} has an invalid name or phone")
        if patient.patient_id in self._patients or key in self._patient_index:
            raise ValueError(f"duplicate patient {patient.patient_id}")
        self._patients[patient.patient_id] = patient
        self._patient_index[key] = patient.patient_id


def _identity_key(name: str, phone: str) -> tuple[str, str] | None:
    clean_name, clean_phone = normalize_name(name), normalize_phone(phone)
    if not clean_name or clean_phone is None:
        return None
    return clean_name, phone_digits(clean_phone)


def _closed_weekdays(settings: Settings) -> tuple[int, ...]:
    """Closed weekdays from ``config/hospital.yaml`` (data-driven); Monday if the file cannot be read."""
    try:
        return closed_weekdays_from_labels(settings.hospital().closed_days)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.warning("hospital config unreadable (%s); assuming Monday closure", type(exc).__name__)
        return DEFAULT_CLOSED_WEEKDAYS

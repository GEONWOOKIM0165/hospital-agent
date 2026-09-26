"""Repository port for the hospital database.

Design rules
- Identity is checked with *name and phone together*; a phone number alone never reveals a record.
- Slots are always future-only and returned in chronological order.
- ``book_slot`` is atomic: a compare-and-set lock on the slot, then the reservation insert,
  with a verified compensation if the insert fails. Two concurrent bookings of the same
  slot can never both succeed.
- Nothing here is exposed to the LLM as a tool; writes happen only in deterministic graph
  nodes after the user explicitly confirmed.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

from main.repository.models import BookingResult, Doctor, Patient, Reservation, Slot


class RepositoryError(RuntimeError):
    """Storage failure (network, permissions, schema mismatch). Message is safe to log, not to show."""


class HospitalRepository(Protocol):
    # --- doctors ---------------------------------------------------------------------
    def list_departments(self) -> list[str]: ...

    def find_doctors(
        self, *, department: str | None = None, doc_ids: Sequence[int] | None = None, name: str | None = None
    ) -> list[Doctor]: ...

    # --- schedule --------------------------------------------------------------------
    def upcoming_slots(
        self,
        doc_ids: Sequence[int],
        *,
        after: datetime,
        before: datetime | None = None,
        limit: int = 20,
    ) -> list[Slot]:
        """Open slots with ``after <= start < before``, ascending by start time."""
        ...

    def get_slot(self, slot_id: int) -> Slot | None: ...

    # --- patients --------------------------------------------------------------------
    def find_patient(self, name: str, phone: str) -> Patient | None:
        """Exact match on both name and normalised phone."""
        ...

    def create_patient(self, name: str, phone: str, gender: str | None = None) -> Patient: ...

    # --- reservations ----------------------------------------------------------------
    def book_slot(
        self, *, slot_id: int, patient: Patient, symptoms: Sequence[str], now: datetime
    ) -> BookingResult: ...

    def list_reservations(self, patient_id: int, *, active_only: bool = True) -> list[Reservation]:
        """Newest first."""
        ...

    def cancel_reservation(self, reservation_id: int, *, patient_id: int) -> bool:
        """Mark as cancelled and release the slot. Only the owning patient may cancel."""
        ...

"""Typed domain models for the hospital database.

The production database (Supabase/Postgres) uses Korean table and column names
(환자정보, 의사, 가용일정, 예약정보). Those names are mapped to these models in exactly one
place (``supabase_repo.py``); the rest of the application only sees these types.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

WEEKDAYS_KO = ("월", "화", "수", "목", "금", "토", "일")

ReservationStatus = Literal["확정", "취소"]


class Doctor(BaseModel):
    doc_id: int
    name: str
    department: str
    title: str | None = None
    specialties: list[str] = Field(default_factory=list)
    profile: str = ""  # free-text introduction (what they treat); used as retrieval evidence
    available: bool = True


class Slot(BaseModel):
    slot_id: int
    doc_id: int
    doctor_name: str
    department: str
    start: datetime  # timezone-aware (Asia/Seoul)
    duration_min: int = 30

    @property
    def date_str(self) -> str:
        return self.start.strftime("%Y-%m-%d")

    @property
    def time_str(self) -> str:
        return self.start.strftime("%H:%M")

    @property
    def label(self) -> str:
        """Human-friendly Korean label, e.g. ``10월 1일(수) 09:30``."""
        s = self.start
        return f"{s.month}월 {s.day}일({WEEKDAYS_KO[s.weekday()]}) {s:%H:%M}"


class Patient(BaseModel):
    patient_id: int
    name: str
    phone: str  # normalised "010-1234-5678"
    gender: str | None = None


class Reservation(BaseModel):
    reservation_id: int
    patient_id: int
    patient_name: str
    doc_id: int
    doctor_name: str | None = None
    department: str | None = None
    start: datetime
    status: ReservationStatus = "확정"
    slot_id: int | None = None
    symptoms: list[str] = Field(default_factory=list)


class BookingResult(BaseModel):
    ok: bool
    reservation: Reservation | None = None
    # slot_taken | slot_in_past | slot_not_found | patient_not_found | storage_error
    reason: str | None = None

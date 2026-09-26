"""Schemas for everything the language model is asked to produce.

All schemas are used with OpenAI strict structured outputs, so every field is *required*
(optional values are expressed as ``X | None`` without a default) and no free-form dicts
are allowed. The model never writes internal state directly: graph nodes copy the
validated fields they trust into state (no mass assignment).
"""

from __future__ import annotations

from datetime import date, time
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "reservation", "symptom_doctor", "hospital_info", "greeting", "general", "emergency", "crisis"
]
ReservationAction = Literal["create", "check", "cancel", "change", "rebook", "none"]
InfoTopic = Literal["hours", "closed_days", "location", "contact", "other"]
TimeBand = Literal["morning", "afternoon", "evening", "any"]


class RouteDecision(BaseModel):
    """Manager (router) output for one user message."""

    intent: Intent = Field(
        description=(
            "reservation: book/check/cancel/change an appointment or provide booking details "
            "(name, phone, a numbered choice, a date). symptom_doctor: describes symptoms or asks "
            "which department/doctor fits, without asking to book yet. hospital_info: hours, closed "
            "days, location, contact, tests/imaging, documents, insurance, parking and other hospital services. "
            "greeting: hello/thanks/bye only. emergency: a life-threatening medical situation happening now. "
            "crisis: suicidal thoughts, plans or self-harm. general: anything else (incl. animals' health)."
        )
    )
    action: ReservationAction = Field(description="Only for intent=reservation; otherwise 'none'.")
    symptoms: list[str] = Field(description="Short symptom phrases in Korean exactly as meant by the user.")
    info_topic: InfoTopic | None = Field(description="Only for intent=hospital_info.")
    continues_current_step: bool = Field(
        description="True if the message answers the question the assistant just asked in an ongoing reservation."
    )
    confidence: float = Field(ge=0, le=1)


class PatientSlots(BaseModel):
    """Booking details found in one user message. Null when not stated in *this* message."""

    name: str | None = Field(
        description="Patient's personal name only (e.g. '홍길동'); never words like 예약/확인."
    )
    phone: str | None = Field(description="Mobile phone number as written.")
    gender: Literal["남", "여"] | None
    symptoms: list[str] = Field(description="Symptom phrases; empty if none.")
    preferred_doctor: str | None = Field(description="Doctor name if the user asks for a specific doctor.")
    date_text: str | None = Field(
        description="The date/time expression copied verbatim from the message, e.g. '다음 주 화요일 오후'."
    )


StepAction = Literal[
    "select_option",  # picks one of the numbered options that were shown
    "other_doctor",  # wants a different doctor
    "other_time",  # wants different dates/times (possibly with a date_text)
    "confirm_yes",
    "confirm_no",
    "cancel_flow",  # stop the reservation entirely
    "provide_info",  # gives name/phone/symptoms
    "change_topic",  # asks something unrelated to the current step
    "unclear",
]


class StepReply(BaseModel):
    """Interpretation of the user's reply while a reservation step is waiting for input."""

    action: StepAction
    option_number: int | None = Field(description="1-based number of the chosen option, if any.")
    doctor_name: str | None
    date_text: str | None


class SafetyReview(BaseModel):
    """Second opinion when the router, but not the deterministic screener, saw an emergency."""

    level: Literal["emergency", "crisis", "caution", "none"] = Field(
        description=(
            "emergency: a life-threatening situation happening now to a person. crisis: suicidal thoughts, plans or "
            "self-harm. caution: a concerning symptom worth prompt care. none: hyperbole, figures of speech, past "
            "history, resolved symptoms, animals or fiction, ordinary complaints."
        )
    )
    reason: str = Field(description="One short Korean sentence.")


class HospitalAnswer(BaseModel):
    answer: str = Field(description="Korean answer grounded only in the provided facts/search results.")
    grounded: bool = Field(description="False if the facts do not contain the answer.")


class DatePreference(BaseModel):
    """Deterministic parse of a Korean date/time expression (see ``main.nlu.dates``)."""

    dates: list[date] = Field(default_factory=list)
    after: date | None = None
    before: date | None = None
    weekdays: list[int] = Field(default_factory=list)  # 0 = Monday
    time_band: TimeBand = "any"
    exact_time: time | None = None

    @property
    def is_empty(self) -> bool:
        return (
            not (self.dates or self.after or self.before or self.weekdays or self.exact_time)
            and self.time_band == "any"
        )

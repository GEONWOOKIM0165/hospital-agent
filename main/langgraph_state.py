"""Graph state for the hospital reservation assistant.

Design
- ``messages`` uses the ``add_messages`` reducer: nodes return only *new* messages and the
  conversation accumulates across turns in the checkpointer (one thread per session).
- Everything else is overwritten by partial updates; nodes never mutate state in place.
- Per-turn keys (``route``, ``safety``, ``bot_response``, ``error``...) are reset by the entry
  node, so nothing from a previous turn can leak into the next one ("sticky error" in v1).
- The reservation flow keeps its progress in one typed sub-dict, ``reservation``, whose
  ``step`` says what the assistant is waiting for. There are no hidden magic keys.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

# What the reservation flow is waiting for from the user.
ReservationStep = Literal[
    "idle",
    "collect_info",  # name / phone / symptoms
    "choose_doctor",
    "choose_slot",
    "choose_reservation",  # which existing reservation to cancel/change
    "done",
]
ACTIVE_STEPS: frozenset[str] = frozenset(
    {"collect_info", "choose_doctor", "choose_slot", "choose_reservation"}
)

ResponseKind = Literal[
    "reservation", "recommendation", "info", "greeting", "general", "emergency", "crisis", "error"
]


class ReservationData(TypedDict, total=False):
    action: str  # create | check | cancel | change | rebook
    step: ReservationStep
    status: str  # v1-compatible status label (need_patient_info, need_doctor_selection, completed, ...)
    patient_name: str | None
    phone: str | None
    gender: str | None
    symptoms: list[str]
    preferred_doctor: str | None
    date_pref: dict[str, Any] | None  # DatePreference (JSON)
    time_window: dict[str, Any] | None  # TimeWindow (JSON), e.g. "3시 이후"
    recommendation: dict[str, Any] | None  # Recommendation (JSON)
    doctor_options: list[dict[str, Any]]  # exactly what the user was shown, in order
    selected_doctor: dict[str, Any] | None
    excluded_doc_ids: list[int]
    slot_options: list[dict[str, Any]]
    selected_slot: dict[str, Any] | None
    reservation_options: list[dict[str, Any]]
    target_reservation: dict[str, Any] | None
    last_booking: dict[str, Any] | None
    confirm_attempts: int  # 0 or 1: a second yes/no ask is its own superstep


class HospitalReservationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    # --- per turn (reset by safety_guard) ---
    user_query: str
    route: dict[str, Any] | None  # RouteDecision (JSON)
    safety: dict[str, Any] | None  # SafetyAssessment (JSON)
    bot_response: str
    response_kind: ResponseKind | None
    notice: str | None  # short note a node wants prefixed to the next message it writes
    error: str | None
    error_step: str | None
    # --- persistent across turns ---
    reservation: ReservationData
    recommendation: dict[str, Any] | None  # last symptom → doctor recommendation


def new_reservation(action: str = "create") -> ReservationData:
    return ReservationData(
        action=action,
        step="idle",
        status="started",
        patient_name=None,
        phone=None,
        gender=None,
        symptoms=[],
        preferred_doctor=None,
        date_pref=None,
        time_window=None,
        recommendation=None,
        doctor_options=[],
        selected_doctor=None,
        excluded_doc_ids=[],
        slot_options=[],
        selected_slot=None,
        reservation_options=[],
        target_reservation=None,
        last_booking=None,
    )


def turn_reset() -> dict[str, Any]:
    """Keys every turn starts from."""
    return {
        "route": None,
        "safety": None,
        "bot_response": "",
        "response_kind": None,
        "notice": None,
        "error": None,
        "error_step": None,
    }


def create_initial_state(user_query: str = "", session_id: str = "default") -> HospitalReservationState:
    """Input for one user turn (kept for v1 compatibility)."""
    return HospitalReservationState(
        messages=[HumanMessage(content=user_query)], session_id=session_id, user_query=user_query
    )


def last_user_text(state: HospitalReservationState) -> str:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return state.get("user_query") or ""

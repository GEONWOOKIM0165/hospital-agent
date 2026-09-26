"""Entry node: resets per-turn state and screens every message for medical red flags first.

Emergencies short-circuit to a fixed, reviewed message (119 / 109) before any LLM routing
or booking logic can run, and an in-progress reservation is paused.
"""

from __future__ import annotations

from typing import Literal

from langgraph.types import Command

from main.deps import Deps
from main.langgraph_state import ACTIVE_STEPS, HospitalReservationState, last_user_text, turn_reset
from main.safety import screen
from main.safety.messages import crisis_message, emergency_message


def urgent_reply(level: str, assessment, deps: Deps) -> str:
    if level == "crisis":
        return crisis_message(assessment, deps.hospital)
    return emergency_message(assessment, deps.hospital)


def pause_reservation(state: HospitalReservationState) -> dict:
    res = dict(state.get("reservation") or {})
    if res.get("step") in ACTIVE_STEPS:
        res.update(step="idle", status="paused_for_safety", selected_slot=None)
        return {"reservation": res}
    return {}


def make_safety_guard(deps: Deps):
    def safety_guard(
        state: HospitalReservationState,
    ) -> Command[Literal["manager_agent", "response_generation"]]:
        text = last_user_text(state)
        assessment = screen(text)
        update = {**turn_reset(), "user_query": text, "safety": assessment.model_dump(mode="json")}
        if assessment.level in ("emergency", "crisis"):
            update.update(pause_reservation(state))
            update.update(
                bot_response=urgent_reply(assessment.level, assessment, deps), response_kind=assessment.level
            )
            return Command(goto="response_generation", update=update)
        return Command(goto="manager_agent", update=update)

    return safety_guard

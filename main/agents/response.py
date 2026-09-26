"""Final node: turns the turn's outcome into exactly one assistant message."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from main.deps import Deps
from main.langgraph_state import HospitalReservationState
from main.presentation.formatters import error_text, general_text, greeting_text
from main.safety.messages import caution_note
from main.safety.red_flags import SafetyAssessment


def make_response_generation(deps: Deps):
    def response_generation(state: HospitalReservationState) -> dict:
        kind = state.get("response_kind")
        text = state.get("bot_response") or ""
        if state.get("error"):
            kind, text = "error", text or error_text()
        elif not text:
            kind = kind or "general"
            text = (
                greeting_text(deps.hospital.name) if kind == "greeting" else general_text(deps.hospital.name)
            )
        if notice := state.get("notice"):
            text = f"{notice}\n\n{text}"

        safety = state.get("safety") or {}
        if safety.get("level") == "caution" and kind not in ("emergency", "crisis"):
            text += "\n\n" + caution_note(SafetyAssessment.model_validate(safety))
        return {"messages": [AIMessage(content=text)], "bot_response": text, "response_kind": kind}

    return response_generation

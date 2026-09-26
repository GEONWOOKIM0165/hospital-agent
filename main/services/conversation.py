"""One conversation API for every front end (CLI, FastAPI, tests, evaluation).

It hides the only non-obvious LangGraph mechanic from callers: when the graph is paused at
an ``interrupt()`` (booking/cancel confirmation), the next user message must *resume* that
thread with ``Command(resume=...)`` instead of starting a new turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from main.config import Settings, get_settings
from main.deps import Deps, build_deps
from main.infra.privacy import mask_name, mask_phone
from main.presentation.formatters import error_text

logger = logging.getLogger(__name__)


@dataclass
class ChatTurn:
    session_id: str
    response: str
    kind: str | None = None
    pending_confirmation: bool = False
    options: list[str] = field(default_factory=list)
    reservation: dict[str, Any] = field(default_factory=dict)  # masked, safe to return to clients
    route: dict[str, Any] | None = None
    safety_level: str | None = None
    error: str | None = None
    error_step: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_legacy_dict(self) -> dict[str, Any]:
        """Shape of the v1 ``run_hospital_reservation`` result (plus new, additive keys)."""
        return {
            "success": self.error is None,
            "bot_response": self.response,
            "response": self.response,
            "session_id": self.session_id,
            "reservation_info": self.reservation,
            "response_kind": self.kind,
            "pending_confirmation": self.pending_confirmation,
            "options": self.options,
            "safety_level": self.safety_level,
            "error": self.error,
            "error_step": self.error_step,
            "timestamp": self.timestamp,
            # v1 keys kept for old callers (their v1 internals no longer exist)
            "routing_info": self.route or {},
            "context": self.reservation,
            "conversation_history": [],
            "manager_result": {},
            "reservation_result": {},
            "rag_result": {},
        }


def public_reservation(res: dict[str, Any] | None) -> dict[str, Any]:
    """What a client may see about the in-progress reservation: progress, never raw PII."""
    if not res:
        return {}
    doctor = res.get("selected_doctor") or {}
    slot = res.get("selected_slot") or {}
    booking = res.get("last_booking") or {}
    return {
        "action": res.get("action"),
        "step": res.get("step"),
        "status": res.get("status"),
        "patient_name": mask_name(res["patient_name"]) if res.get("patient_name") else None,
        "phone": mask_phone(res["phone"]) if res.get("phone") else None,
        "symptoms": list(res.get("symptoms") or []),
        "doctor": {"name": doctor.get("name"), "department": doctor.get("department")} if doctor else None,
        "slot": slot.get("label"),
        "last_booking": {k: booking.get(k) for k in ("reservation_id", "doctor_name", "department", "label")}
        if booking
        else None,
    }


class ConversationService:
    def __init__(self, graph: Any, deps: Deps, *, checkpointer: Any = None) -> None:
        self.graph = graph
        self.deps = deps
        self.checkpointer = checkpointer

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, *, deps: Deps | None = None
    ) -> ConversationService:
        from main.langgraph_workflow import build_graph, make_checkpointer

        settings = settings or get_settings()
        deps = deps or build_deps(settings)
        checkpointer = make_checkpointer(settings)
        return cls(build_graph(deps, checkpointer=checkpointer), deps, checkpointer=checkpointer)

    @staticmethod
    def _config(session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    def pending_interrupt(self, session_id: str) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(self._config(session_id))
        for task in snapshot.tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def send(self, session_id: str, text: str) -> ChatTurn:
        text = (text or "").strip()[: self.deps.settings.max_message_chars]
        config = self._config(session_id)
        try:
            pending = self.pending_interrupt(session_id)
            if pending:
                # Continue the paused node; it records the question/answer pair itself, so the
                # transcript is identical for CLI/API and LangGraph Studio.
                payload: Any = Command(resume=text)
            else:
                payload = {"messages": [HumanMessage(content=text)], "session_id": session_id}
            result = self.graph.invoke(payload, config)
        except Exception:
            # the session id is a bearer credential: never log it raw
            logger.exception("conversation turn failed")
            return ChatTurn(
                session_id, error_text(), kind="error", error="internal_error", error_step="graph"
            )

        if interrupts := result.get("__interrupt__"):
            value = interrupts[0].value
            state = self._live_values(session_id)
            return ChatTurn(
                session_id,
                value["message"],
                kind="confirmation",
                pending_confirmation=True,
                options=list(value.get("options") or []),
                reservation=public_reservation(state.get("reservation")),
            )
        return ChatTurn(
            session_id,
            result.get("bot_response") or "",
            kind=result.get("response_kind"),
            reservation=public_reservation(result.get("reservation")),
            route=result.get("route"),
            safety_level=(result.get("safety") or {}).get("level"),
            error=result.get("error"),
            error_step=result.get("error_step"),
        )

    def _live_values(self, session_id: str) -> dict[str, Any]:
        """Current state, including a subgraph paused at interrupt() (its updates are not merged
        into the parent until it finishes)."""
        snapshot = self.graph.get_state(self._config(session_id), subgraphs=True)
        for task in snapshot.tasks:
            sub = getattr(task, "state", None)
            if task.interrupts and sub is not None and getattr(sub, "values", None):
                return {**snapshot.values, **sub.values}
        return dict(snapshot.values)

    def history(self, session_id: str) -> list[dict[str, str]]:
        values = self._live_values(session_id)
        out = []
        for m in values.get("messages") or []:
            role = "user" if isinstance(m, HumanMessage) else "assistant"
            out.append({"role": role, "content": str(m.content)})
        if pending := self.pending_interrupt(session_id):
            out.append({"role": "assistant", "content": str(pending.get("message", ""))})
        return out

    def snapshot(self, session_id: str) -> dict[str, Any]:
        values = self._live_values(session_id)
        return {
            "session_id": session_id,
            "message_count": len(values.get("messages") or []),
            "pending_confirmation": self.pending_interrupt(session_id) is not None,
            "reservation": public_reservation(values.get("reservation")),
        }

    def exists(self, session_id: str) -> bool:
        return bool(self.graph.get_state(self._config(session_id)).values)

    def reset(self, session_id: str) -> None:
        if self.checkpointer is not None and hasattr(self.checkpointer, "delete_thread"):
            self.checkpointer.delete_thread(session_id)

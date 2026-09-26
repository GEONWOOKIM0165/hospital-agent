"""Graph assembly and v1-compatible entry points.

    START → safety_guard ─┬→ manager_agent ─┬→ reservation_agent (subgraph) ─┐
                          │                 ├→ rag_agent ────────────────────┤
                          │                 ├→ hospital_info ────────────────┤
                          │                 └────────────────────────────────┤
                          └──────────────────────────────────────────────────┴→ response_generation → END

The graph is compiled once. Conversation memory lives in the checkpointer (one thread per
session id); human-in-the-loop confirmation uses ``interrupt()`` and ``Command(resume=...)``.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from main.agents.agent1_manager import make_hospital_info, make_manager
from main.agents.agent2_reservation import build_reservation_subgraph
from main.agents.agent3_rag import make_rag_agent
from main.agents.common import TRANSIENT_RETRY
from main.agents.response import make_response_generation
from main.agents.safety_guard import make_safety_guard
from main.config import REPO_ROOT, Settings
from main.deps import Deps, build_deps
from main.langgraph_state import HospitalReservationState, create_initial_state  # noqa: F401 (re-export)


def build_graph(deps: Deps | None = None, *, checkpointer: BaseCheckpointSaver | None = None):
    deps = deps or build_deps()
    g = StateGraph(HospitalReservationState)
    g.add_node("safety_guard", make_safety_guard(deps), destinations=("manager_agent", "response_generation"))
    g.add_node(
        "manager_agent",
        make_manager(deps),
        destinations=("reservation_agent", "rag_agent", "hospital_info", "response_generation"),
    )
    g.add_node("reservation_agent", build_reservation_subgraph(deps))
    g.add_node("rag_agent", make_rag_agent(deps), retry_policy=TRANSIENT_RETRY)
    g.add_node("hospital_info", make_hospital_info(deps), retry_policy=TRANSIENT_RETRY)
    g.add_node("response_generation", make_response_generation(deps))

    g.add_edge(START, "safety_guard")
    for node in ("reservation_agent", "rag_agent", "hospital_info"):
        g.add_edge(node, "response_generation")
    g.add_edge("response_generation", END)
    return g.compile(checkpointer=checkpointer, name="medical_reservation")


def make_checkpointer(settings: Settings) -> BaseCheckpointSaver:
    """``memory`` (default) or ``sqlite:<path>`` for conversations that survive restarts."""
    if settings.checkpointer.startswith("sqlite:"):
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = Path(settings.checkpointer.removeprefix("sqlite:"))
        if not path.is_absolute():
            path = REPO_ROOT / path  # independent of the process working directory
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    return InMemorySaver()


def create_hospital_reservation_workflow(
    deps: Deps | None = None, checkpointer: BaseCheckpointSaver | None = None
):
    """v1 factory name, kept for LangGraph Studio / scripts."""
    return build_graph(deps, checkpointer=checkpointer)


# ---------------------------------------------------------------------------------------------
# v1-compatible helpers (thin wrappers over the conversation service)
# ---------------------------------------------------------------------------------------------
_service = None


def get_conversation_service():
    global _service
    if _service is None:
        from main.services.conversation import ConversationService

        _service = ConversationService.from_settings()
    return _service


def _session(session_id: str | None) -> str:
    """No id = a private, throw-away conversation (v1 calls were stateless). Never share a default
    thread between callers: it would carry one caller's verified identity into another's turn."""
    return session_id or uuid.uuid4().hex


def run_hospital_reservation(user_query: str, session_id: str | None = None) -> dict[str, Any]:
    """One turn. Pass the same ``session_id`` on every call to keep the conversation's memory."""
    sid = _session(session_id)
    return get_conversation_service().send(sid, user_query).to_legacy_dict()


def run_hospital_reservation_with_session_data(
    user_query: str, session_id: str | None = None, session_data: dict[str, Any] | None = None
) -> dict[str, Any]:
    """``session_data`` is ignored: conversation memory now lives in the graph checkpointer."""
    return run_hospital_reservation(user_query, session_id)


def run_continuous_reservation_flow(
    user_queries: Iterable[str], session_id: str | None = None
) -> dict[str, Any]:
    """Run several turns in one conversation; returns the last turn (v1 shape) plus every turn."""
    sid = _session(session_id)
    turns = [run_hospital_reservation(q, sid) for q in user_queries]
    last = dict(turns[-1]) if turns else {"success": True, "response": "", "session_id": sid}
    last["turns"] = turns
    return last


__all__ = [
    "END",
    "build_graph",
    "create_hospital_reservation_workflow",
    "create_initial_state",
    "make_checkpointer",
    "run_continuous_reservation_flow",
    "run_hospital_reservation",
    "run_hospital_reservation_with_session_data",
]

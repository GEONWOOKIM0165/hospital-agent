"""Agent 3 — symptom → department → doctor recommendation (RAG over doctor profiles).

The heavy lifting lives in ``main.services.recommender.DoctorRecommender`` (hybrid BM25 +
embedding retrieval over the hospital's own doctor list, LLM selection restricted to the
retrieved doctors, rule-based fallback). This node only adapts it to the graph.
"""

from __future__ import annotations

from main.deps import Deps
from main.langgraph_state import HospitalReservationState
from main.nlu.fallback_router import extract_symptom_phrases
from main.presentation.formatters import format_recommendation

from .common import contained
from .prompts import prompt_safe


def make_rag_agent(deps: Deps):
    @contained("rag_agent", reraise_transient=True)
    def rag_agent(state: HospitalReservationState) -> dict:
        text = state.get("user_query") or ""
        route = state.get("route") or {}
        symptoms = list(route.get("symptoms") or []) or extract_symptom_phrases(text) or [text]
        # prompt_safe: the text may reach the embeddings endpoint; phone numbers never leave the app
        rec = deps.recommender.recommend(symptoms, text=prompt_safe(text)).model_dump(mode="json")
        return {
            "recommendation": rec,
            "bot_response": format_recommendation(rec),
            "response_kind": "recommendation",
        }

    return rag_agent


def recommend_doctors_for_symptoms(symptoms: list[str], additional_info: str = "") -> dict:
    """v1-compatible entry point (used by scripts): returns the recommendation as a dict."""
    from main.deps import build_deps

    rec = build_deps().recommender.recommend(list(symptoms), text=additional_info)
    data = rec.model_dump(mode="json")
    return {
        "success": bool(rec.doctors),
        "recommended_doctors": [
            {
                "name": d["name"],
                "department": d["department"],
                "reasoning": d["reason"],
                "doc_id": d["doc_id"],
            }
            for d in data["doctors"]
        ],
        "department": (rec.departments or [None])[0],
        "source": rec.method,
        **data,
    }

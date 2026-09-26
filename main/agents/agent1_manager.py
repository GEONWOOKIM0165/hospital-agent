"""Agent 1 — manager: understands the turn and hands it to the right specialist.

Routing is a typed ``RouteDecision`` from the LLM (strict structured output). Without an LLM,
or if the call fails, a deterministic lexicon-scoring router takes over, so the assistant
always answers. The manager never talks to the database and never books anything.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from langgraph.types import Command

from main.deps import Deps
from main.infra.privacy import redact_names
from main.langgraph_state import ACTIVE_STEPS, HospitalReservationState, new_reservation
from main.nlu.fallback_router import looks_like_step_answer, route_without_llm
from main.nlu.schemas import RouteDecision, SafetyReview
from main.safety import escalate_if_router_flagged
from main.safety.red_flags import SafetyAssessment

from .agent2_reservation import OTHER_DOCTOR, OTHER_TIME, wants_to_stop
from .common import TRANSIENT_ERRORS, contained
from .prompts import prompt_safe, router_messages, safety_review_messages
from .safety_guard import pause_reservation, urgent_reply

logger = logging.getLogger(__name__)

Target = Literal["reservation_agent", "rag_agent", "hospital_info", "response_generation"]
NUMBERED_CHOICE = re.compile(r"(?<!\d)\d{1,2}\s*번|^\s*\d{1,2}\s*$")
IDENTITY_KEYS = ("patient_name", "phone", "gender")


def classify(
    deps: Deps, state: HospitalReservationState, text: str, step: str | None
) -> tuple[RouteDecision, str]:
    """LLM first, rule-based fallback. Returns the decision and which path produced it."""
    if deps.llm is not None:
        try:
            messages = router_messages(
                hospital_name=deps.hospital.name,
                now=deps.clock.now(),
                active_step=step,
                history=(state.get("messages") or [])[:-1],
                text=text,
            )
            return deps.llm.invoke(RouteDecision, messages, role="router"), "llm"
        except TRANSIENT_ERRORS:
            logger.warning("router LLM unavailable (transient); using rule-based router")
        except Exception:
            logger.exception("router LLM failed; using rule-based router")
    action = (state.get("reservation") or {}).get("action") if step else None
    return route_without_llm(text, active_step=step, active_action=action), "rules"


def answers_current_step(text: str, step: str | None) -> bool:
    """Deterministic continuation cues that beat the router while a question is open:
    a numbered choice, a date, yes/no, "다른 시간/다른 선생님", or "그만할게요"."""
    if not step:
        return False
    if wants_to_stop(text) or looks_like_step_answer(text):
        return True
    return step in ("choose_doctor", "choose_slot") and bool(
        OTHER_DOCTOR.search(text) or OTHER_TIME.search(text)
    )


def choose_target(decision: RouteDecision, step: str | None, text: str = "") -> Target:
    if step and decision.intent == "hospital_info" and not NUMBERED_CHOICE.search(text):
        return "hospital_info"  # "토요일에도 진료하나요?" mid-booking: answer it, keep the booking open
    if step and decision.intent == "symptom_doctor":
        return "reservation_agent"  # new symptoms mid-booking update *this* booking's recommendation
    if step and (
        decision.continues_current_step
        or decision.intent == "reservation"
        or answers_current_step(text, step)
    ):
        return "reservation_agent"
    if step == "collect_info" and decision.intent == "symptom_doctor":
        return "reservation_agent"  # the user is answering "어떤 증상으로 방문하시나요?"
    return {
        "reservation": "reservation_agent",
        "symptom_doctor": "rag_agent",
        "hospital_info": "hospital_info",
    }.get(decision.intent, "response_generation")  # type: ignore[return-value]


def start_or_continue_reservation(
    state: HospitalReservationState, decision: RouteDecision, step: str | None, text: str = ""
):
    """A new flow starts fresh but keeps identity (and a just-made recommendation) from this session."""
    current = dict(state.get("reservation") or {})
    action = decision.action if decision.action != "none" else "create"
    continuing = decision.continues_current_step or answers_current_step(text, step)
    switching = step is None or (not continuing and decision.action not in ("none", current.get("action")))
    if not switching:
        return current
    fresh = dict(new_reservation(action))
    for key in IDENTITY_KEYS:
        if current.get(key):
            fresh[key] = current[key]
    rec = state.get("recommendation")
    if action == "create" and rec and rec.get("doctors"):
        # "그럼 예약할게요" right after a recommendation: carry it over (new symptoms in this
        # message are merged by the reservation agent and invalidate it if they differ).
        fresh["symptoms"] = list(rec.get("symptoms") or [])
        fresh["recommendation"] = rec
    return fresh


def review_router_alarm(deps: Deps, text: str, intent: str) -> str:
    """The router saw an emergency/crisis that the phrase rules did not. Ask for a focused second
    opinion before sending a 119/109 message: hyperbole ("허리가 끊어질 것 같아요") and past history
    are common at a spine clinic. If the review cannot run, stay on the safe side."""
    if deps.llm is None:
        return intent
    try:
        review = deps.llm.invoke(SafetyReview, safety_review_messages(text=text), role="chat")
    except Exception:
        logger.warning("safety review failed; trusting the router's alarm", exc_info=True)
        return intent
    return review.level


def make_manager(deps: Deps):
    @contained("manager_agent", goto="response_generation")
    def manager_agent(state: HospitalReservationState) -> Command[Target]:
        text = state.get("user_query") or ""
        res = state.get("reservation") or {}
        step = res.get("step") if res.get("step") in ACTIVE_STEPS else None
        decision, source = classify(deps, state, text, step)
        update: dict = {"route": {**decision.model_dump(mode="json"), "source": source}}

        if decision.intent in ("emergency", "crisis"):  # a paraphrase the phrase rules did not catch
            current = SafetyAssessment.model_validate(state.get("safety") or {})
            level = review_router_alarm(deps, text, decision.intent)
            update["route"]["safety_review"] = level
            if level in ("emergency", "crisis"):
                assessment = escalate_if_router_flagged(current, level)
                update["safety"] = assessment.model_dump(mode="json")
                update.update(pause_reservation(state))
                update.update(
                    bot_response=urgent_reply(assessment.level, assessment, deps),
                    response_kind=assessment.level,
                )
                return Command(goto="response_generation", update=update)
            if level == "caution" and current.level == "none":
                update["safety"] = SafetyAssessment(level="caution", category="router_review").model_dump(
                    mode="json"
                )
            # Not an emergency after all: route the message by the deterministic router instead.
            action = res.get("action") if step else None
            decision = route_without_llm(text, active_step=step, active_action=action)
            update["route"] = {
                **decision.model_dump(mode="json"),
                "source": "llm-review+rules",
                "safety_review": level,
            }

        target = choose_target(decision, step, text)
        if target == "reservation_agent":
            update["reservation"] = start_or_continue_reservation(state, decision, step, text)
        elif target == "response_generation":
            update["response_kind"] = "greeting" if decision.intent == "greeting" else "general"
        return Command(goto=target, update=update)

    return manager_agent


def make_hospital_info(deps: Deps):
    @contained("hospital_info", reraise_transient=True)
    def hospital_info(state: HospitalReservationState) -> dict:
        route = state.get("route") or {}
        name = (state.get("reservation") or {}).get("patient_name")
        with redact_names(*([name] if name else [])):  # web search never sees the patient's name
            answer = deps.hospital_info.answer(
                prompt_safe(state.get("user_query") or ""), route.get("info_topic")
            )
        text = answer.text
        if (state.get("reservation") or {}).get("step") in ACTIVE_STEPS:
            text += "\n\n진행 중이던 예약은 그대로 있어요. 이어서 하시려면 앞의 질문에 답해 주세요."
        return {"bot_response": text, "response_kind": "info"}

    return hospital_info


def analyze_and_route_user_request(user_query: str, session_id: str = "default") -> dict:
    """v1-compatible helper: classify one message without running the rest of the graph."""
    from main.deps import build_deps

    deps = build_deps()
    decision, source = classify(deps, {"messages": []}, user_query, None)
    return {"success": True, "session_id": session_id, "source": source, **decision.model_dump(mode="json")}

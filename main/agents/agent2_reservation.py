"""Agent 2 — reservation subgraph (registered in the parent graph as ``reservation_agent``).

One user message = one pass through this subgraph; the checkpointer keeps the progress
(``state["reservation"]``) between turns. Writes to the database only ever happen in
``book`` / ``confirm_cancel`` *after* the user confirmed through ``interrupt()``.

    interpret ─┬─ collect_info ─┬─ recommend ─┬─ (ask: choose doctor)
               │                │             └─ offer_slots ── (ask: choose slot)
               │                └─ lookup_reservations ─┬─ (check: show list)
               │                                        ├─ confirm_cancel ── cancel
               │                                        └─ offer_slots (change / rebook)
               ├─ offer_slots / recommend               (other time / other doctor)
               ├─ confirm_booking ── interrupt() ── book
               ├─ confirm_cancel
               └─ abort
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, time, timedelta
from typing import Any, Literal, NamedTuple

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from main.deps import Deps
from main.langgraph_state import HospitalReservationState, ReservationData, new_reservation, turn_reset
from main.nlu.dates import (
    TimeWindow,
    describe_preference,
    parse_date_preference,
    parse_time_window,
    slot_matches,
)
from main.nlu.fallback_router import extract_symptom_phrases
from main.nlu.normalizers import (
    declined_doctor_names,
    extract_doctor_name,
    extract_gender,
    extract_name,
    extract_phone,
    is_affirmative,
    is_negative,
    parse_option_number,
)
from main.nlu.schemas import DatePreference, PatientSlots, StepReply
from main.presentation import formatters as fmt
from main.repository.base import RepositoryError
from main.repository.models import WEEKDAYS_KO, Doctor, Reservation, Slot
from main.safety import screen
from main.safety.messages import DISCLAIMER

from .common import contained
from .prompts import extraction_messages, prompt_safe, step_reply_messages
from .safety_guard import urgent_reply

logger = logging.getLogger(__name__)

MAX_DOCTOR_OPTIONS = 3
MAX_SLOT_OPTIONS = 5
IDENTITY_KEYS = ("patient_name", "phone", "gender")
CHOICE_STEPS = ("choose_doctor", "choose_slot", "choose_reservation")

# Small, phrase-level cues for the rule path (the LLM path handles paraphrases).
EXIT_PHRASES = ("그만", "안 할래", "안할래", "필요 없", "필요없", "처음부터", "다음에 할게", "나중에 할게")
OTHER_DOCTOR = re.compile(r"다른\s*(의사|선생님|의료진|교수|원장|분)")
OTHER_TIME = re.compile(r"다른\s*(시간|날짜|날|요일|일정)|더\s*(늦은|이른|빠른)")
# While confirming a *cancellation*, "취소해 주세요" means yes (it names the action being confirmed).
CANCEL_VERB = re.compile(r"취소\s*(해|하|할|요|좀|부탁|시켜|진행)")
# Refusal markers anywhere in the answer: "취소하지 말아주세요", "안 할래요", "아니요", "잠깐만요".
REFUSAL = re.compile(
    r"(하지|하진|하지는)\s*(마|말)|말아|말고|안\s*(돼|되|할|해|하)|않|아니|아뇨|보류|잠깐|멈춰|기다려|다시\s*생각"
)
# "괜찮아요/됐어요" alone can mean "yes, fine" or "no, thanks": never act on it for a write.
AMBIGUOUS_ANSWER = re.compile(r"^\s*(괜찮(아요|습니다|아)|됐(어요|습니다|어))\s*[.!~]*\s*$")
# "네, 근데 3시로 바꿔 주세요": agreeing *and* asking for something else is not a confirmation.
CHANGE_REQUEST = re.compile(r"바꿔|바꾸|변경|다른|대신|말고")
CORRECTION = re.compile(r"말고|아니고|아니라|잘못 말|정정")
RETRY_PREFIX = "확정 여부를 정확히 알아듣지 못했어요. '예' 또는 '아니오'로 답해 주세요.\n\n"
NAME_SHAPE = re.compile(r"[가-힣]{2,5}|[A-Za-z][A-Za-z .'-]{1,40}")
NOT_A_NAME = frozenset(
    {"예약", "확인", "취소", "변경", "재예약", "환자", "증상", "문의", "진료", "병원", "의사", "선생님"}
)

Next = Literal[
    "collect_info",
    "recommend",
    "offer_slots",
    "confirm_booking",
    "book",
    "lookup_reservations",
    "confirm_cancel",
    "abort",
    "__end__",
]


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------
def when_label(dt: datetime) -> str:
    return f"{dt.month}월 {dt.day}일({WEEKDAYS_KO[dt.weekday()]}) {dt:%H:%M}"


def doctor_option(d: Doctor | dict[str, Any], reason: str = "") -> dict[str, Any]:
    if isinstance(d, Doctor):
        return {
            "doc_id": d.doc_id,
            "name": d.name,
            "department": d.department,
            "title": d.title,
            "reason": reason,
        }
    return {k: d.get(k) for k in ("doc_id", "name", "department", "title", "reason")}


def slot_option(s: Slot) -> dict[str, Any]:
    return {
        "slot_id": s.slot_id,
        "doc_id": s.doc_id,
        "doctor_name": s.doctor_name,
        "department": s.department,
        "start": s.start.isoformat(),
        "label": s.label,
    }


def reservation_option(r: Reservation, doctor: Doctor | dict[str, Any] | None) -> dict[str, Any]:
    d = doctor_option(doctor) if doctor else {}
    return {
        "reservation_id": r.reservation_id,
        "doc_id": r.doc_id,
        "doctor_name": r.doctor_name or d.get("name"),
        "department": r.department or d.get("department"),
        "start": r.start.isoformat(),
        "label": when_label(r.start),
        "status": r.status,
    }


def reply(res: dict[str, Any], text: str) -> dict[str, Any]:
    return {"reservation": res, "bot_response": text, "response_kind": "reservation"}


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = re.sub(r"\s+", "", item)
        if item and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _valid_name(name: str | None) -> bool:
    return bool(name) and bool(NAME_SHAPE.fullmatch(name.strip())) and name.strip() not in NOT_A_NAME


def mentioned_doctor(
    text: str, doctors: list[Doctor], llm_doctor: str | None, *, patient_name: str | None
) -> Doctor | None:
    """A doctor the user asks for by name. A bare name only counts with a doctor cue
    ("김도윤 선생님", "김도윤 교수님께") so a patient who shares a doctor's name is not misread;
    declined doctors ("김도윤 선생님 말고") never count."""
    declined = set(declined_doctor_names(text))
    asked = extract_doctor_name(text)
    for d in doctors:
        if d.name in declined:
            continue
        if asked and d.name == asked:
            return d
        if llm_doctor and d.name == llm_doctor.strip() and d.name != patient_name:
            return d
    return None


def unknown_doctor(text: str, doctors: list[Doctor]) -> str | None:
    """A doctor asked for by name who does not work here ("김철수 선생님으로 해 주세요")."""
    asked = extract_doctor_name(text)
    return asked if asked and asked not in {d.name for d in doctors} else None


def option_labels(res: ReservationData) -> list[str]:
    step = res.get("step")
    if step == "choose_doctor":
        return [f"{d['name']} ({d['department']})" for d in res.get("doctor_options") or []]
    if step == "choose_slot":
        return [s["label"] for s in res.get("slot_options") or []]
    if step == "choose_reservation":
        return [f"{r['label']} {r.get('doctor_name') or ''}" for r in res.get("reservation_options") or []]
    return []


# --------------------------------------------------------------------------------------------
# understanding the user's message
# --------------------------------------------------------------------------------------------
def harvest(
    deps: Deps, res: dict[str, Any], text: str, route: dict[str, Any], *, use_llm: bool
) -> dict[str, Any]:
    """Collect booking details from the message: deterministic rules first, the LLM for the rest.

    Only whitelisted fields are copied into the reservation (no mass assignment from LLM output).
    A change in the symptom set invalidates the recommendation and everything chosen after it.
    """
    res = dict(res)
    if phone := extract_phone(text):
        res["phone"] = phone
    if gender := extract_gender(text):
        res["gender"] = gender
    expecting = res.get("step") == "collect_info" and not res.get("patient_name")
    name = extract_name(text, expecting_name=expecting)
    symptoms: list[str] = []
    date_text = None
    llm_doctor = None

    slots: PatientSlots | None = None
    if use_llm and deps.llm is not None:
        try:
            slots = deps.llm.invoke(
                PatientSlots,
                extraction_messages(now=deps.clock.now(), action=res.get("action", "create"), text=text),
            )
        except Exception:
            logger.warning("slot extraction LLM failed; rules only", exc_info=True)
    if slots is not None:
        if not name and _valid_name(slots.name):
            name = slots.name.strip()  # type: ignore[union-attr]
        if not res.get("phone") and slots.phone and (phone := extract_phone(slots.phone)):
            res["phone"] = phone
        if slots.gender and not res.get("gender"):
            res["gender"] = slots.gender
        # The extractor sees only this message, unlike the router (which sees history), so its
        # symptom list cannot re-introduce paraphrases of earlier symptoms.
        symptoms = list(slots.symptoms)
        date_text = slots.date_text
        llm_doctor = slots.preferred_doctor
        # The model sometimes files the patient's own (short) name as a "preferred doctor"
        # ("권율 010-…"): with no doctor cue in the text and no such doctor here, it is the patient.
        if (
            not name
            and llm_doctor
            and extract_doctor_name(text) is None
            and _valid_name(llm_doctor)
            and llm_doctor.strip() not in {d.name for d in deps.repository.find_doctors()}
        ):
            name, llm_doctor = llm_doctor.strip(), None
    else:
        symptoms = list(route.get("symptoms") or []) or extract_symptom_phrases(text)

    if name:
        res["patient_name"] = name

    if doctor := mentioned_doctor(text, deps.repository.find_doctors(), llm_doctor, patient_name=name):
        res["preferred_doctor"] = doctor.name

    store_date_preference(res, text, deps.clock.today(), fallback_text=date_text)

    previous = res.get("symptoms") or []
    # "어깨 말고 손목이 저려요": a correction replaces the earlier complaint instead of adding to it.
    merged = _dedupe(symptoms if (symptoms and CORRECTION.search(text)) else [*previous, *symptoms])
    if merged != (res.get("symptoms") or []):
        res["symptoms"] = merged
        # Once a doctor is chosen, extra symptoms are context for the visit, not a reason to start
        # over; before that, the recommendation (and what was shown) is recomputed.
        if res.get("step") != "choose_slot":
            res.update(recommendation=None, doctor_options=[], excluded_doc_ids=[])
    return res


def window_to_json(w: TimeWindow) -> dict[str, Any] | None:
    if w.is_empty:
        return None
    return {
        "start": w.start.isoformat() if w.start else None,
        "end": w.end.isoformat() if w.end else None,
        "start_inclusive": w.start_inclusive,
        "end_inclusive": w.end_inclusive,
    }


def window_from_json(data: dict[str, Any] | None) -> TimeWindow | None:
    if not data:
        return None
    return TimeWindow(
        start=time.fromisoformat(data["start"]) if data.get("start") else None,
        end=time.fromisoformat(data["end"]) if data.get("end") else None,
        start_inclusive=data.get("start_inclusive", True),
        end_inclusive=data.get("end_inclusive", False),
    )


def store_date_preference(res: dict[str, Any], text: str, today, *, fallback_text: str | None = None) -> bool:
    """Parse "다음 주 화요일 오후 3시 이후" into a date preference + time window; keep the old one if none."""
    for candidate in (text, fallback_text):
        if not candidate:
            continue
        pref, window = parse_date_preference(candidate, today), parse_time_window(candidate)
        if not pref.is_empty or not window.is_empty:
            res["date_pref"] = pref.model_dump(mode="json")
            res["time_window"] = window_to_json(window)
            return True
    return False


def wants_to_stop(text: str) -> bool:
    """The user wants to leave the reservation flow ("그만할게요", "다음에 할게요")."""
    return any(p in text for p in EXIT_PHRASES)


def confirmation_polarity(answer: str, kind: str, today=None) -> str | None:
    """Rule-based reading of a yes/no answer: "yes", "no", "change" (booking only) or None (unclear).

    Refusals are checked first so a cancel verb inside a refusal ("취소하지 말아주세요") can never
    confirm a cancellation; an ambiguous "괜찮아요" is never enough for a write.
    """
    text = answer.strip()
    if REFUSAL.search(text):
        return "no"
    if AMBIGUOUS_ANSWER.match(text):
        return None
    if kind == "confirm_booking" and (
        CHANGE_REQUEST.search(text)
        or (today is not None and not parse_date_preference(text, today).is_empty)
        or not parse_time_window(text).is_empty
    ):
        return "change"
    if kind == "confirm_cancel" and CANCEL_VERB.search(text):
        return "yes"
    if is_negative(text):
        return "no"
    if is_affirmative(text):
        return "yes"
    return None


def read_step_reply(deps: Deps, res: ReservationData, text: str) -> StepReply:
    """What does the user want, given the options we just showed? Rules first, then the LLM."""
    step = res.get("step") or ""
    labels = option_labels(res)

    def make(action: str, n: int | None = None, date_text: str | None = None) -> StepReply:
        return StepReply(action=action, option_number=n, doctor_name=None, date_text=date_text)  # type: ignore[arg-type]

    if wants_to_stop(text):
        return make("cancel_flow")
    if (n := parse_option_number(text, len(labels))) is not None:
        return make("select_option", n)
    if step == "choose_doctor":
        for i, d in enumerate(res.get("doctor_options") or [], 1):
            if d["name"] in text:
                return make("select_option", i)
    if step != "choose_reservation" and OTHER_DOCTOR.search(text):
        return make("other_doctor")
    if step == "choose_slot" and (
        OTHER_TIME.search(text) or not parse_date_preference(text, deps.clock.today()).is_empty
    ):
        return make("other_time", date_text=text)

    if deps.llm is not None:
        try:
            ans = deps.llm.invoke(
                StepReply, step_reply_messages(now=deps.clock.now(), step=step, options=labels, text=text)
            )
            if ans.action != "select_option" or (ans.option_number and 1 <= ans.option_number <= len(labels)):
                return ans
        except Exception:
            logger.warning("step-reply LLM failed; treating as unclear", exc_info=True)
    return make("unclear")


class Confirmation(NamedTuple):
    decision: str  # yes | no | change | unclear | urgent
    answer: str
    prompt: str
    assessment: Any


def ask_confirmation(deps: Deps, kind: str, summary: str, attempt: int) -> Confirmation:
    """Pause the graph until the user answers (human-in-the-loop).

    Exactly ONE ``interrupt()`` per node execution: on resume LangGraph re-runs the node from the
    top, so any non-deterministic work (an LLM call) placed between two interrupts would be
    repeated on the *old* answer and could flip the decision. A second attempt is therefore a
    new superstep (the node routes to itself with ``confirm_attempts`` saved in state).
    """
    prompt = summary if attempt == 0 else RETRY_PREFIX + summary
    answer = str(interrupt({"type": kind, "message": prompt, "options": ["예", "아니오"]}))
    assessment = screen(answer)
    if assessment.level in ("emergency", "crisis"):
        return Confirmation("urgent", answer, prompt, assessment)
    decision = confirmation_polarity(answer, kind, deps.clock.today())
    if decision is None and deps.llm is not None and not AMBIGUOUS_ANSWER.match(answer):
        try:
            ans = deps.llm.invoke(
                StepReply,
                step_reply_messages(
                    now=deps.clock.now(), step="confirm", options=["예", "아니오"], text=answer
                ),
            )
            decision = {"confirm_yes": "yes", "confirm_no": "no", "cancel_flow": "no"}.get(ans.action)
        except Exception:
            logger.warning("confirmation LLM failed; asking again", exc_info=True)
    return Confirmation(decision or "unclear", answer, prompt, assessment)


def confirmation_turn(c: Confirmation) -> dict[str, Any]:
    """Per-turn keys for a resumed turn (the entry node does not run on resume) + the Q&A record."""
    return {
        **turn_reset(),
        "user_query": c.answer,
        "safety": c.assessment.model_dump(mode="json"),
        "messages": [AIMessage(content=c.prompt), HumanMessage(content=c.answer)],
    }


# --------------------------------------------------------------------------------------------
# subgraph
# --------------------------------------------------------------------------------------------
def build_reservation_subgraph(deps: Deps):
    repo = deps.repository

    def doctor_by_id(doc_id: int) -> Doctor | None:
        found = repo.find_doctors(doc_ids=[doc_id])
        return found[0] if found else None

    def urgent(res: dict[str, Any], assessment: Any, turn: dict[str, Any] | None = None) -> Command:
        res.update(step="idle", status="paused_for_safety", selected_slot=None)
        return Command(
            goto=END,
            update={
                **(turn or {}),
                "safety": assessment.model_dump(mode="json"),
                "reservation": res,
                "bot_response": urgent_reply(assessment.level, assessment, deps),
                "response_kind": assessment.level,
            },
        )

    # ---------------------------------------------------------------------------------------
    @contained("reservation.interpret", goto=END)
    def interpret(state: HospitalReservationState) -> Command[Next]:
        res = dict(state.get("reservation") or new_reservation())
        text = state.get("user_query") or ""
        step = res.get("step") or "idle"
        in_choice = step in CHOICE_STEPS
        if step == "collect_info" and wants_to_stop(text):
            return Command(goto="abort", update={"reservation": res})
        route = {} if in_choice else (state.get("route") or {})
        previous_pref = res.get("preferred_doctor")
        res = harvest(deps, res, text, route, use_llm=not in_choice)
        notice = None
        if missing := unknown_doctor(text, repo.find_doctors()):
            notice = f"{missing} 의료진은 저희 병원에서 찾을 수 없어요."
        extra = {"notice": notice} if notice else {}
        if not in_choice:
            return Command(goto="collect_info", update={"reservation": res, **extra})
        if step in ("choose_doctor", "choose_slot") and res.get("preferred_doctor") not in (
            None,
            previous_pref,
        ):
            res.update(selected_doctor=None, slot_options=[], selected_slot=None)  # "김도윤 선생님으로요"
            return Command(goto="recommend", update={"reservation": res, **extra})
        if step == "choose_doctor" and not res.get("doctor_options"):
            return Command(goto="recommend", update={"reservation": res})  # symptoms changed

        ans = read_step_reply(deps, res, text)
        if ans.action == "cancel_flow":
            return Command(goto="abort", update={"reservation": res})

        if step == "choose_doctor":
            if ans.action == "select_option" and ans.option_number:
                res.update(selected_doctor=res["doctor_options"][ans.option_number - 1], selected_slot=None)
                return Command(goto="offer_slots", update={"reservation": res})
            if ans.action == "other_doctor":
                shown = [d["doc_id"] for d in res.get("doctor_options") or []]
                res["excluded_doc_ids"] = sorted({*(res.get("excluded_doc_ids") or []), *shown})
                return Command(goto="recommend", update={"reservation": res})
            text_out = fmt.format_doctor_options(
                res["doctor_options"], intro="먼저 의료진을 번호로 선택해 주세요."
            )
            return Command(goto=END, update=reply(res, text_out))

        if step == "choose_slot":
            if ans.action == "select_option" and ans.option_number:
                res["selected_slot"] = res["slot_options"][ans.option_number - 1]
                return Command(goto="confirm_booking", update={"reservation": res})
            if ans.action == "other_time":
                if not store_date_preference(res, ans.date_text or text, deps.clock.today()):
                    res.update(
                        date_pref=None, time_window=None
                    )  # "다른 시간" without a date: show the next ones
                return Command(goto="offer_slots", update={"reservation": res})
            if ans.action == "other_doctor" and res.get("selected_doctor"):
                current = res["selected_doctor"]["doc_id"]
                res["excluded_doc_ids"] = sorted({*(res.get("excluded_doc_ids") or []), current})
                res.update(selected_doctor=None, slot_options=[], preferred_doctor=None)
                return Command(goto="recommend", update={"reservation": res})
            doctor = res["selected_doctor"]
            text_out = fmt.format_slot_options(doctor, res["slot_options"])
            return Command(goto=END, update=reply(res, "번호로 시간을 선택해 주세요.\n\n" + text_out))

        # choose_reservation
        if ans.action == "select_option" and ans.option_number:
            target = res["reservation_options"][ans.option_number - 1]
            res["target_reservation"] = target
            if res.get("action") == "cancel":
                return Command(goto="confirm_cancel", update={"reservation": res})
            doctor = doctor_by_id(target["doc_id"])
            res["selected_doctor"] = doctor_option(doctor, "기존 예약 의료진") if doctor else None
            return Command(goto="offer_slots", update={"reservation": res})
        text_out = fmt.format_reservation_choice(
            res["reservation_options"], action=res.get("action", "cancel")
        )
        return Command(goto=END, update=reply(res, text_out))

    # ---------------------------------------------------------------------------------------
    @contained("reservation.collect_info", goto=END)
    def collect_info(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        action = res.get("action") or "create"
        missing = [k for k in ("patient_name", "phone") if not res.get(k)]
        if action == "create" and not res.get("symptoms") and not res.get("preferred_doctor"):
            missing.append("symptoms")
        if missing:
            res.update(
                step="collect_info", status="need_symptoms" if missing == ["symptoms"] else "missing_info"
            )
            return Command(goto=END, update=reply(res, fmt.ask_missing_info(missing, action=action)))
        return Command(
            goto="recommend" if action == "create" else "lookup_reservations", update={"reservation": res}
        )

    # ---------------------------------------------------------------------------------------
    @contained("reservation.recommend", goto=END)
    def recommend(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        excluded = list(res.get("excluded_doc_ids") or [])
        previous = res.get("recommendation")
        department = (previous.get("departments") or [None])[0] if (excluded and previous) else None
        preferred = res.get("preferred_doctor")

        if previous and not excluded and not preferred and previous.get("doctors"):
            rec = previous  # just recommended for the same symptoms; don't pay twice
        else:
            rec = deps.recommender.recommend(
                res.get("symptoms") or [],
                text=prompt_safe(state.get("user_query") or ""),
                preferred_doctor=preferred,
                department=department,
                exclude_doc_ids=excluded,
            ).model_dump(mode="json")
        doctors = rec.get("doctors") or []
        notice = None
        if preferred:
            match = next((d for d in doctors if d["name"] == preferred), None)
            if match:
                res.update(recommendation=rec, selected_doctor=doctor_option(match), selected_slot=None)
                return Command(goto="offer_slots", update={"reservation": res})
            res["preferred_doctor"] = None
            if not res.get("symptoms"):
                res.update(step="collect_info", status="need_symptoms")
                text_out = (
                    f"{preferred} 의료진은 지금 예약을 받을 수 없어요. 증상을 알려주시면 맞는 의료진을 안내해 드릴게요.\n\n"
                    + fmt.ask_missing_info(["symptoms"])
                )
                return Command(goto=END, update=reply(res, text_out))
            notice = f"{preferred} 의료진은 지금 예약을 받을 수 없어서 다른 의료진을 안내해 드릴게요."

        if not doctors:
            if excluded and res.get("doctor_options"):
                res.update(excluded_doc_ids=[], step="choose_doctor", status="need_doctor_selection")
                text_out = fmt.format_doctor_options(
                    res["doctor_options"],
                    intro="같은 진료과에 더 안내해 드릴 의료진이 없어요. 아래에서 선택해 주세요.",
                )
                return Command(goto=END, update=reply(res, text_out))
            res.update(symptoms=[], recommendation=None, step="collect_info", status="need_symptoms")
            text_out = "말씀하신 증상에 맞는 의료진을 찾지 못했어요. 증상을 조금 더 자세히 알려주시겠어요?"
            return Command(goto=END, update=reply(res, text_out))

        options = [doctor_option(d) for d in doctors[:MAX_DOCTOR_OPTIONS]]
        res.update(
            recommendation=rec, doctor_options=options, step="choose_doctor", status="need_doctor_selection"
        )
        if excluded:
            intro = "같은 진료과의 다른 의료진이에요. 원하시는 의료진의 번호를 선택해 주세요."
        else:
            depts = " / ".join(rec.get("departments") or [])
            symptoms = ", ".join(res.get("symptoms") or [])
            intro = f"말씀하신 증상({symptoms})에는 {depts} 진료를 권해 드려요. 원하시는 의료진의 번호를 선택해 주세요."
        text_out = fmt.format_doctor_options(options, intro=intro)
        if not excluded:
            text_out += "\n\n" + DISCLAIMER
        update = reply(res, text_out)
        if notice:
            update["notice"] = notice
        return Command(goto=END, update=update)

    # ---------------------------------------------------------------------------------------
    @contained("reservation.offer_slots", goto=END)
    def offer_slots(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        doctor = res.get("selected_doctor")
        if not doctor:
            return Command(goto="recommend", update={"reservation": res})
        now = deps.clock.now()
        horizon = deps.settings.slot_horizon_days
        slots = repo.upcoming_slots(
            [doctor["doc_id"]], after=now, before=now + timedelta(days=horizon), limit=200
        )
        if not slots:
            res["excluded_doc_ids"] = sorted({*(res.get("excluded_doc_ids") or []), doctor["doc_id"]})
            res.update(selected_doctor=None, preferred_doctor=None)
            notice = f"{doctor['name']} 의료진은 {horizon}일 안에 예약 가능한 시간이 없어요."
            return Command(goto="recommend", update={"reservation": res, "notice": notice})

        pref = DatePreference.model_validate(res["date_pref"]) if res.get("date_pref") else DatePreference()
        window = window_from_json(res.get("time_window"))
        use_pref = not pref.is_empty or (window is not None and not window.is_empty)
        matched = [s for s in slots if slot_matches(s.start, pref, window)] if use_pref else slots
        target = min(pref.dates) if pref.dates else pref.after
        notice = None
        if matched:
            shown = matched[:MAX_SLOT_OPTIONS]
        elif target:
            # Nothing fits: offer the open times *closest to the requested date*, not simply the earliest.
            closest = sorted(slots, key=lambda s: (abs((s.start.date() - target).days), s.start))
            shown = sorted(closest[:MAX_SLOT_OPTIONS], key=lambda s: s.start)
            if target >= (now + timedelta(days=horizon)).date():
                notice = f"예약은 오늘부터 {horizon}일 안의 일정만 잡을 수 있어요."
        else:
            shown = slots[:MAX_SLOT_OPTIONS]
        options = [slot_option(s) for s in shown]
        res.update(
            slot_options=options, selected_slot=None, step="choose_slot", status="need_schedule_selection"
        )
        text_out = fmt.format_slot_options(
            doctor,
            options,
            preference=describe_preference(pref, window) if use_pref else None,
            preference_matched=bool(matched),
        )
        update = reply(res, text_out)
        if notice:
            update["notice"] = notice
        return Command(goto=END, update=update)

    # ---------------------------------------------------------------------------------------
    @contained("reservation.confirm_booking", goto=END)
    def confirm_booking(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        attempt = int(res.get("confirm_attempts") or 0)
        summary = fmt.format_booking_summary(
            patient_name=res["patient_name"],
            phone=res["phone"],
            doctor=res["selected_doctor"],
            slot=res["selected_slot"],
            symptoms=res.get("symptoms") or [],
            replacing=res.get("target_reservation") if res.get("action") == "change" else None,
        )
        c = ask_confirmation(deps, "confirm_booking", summary, attempt)
        turn = confirmation_turn(c)
        res["confirm_attempts"] = 0
        if c.decision == "urgent":
            return urgent(res, c.assessment, turn)
        if c.decision == "yes":
            return Command(goto="book", update={**turn, "reservation": res})
        if c.decision == "unclear" and attempt == 0:
            res["confirm_attempts"] = 1  # ask once more, as a new superstep
            return Command(goto="confirm_booking", update={**turn, "reservation": res})
        res["selected_slot"] = None
        if c.decision == "change":
            store_date_preference(res, c.answer, deps.clock.today())
            notice = "예약을 확정하지 않았어요. 말씀하신 조건으로 다시 찾아볼게요."
            return Command(goto="offer_slots", update={**turn, "reservation": res, "notice": notice})
        res.update(step="choose_slot", status="need_schedule_selection")
        text_out = "예약을 확정하지 않았어요. 다른 시간을 고르시거나 '다른 의사'라고 말씀해 주세요.\n\n"
        text_out += fmt.format_slot_options(res["selected_doctor"], res.get("slot_options") or [])
        return Command(goto=END, update={**turn, **reply(res, text_out)})

    # ---------------------------------------------------------------------------------------
    @contained("reservation.book", goto=END)
    def book(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        slot, doctor = res["selected_slot"], res["selected_doctor"]
        patient = repo.find_patient(res["patient_name"], res["phone"]) or repo.create_patient(
            res["patient_name"], res["phone"], res.get("gender")
        )
        target = res.get("target_reservation") if res.get("action") == "change" else None
        start = datetime.fromisoformat(slot["start"])
        clash = [
            r
            for r in repo.list_reservations(patient.patient_id, active_only=True)
            if r.start == start and (not target or r.reservation_id != target["reservation_id"])
        ]
        if clash:
            res["selected_slot"] = None
            notice = f"{slot['label']}에는 이미 다른 예약이 있어요. 다른 시간을 골라 주세요."
            return Command(goto="offer_slots", update={"reservation": res, "notice": notice})

        result = repo.book_slot(
            slot_id=slot["slot_id"], patient=patient, symptoms=res.get("symptoms") or [], now=deps.clock.now()
        )
        if not result.ok or result.reservation is None:
            if result.reason in ("slot_taken", "slot_in_past", "slot_not_found"):
                res["selected_slot"] = None
                notice = "방금 선택하신 시간은 마감되었어요. 다른 시간을 골라 주세요."
                return Command(goto="offer_slots", update={"reservation": res, "notice": notice})
            raise RepositoryError(f"booking failed: {result.reason}")

        # The booking is written. From here on nothing may turn it into a generic error message.
        booking = reservation_option(result.reservation, doctor)
        replaced, cancel_failed = False, False
        if target:
            try:
                replaced = repo.cancel_reservation(target["reservation_id"], patient_id=patient.patient_id)
            except Exception:
                logger.exception("change: new booking written but cancelling the old one failed")
            cancel_failed = not replaced
        res.update(
            last_booking=booking,
            step="done",
            status="change_partial" if cancel_failed else "completed",
            doctor_options=[],
            slot_options=[],
            selected_slot=None,
            target_reservation=target if cancel_failed else None,
            reservation_options=[],
            excluded_doc_ids=[],
        )
        text_out = fmt.format_booking_success(
            booking, hospital_name=deps.hospital.name, replaced=replaced, demo=deps.demo
        )
        if cancel_failed:
            text_out += (
                f"\n\n⚠️ 다만 기존 예약({target['label']})을 취소하지 못해 두 예약이 모두 남아 있어요. "
                "'예약 취소'라고 말씀해 주시면 기존 예약을 취소해 드릴게요."
            )
        return Command(goto=END, update=reply(res, text_out))

    # ---------------------------------------------------------------------------------------
    @contained("reservation.lookup_reservations", goto=END)
    def lookup_reservations(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        action = res.get("action") or "check"
        patient = repo.find_patient(res["patient_name"], res["phone"])
        if patient is None:
            res.update(patient_name=None, phone=None, step="collect_info", status="patient_not_found")
            text_out = (
                "입력하신 성함과 연락처가 함께 일치하는 환자 정보를 찾지 못했어요. "
                "성함과 휴대폰 번호를 다시 확인해 주세요."
            )
            return Command(goto=END, update=reply(res, text_out))

        now = deps.clock.now()
        if action == "rebook":
            # "지난번 선생님": the latest visit that actually took place (not a cancelled or future one)
            history = repo.list_reservations(patient.patient_id, active_only=False)
            visits = [r for r in history if r.status == "확정" and r.start <= now] or history
            doctor = doctor_by_id(visits[0].doc_id) if visits else None
            if doctor is None or not doctor.available:
                res.update(action="create")
                notice = "이전 진료 의료진으로 예약할 수 없어서 새 예약으로 도와드릴게요."
                return Command(goto="collect_info", update={"reservation": res, "notice": notice})
            res.update(selected_doctor=doctor_option(doctor, "이전 진료 의료진"), selected_slot=None)
            return Command(goto="offer_slots", update={"reservation": res})

        upcoming = [r for r in repo.list_reservations(patient.patient_id, active_only=True) if r.start > now]
        upcoming.sort(key=lambda r: r.start)
        options = [reservation_option(r, doctor_by_id(r.doc_id)) for r in upcoming]

        if action == "check":
            res.update(
                step="done",
                status="found_reservations" if options else "no_reservations",
                reservation_options=options,
            )
            return Command(
                goto=END, update=reply(res, fmt.format_reservations(options, patient_name=patient.name))
            )

        if not options:
            res.update(step="done", status="no_reservations")
            verb = "취소" if action == "cancel" else "변경"
            return Command(goto=END, update=reply(res, f"{verb}할 수 있는 예정된 예약이 없어요."))
        if len(options) == 1:
            res["target_reservation"] = options[0]
            if action == "cancel":
                return Command(goto="confirm_cancel", update={"reservation": res})
            doctor = doctor_by_id(options[0]["doc_id"])
            res["selected_doctor"] = doctor_option(doctor, "기존 예약 의료진") if doctor else None
            notice = f"{options[0]['label']} 예약을 다른 시간으로 변경할게요."
            return Command(goto="offer_slots", update={"reservation": res, "notice": notice})
        res.update(
            reservation_options=options, step="choose_reservation", status="need_reservation_selection"
        )
        return Command(goto=END, update=reply(res, fmt.format_reservation_choice(options, action=action)))

    # ---------------------------------------------------------------------------------------
    @contained("reservation.confirm_cancel", goto=END)
    def confirm_cancel(state: HospitalReservationState) -> Command[Next]:
        res = dict(state["reservation"])
        target = res["target_reservation"]
        attempt = int(res.get("confirm_attempts") or 0)
        c = ask_confirmation(deps, "confirm_cancel", fmt.format_cancel_summary(target), attempt)
        turn = confirmation_turn(c)
        res["confirm_attempts"] = 0
        if c.decision == "urgent":
            return urgent(res, c.assessment, turn)
        if c.decision == "unclear" and attempt == 0:
            res["confirm_attempts"] = 1
            return Command(goto="confirm_cancel", update={**turn, "reservation": res})
        res.update(step="done", target_reservation=None, reservation_options=[])
        if c.decision != "yes":
            res["status"] = "cancel_declined"
            text_out = "예약을 취소하지 않았어요. 기존 예약은 그대로 유지돼요."
            return Command(goto=END, update={**turn, **reply(res, text_out)})
        patient = repo.find_patient(res["patient_name"], res["phone"])
        ok = bool(patient) and repo.cancel_reservation(
            target["reservation_id"], patient_id=patient.patient_id
        )  # type: ignore[union-attr]
        res["status"] = "cancelled" if ok else "cancel_failed"
        text_out = (
            f"✅ {target['label']} 예약이 취소되었어요."
            if ok
            else "예약을 취소하지 못했어요. 잠시 후 다시 시도해 주세요."
        )
        return Command(goto=END, update={**turn, **reply(res, text_out)})

    # ---------------------------------------------------------------------------------------
    def abort(state: HospitalReservationState) -> dict:
        old = state.get("reservation") or {}
        res = dict(new_reservation("create"))
        res.update({k: old.get(k) for k in IDENTITY_KEYS if old.get(k)}, status="aborted")
        return reply(res, "예약 진행을 멈췄어요. 필요하시면 언제든 다시 말씀해 주세요.")

    g = StateGraph(HospitalReservationState)
    everything = (
        "collect_info",
        "recommend",
        "offer_slots",
        "confirm_booking",
        "lookup_reservations",
        "confirm_cancel",
        "abort",
        END,
    )
    g.add_node("interpret", interpret, destinations=everything)
    g.add_node("collect_info", collect_info, destinations=("recommend", "lookup_reservations", END))
    g.add_node("recommend", recommend, destinations=("offer_slots", END))
    g.add_node("offer_slots", offer_slots, destinations=("recommend", END))
    g.add_node(
        "confirm_booking", confirm_booking, destinations=("book", "confirm_booking", "offer_slots", END)
    )
    g.add_node("book", book, destinations=("offer_slots", END))
    g.add_node(
        "lookup_reservations",
        lookup_reservations,
        destinations=("collect_info", "offer_slots", "confirm_cancel", END),
    )
    g.add_node("confirm_cancel", confirm_cancel, destinations=("confirm_cancel", END))
    g.add_node("abort", abort)
    g.add_edge(START, "interpret")
    g.add_edge("abort", END)
    return g.compile(name="reservation_agent")

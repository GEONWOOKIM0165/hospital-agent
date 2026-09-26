"""Regression tests for the confirmed findings of the final multi-lens review."""

from __future__ import annotations

import openai
import pytest

from main.nlu.schemas import StepReply
from main.services.conversation import ConversationService
from tests.fakes import ScriptedStructuredLLM
from tests.graph.test_conversation_flows import NAME, PHONE, reach_confirmation, reservations_of


def book_one(svc: ConversationService, sid: str = "s1") -> None:
    reach_confirmation(svc, sid)
    assert "완료" in svc.send(sid, "예").response


def ask_cancel(svc: ConversationService, sid: str = "s1"):
    t = svc.send(sid, "예약 취소하고 싶어요")
    assert t.pending_confirmation and "취소할까요" in t.response
    return t


# --- confirmation semantics ---------------------------------------------------------------
@pytest.mark.parametrize(
    "answer", ["취소하지 말아주세요", "아니 취소하지 마세요", "잠깐만요", "취소 안 할래요"]
)
def test_refusal_at_cancel_confirmation_never_cancels(service, repo, answer):
    book_one(service)
    ask_cancel(service)
    t = service.send("s1", answer)
    assert "유지돼요" in t.response
    assert len(reservations_of(repo)) == 1


def test_ambiguous_okay_at_cancel_confirmation_asks_again(service, repo):
    book_one(service)
    ask_cancel(service)
    t = service.send("s1", "괜찮아요")
    assert t.pending_confirmation and "알아듣지 못했어요" in t.response
    assert len(reservations_of(repo)) == 1


def test_yes_with_a_change_request_does_not_book_the_old_slot(service, repo):
    reach_confirmation(service)
    t = service.send("s1", "네, 근데 오후 3시 이후로 바꿔 주세요")
    assert reservations_of(repo) == []
    assert t.reservation["step"] == "choose_slot"
    offered = [ln for ln in t.response.splitlines() if ln[:2].rstrip(".").isdigit()]
    assert offered and all(int(ln.split()[-1].split(":")[0]) >= 15 for ln in offered)


def test_second_confirmation_attempt_never_reinterprets_the_first_answer(make_service, repo):
    """A failed/flaky LLM call on an unclear first answer must not decide the booking later."""

    class FlakyThenYes(ScriptedStructuredLLM):
        def invoke(self, schema, messages, *, role="chat"):
            if schema is StepReply:
                self.calls.append(type("C", (), {"schema": schema, "text": str(messages[-1].content)})())
                if len([c for c in self.calls if c.schema is StepReply]) == 1:
                    raise openai.APITimeoutError(request=None)  # type: ignore[arg-type]
                return StepReply(action="confirm_yes", option_number=None, doctor_name=None, date_text=None)
            raise openai.APIConnectionError(request=None)  # router/extraction fall back to rules

    llm = FlakyThenYes()
    svc = make_service(llm=llm)
    reach_confirmation(svc)
    t = svc.send("s1", "그 시간으로 잡아줘")
    assert t.pending_confirmation and "알아듣지 못했어요" in t.response
    t = svc.send("s1", "아니오")
    assert reservations_of(repo) == []
    step_calls = [c.text for c in llm.calls if c.schema is StepReply]
    assert step_calls == ["그 시간으로 잡아줘"]  # classified once, never replayed


def test_confirmation_turn_reports_its_own_safety_level(service, repo):
    reach_confirmation(service)
    t = service.send("s1", "갑자기 가슴이 너무 아프고 숨이 안 쉬어져요")
    assert t.kind == "emergency" and t.safety_level == "emergency"
    assert reservations_of(repo) == []


def test_confirmation_question_is_recorded_once(service):
    reach_confirmation(service)
    service.send("s1", "예")
    history = [h["content"] for h in service.history("s1")]
    assert sum("확정할까요" in h for h in history) == 1


# --- symptoms / doctors mid-flow ----------------------------------------------------------
def test_symptom_added_while_choosing_a_slot_keeps_the_flow(service, repo):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    service.send("s1", "1번")
    t = service.send("s1", "2번이요 그리고 허리도 아파요")
    assert t.error is None and t.pending_confirmation
    assert any("허리" in s for s in t.reservation["symptoms"])


def test_new_symptoms_at_doctor_choice_refresh_the_shown_list(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    t = service.send("s1", "아 그리고 머리가 아프고 어지러워요")
    assert t.reservation["step"] == "choose_doctor" and "신경과" in t.response
    first_shown = next(ln for ln in t.response.splitlines() if ln.startswith("1. "))
    t = service.send("s1", "1번")
    assert t.reservation["doctor"]["name"] in first_shown  # "1번" = the list the user just saw


def test_asking_for_a_doctor_by_name_while_choosing_a_slot_switches_doctor(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    service.send("s1", "1번")  # 김도윤
    t = service.send("s1", "박지훈 선생님으로 바꿔 주세요")
    assert t.reservation["step"] == "choose_slot" and t.reservation["doctor"]["name"] == "박지훈"


def test_unknown_doctor_request_is_acknowledged(service):
    service.send("s1", "예약하고 싶어요")
    t = service.send("s1", f"{NAME} {PHONE} 무릎이 아파요 김철수 선생님으로 해 주세요")
    assert "김철수 의료진은 저희 병원에서 찾을 수 없어요" in t.response


def test_hospital_info_question_mid_booking_is_answered(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    service.send("s1", "1번")
    t = service.send("s1", "월요일에도 진료하나요?")
    assert t.kind == "info"
    assert t.reservation["step"] == "choose_slot"


# --- booking integrity -----------------------------------------------------------------------
def test_same_patient_cannot_hold_two_bookings_at_the_same_time(service, repo, clock):
    book_one(service)
    first = reservations_of(repo)[0]
    # another available doctor with an open slot at exactly the same time
    others = [d for d in repo.find_doctors() if d.available and d.doc_id != first.doc_id]
    slot = next(
        s
        for d in others
        for s in repo.upcoming_slots([d.doc_id], after=clock.now(), limit=200)
        if s.start == first.start
    )
    service.send("s2", "예약하고 싶어요")
    service.send("s2", f"{NAME} {PHONE} 무릎이 아파요 {slot.doctor_name} 선생님으로요")
    t = service.send("s2", f"{first.start.month}월 {first.start.day}일 {first.start:%H}시 {first.start:%M}분")
    number = next(
        ln.split(".")[0] for ln in t.response.splitlines() if ln.endswith(first.start.strftime("%H:%M"))
    )
    assert service.send("s2", f"{number}번").pending_confirmation
    t = service.send("s2", "예")
    assert "이미 다른 예약이 있어요" in t.response
    assert len(reservations_of(repo)) == 1


def test_change_with_failed_cancel_reports_both_reservations(make_service, repo):
    class NoCancelRepo:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def cancel_reservation(self, *args, **kwargs):
            raise RuntimeError("storage down")

    svc = make_service(repository=NoCancelRepo(repo))
    book_one(svc)
    svc.send("s1", "예약 날짜를 변경하고 싶어요")
    svc.send("s1", "3번")
    t = svc.send("s1", "예")
    assert t.error is None
    assert t.reservation["status"] == "change_partial"
    assert "두 예약이 모두 남아 있어요" in t.response
    assert len(reservations_of(repo)) == 2


def test_far_future_date_explains_the_booking_window(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    service.send("s1", "1번")
    t = service.send("s1", "12월 20일로 해 주세요")
    assert "14일 안의 일정만" in t.response


# --- small UX / API contract items ------------------------------------------------------------
def test_thanks_gets_a_closing_line(service):
    t = service.send("s1", "감사합니다")
    assert t.kind == "greeting" and "천만에요" in t.response


def test_demo_mode_says_the_booking_is_not_real(service):
    reach_confirmation(service)
    assert "데모 모드" in service.send("s1", "예").response


def test_v1_wrappers_do_not_share_a_default_thread(monkeypatch, make_service):
    import main.langgraph_workflow as wf

    svc = make_service()
    monkeypatch.setattr(wf, "_service", svc)
    wf.run_hospital_reservation(f"예약 확인해 주세요 {NAME} {PHONE}")
    other = wf.run_hospital_reservation("예약 확인해 주세요")
    assert other["reservation_info"].get("patient_name") is None  # nothing leaked from the first caller
    last = wf.run_continuous_reservation_flow(["안녕하세요", "감사합니다"])
    assert isinstance(last, dict) and len(last["turns"]) == 2 and "routing_info" in last


def test_symptom_correction_replaces_the_earlier_complaint(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 어깨가 아파요")
    t = service.send("s1", "아 어깨 말고 사실 손목이 저려요")
    assert t.reservation["symptoms"] and all("어깨" not in s for s in t.reservation["symptoms"])


def test_llm_misfiled_patient_name_as_doctor_is_recovered(make_service):
    from main.nlu.schemas import PatientSlots, RouteDecision

    llm = ScriptedStructuredLLM()
    llm.on(
        RouteDecision,
        RouteDecision(
            intent="reservation",
            action="create",
            symptoms=["무릎 통증"],
            info_topic=None,
            continues_current_step=False,
            confidence=0.9,
        ),
    )
    llm.on(
        PatientSlots,
        PatientSlots(
            name=None,
            phone=None,
            gender=None,
            symptoms=["무릎 통증"],
            preferred_doctor="권율",
            date_text=None,
        ),
    )
    svc = make_service(llm=llm)
    t = svc.send("s1", "권율 010-1717-2828 무릎이 아파서 예약할게요")
    assert t.reservation["patient_name"] == "권*"
    assert t.reservation["step"] == "choose_doctor"

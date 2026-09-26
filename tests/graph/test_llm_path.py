"""Graph behaviour on the LLM path, with a scripted fake at the StructuredLLM port."""

from __future__ import annotations

from main.nlu.schemas import PatientSlots, RouteDecision, SafetyReview, StepReply
from main.repository.memory_repo import InMemoryRepository
from tests.fakes import ScriptedStructuredLLM


def route(intent="reservation", action="create", symptoms=(), cont=False, topic=None):
    return RouteDecision(
        intent=intent,
        action=action,
        symptoms=list(symptoms),
        info_topic=topic,
        continues_current_step=cont,
        confidence=0.9,
    )


def slots(name=None, phone=None, symptoms=(), doctor=None, date_text=None):
    return PatientSlots(
        name=name,
        phone=phone,
        gender=None,
        symptoms=list(symptoms),
        preferred_doctor=doctor,
        date_text=date_text,
    )


def test_llm_extracts_name_rules_cannot_and_phone_never_reaches_the_llm(
    make_service, repo: InMemoryRepository
):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(symptoms=["무릎 시큰거림"]), when="무릎")
    llm.on(PatientSlots, slots(symptoms=["무릎 시큰거림"]), when="무릎")
    llm.on(RouteDecision, route(cont=True), when="번호는")
    llm.on(PatientSlots, slots(name="김철수"), when="번호는")
    svc = make_service(llm=llm)

    svc.send("s1", "무릎이 시큰거려서 진료 받고 싶은데요")
    t = svc.send("s1", "김철수고 번호는 010 9876 5432예요")
    assert t.reservation["step"] == "choose_doctor"
    assert t.reservation["patient_name"] == "김*수" and t.reservation["phone"] == "010-****-5432"

    assert llm.calls_for(RouteDecision)[0].role == "router"
    for call in llm.calls:
        assert "9876" not in call.text and "5432" not in call.text  # redacted before any LLM call


def test_llm_output_cannot_write_arbitrary_fields(make_service):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route())
    llm.on(PatientSlots, slots(name="예약", symptoms=[]))  # not a name: must be ignored
    svc = make_service(llm=llm)
    t = svc.send("s1", "예약하고 싶어요")
    assert t.reservation["patient_name"] is None
    assert t.reservation["step"] == "collect_info"


def test_router_failure_falls_back_to_rules(make_service):
    llm = ScriptedStructuredLLM()  # no rules at all: every call raises LLMResponseError
    svc = make_service(llm=llm)
    t = svc.send("s1", "진료시간 알려주세요")
    assert t.kind == "info"
    assert t.route["source"] == "rules"


def test_router_flagged_emergency_paraphrase_short_circuits(make_service, repo):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(intent="emergency", action="none"))
    svc = make_service(llm=llm)
    t = svc.send("s1", "아버지가 식은땀을 흘리며 쓰러지셨는데 반응이 이상해요")
    assert t.kind == "emergency" and "119" in t.response
    assert repo.find_patient("홍길동", "010-1234-5678") is None


def test_step_reply_from_llm_selects_by_description(make_service, repo):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(symptoms=["무릎 통증"]), when="무릎")
    llm.on(PatientSlots, slots(name="홍길동", symptoms=["무릎 통증"]), when="무릎")
    llm.on(RouteDecision, route(cont=True), when="센터장")
    llm.on(StepReply, StepReply(action="select_option", option_number=1, doctor_name=None, date_text=None))
    svc = make_service(llm=llm)
    svc.send("s1", "홍길동 010-1234-5678 무릎이 아파서 예약하고 싶어요")
    t = svc.send("s1", "센터장님으로 해주세요")
    assert t.reservation["step"] == "choose_slot"
    assert t.reservation["doctor"]["name"] == "김도윤"


def test_step_reply_out_of_range_from_llm_is_ignored(make_service):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(symptoms=["무릎 통증"]), when="무릎")
    llm.on(PatientSlots, slots(name="홍길동", symptoms=["무릎 통증"]), when="무릎")
    llm.on(RouteDecision, route(cont=True), when="아무")
    llm.on(StepReply, StepReply(action="select_option", option_number=9, doctor_name=None, date_text=None))
    svc = make_service(llm=llm)
    svc.send("s1", "홍길동 010-1234-5678 무릎이 아파서 예약하고 싶어요")
    t = svc.send("s1", "아무나요")
    assert t.reservation["step"] == "choose_doctor"
    assert "번호로 선택" in t.response


def test_booking_right_after_a_recommendation_reuses_it(make_service):
    # The router sees history and may repeat the earlier symptoms for "그럼 예약할게요";
    # the flow must still carry the recommendation over instead of asking for symptoms again.
    llm = ScriptedStructuredLLM()
    llm.on(
        RouteDecision, route(intent="symptom_doctor", action="none", symptoms=["무릎 통증"]), when="어느 과"
    )
    llm.on(RouteDecision, route(symptoms=["무릎 통증"]), when="그럼 예약")
    llm.on(PatientSlots, slots(), when="그럼 예약")
    llm.on(RouteDecision, route(cont=True), when="010")
    llm.on(PatientSlots, slots(name="한서준"), when="010")
    svc = make_service(llm=llm)
    t = svc.send("s1", "무릎이 아픈데 어느 과로 가야 하나요?")
    assert t.kind == "recommendation"
    t = svc.send("s1", "그럼 예약하고 싶어요")
    assert t.reservation["symptoms"] == ["무릎 통증"]
    t = svc.send("s1", "한서준 010-1122-3344")
    assert t.reservation["step"] == "choose_doctor"


def test_router_alarm_overruled_by_safety_review_routes_normally(make_service):
    # Hyperbole at a spine clinic: the router over-reacts, the focused review says "none".
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(intent="emergency", action="none"))
    llm.on(SafetyReview, SafetyReview(level="none", reason="과장 표현"))
    svc = make_service(llm=llm)
    t = svc.send("s1", "허리가 끊어질 것 같아요")
    assert t.kind == "recommendation" and "119" not in t.response
    assert t.route["safety_review"] == "none" and t.route["source"] == "llm-review+rules"


def test_router_alarm_confirmed_by_review_sends_emergency_message(make_service):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(intent="emergency", action="none"))
    llm.on(SafetyReview, SafetyReview(level="emergency", reason="의식 저하"))
    svc = make_service(llm=llm)
    t = svc.send("s1", "할머니가 말을 걸어도 대답을 잘 못 하세요")
    assert t.kind == "emergency" and "119" in t.response


def test_router_crisis_leads_to_crisis_line_not_119(make_service):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(intent="crisis", action="none"))
    llm.on(SafetyReview, SafetyReview(level="crisis", reason="자해 생각"))
    svc = make_service(llm=llm)
    t = svc.send("s1", "요즘은 모든 걸 정리하고 싶다는 생각만 들어요")
    assert t.kind == "crisis" and "109" in t.response


def test_step_cue_beats_router_switching_flows(make_service):
    llm = ScriptedStructuredLLM()
    llm.on(RouteDecision, route(symptoms=["무릎 통증"]), when="무릎")
    llm.on(PatientSlots, slots(name="홍길동", symptoms=["무릎 통증"]), when="무릎")
    llm.on(RouteDecision, route(cont=True), when="1번")
    # the router misreads "다른 시간으로 변경" as a new change-reservation request
    llm.on(RouteDecision, route(action="change"), when="변경")
    svc = make_service(llm=llm)
    svc.send("s1", "홍길동 010-1234-5678 무릎이 아파서 예약하고 싶어요")
    svc.send("s1", "1번")
    t = svc.send("s1", "다른 시간으로 변경해주세요")
    assert t.reservation["action"] == "create" and t.reservation["step"] == "choose_slot"

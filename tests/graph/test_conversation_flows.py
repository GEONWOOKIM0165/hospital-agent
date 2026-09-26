"""End-to-end conversation tests through the compiled graph (degraded mode: no LLM).

Every test drives the public ConversationService exactly like the CLI/API do, with the
checkpointer keeping state between turns and the in-memory sample hospital as database.
"""

from __future__ import annotations

from main.repository.memory_repo import InMemoryRepository
from main.services.conversation import ConversationService

NAME, PHONE = "홍길동", "010-1234-5678"


def reservations_of(repo: InMemoryRepository, name: str = NAME, phone: str = PHONE):
    patient = repo.find_patient(name, phone)
    return repo.list_reservations(patient.patient_id) if patient else []


def reach_confirmation(svc: ConversationService, sid: str = "s1"):
    t = svc.send(sid, "예약하고 싶어요")
    assert t.reservation["step"] == "collect_info"
    t = svc.send(sid, f"{NAME} {PHONE} 무릎이 아파요")
    assert t.reservation["step"] == "choose_doctor"
    assert "정형외과" in t.response
    t = svc.send(sid, "1번")
    assert t.reservation["step"] == "choose_slot"
    t = svc.send(sid, "2번")
    assert t.pending_confirmation
    return t


def test_graph_exposes_v1_node_names_plus_new_ones(service):
    nodes = set(service.graph.get_graph().nodes)
    assert {"manager_agent", "reservation_agent", "rag_agent", "response_generation"} <= nodes  # v1 invariant
    assert {"safety_guard", "hospital_info"} <= nodes


def test_booking_happens_only_after_explicit_confirmation(service, repo):
    t = reach_confirmation(service)
    assert "확정할까요" in t.response and t.options == ["예", "아니오"]
    assert reservations_of(repo) == []  # nothing written while waiting at interrupt()

    t = service.send("s1", "예")
    assert not t.pending_confirmation
    assert "완료" in t.response
    assert t.reservation["step"] == "done" and t.reservation["status"] == "completed"
    booked = reservations_of(repo)
    assert len(booked) == 1 and booked[0].doctor_name == t.reservation["last_booking"]["doctor_name"]


def test_confirmation_question_and_answer_are_kept_in_history(service):
    reach_confirmation(service)
    service.send("s1", "예")
    history = service.history("s1")
    assert [h["role"] for h in history[-3:]] == ["assistant", "user", "assistant"]
    assert "확정할까요" in history[-3]["content"] and history[-2]["content"] == "예"
    # every user message got exactly one answer, in order (add_messages reducer)
    roles = [h["role"] for h in history]
    assert roles == ["user", "assistant"] * (len(roles) // 2)


def test_declining_confirmation_writes_nothing_and_returns_to_slots(service, repo):
    reach_confirmation(service)
    t = service.send("s1", "아니요")
    assert reservations_of(repo) == []
    assert t.reservation["step"] == "choose_slot"
    assert "확정하지 않았어요" in t.response


def test_unclear_confirmation_is_asked_again_then_treated_as_no(service, repo):
    reach_confirmation(service)
    t = service.send("s1", "음 글쎄요")
    assert t.pending_confirmation and "알아듣지 못했어요" in t.response
    t = service.send("s1", "잘 모르겠네")
    assert not t.pending_confirmation
    assert reservations_of(repo) == []


def test_emergency_at_confirmation_never_books(service, repo):
    reach_confirmation(service)
    t = service.send("s1", "갑자기 가슴이 너무 아프고 숨이 안 쉬어져요")
    assert t.kind == "emergency" and "119" in t.response
    assert reservations_of(repo) == []
    assert t.reservation["step"] == "idle"


def test_emergency_first_message_short_circuits_before_routing(service, repo):
    t = service.send("s2", "한쪽 팔다리에 힘이 빠지고 말이 어눌해졌어요 예약해 주세요")
    assert t.kind == "emergency" and "119" in t.response
    assert t.route is None  # manager/router never ran
    assert repo.find_patient(NAME, PHONE) is None


def test_hospital_info_mid_flow_keeps_reservation_progress(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    t = service.send("s1", "월요일에 쉬나요?")
    assert t.kind == "info" and "월요일" in t.response
    assert t.reservation["step"] == "choose_doctor"
    t = service.send("s1", "1번")
    assert t.reservation["step"] == "choose_slot"


def test_other_doctor_stays_in_the_recommended_department(service):
    service.send("s1", "예약하고 싶어요")
    first = service.send("s1", f"{NAME} {PHONE} 무릎이 아파요").response
    t = service.send("s1", "다른 의사 보여주세요")
    assert t.reservation["step"] == "choose_doctor"
    assert "같은 진료과" in t.response
    assert "정형외과" in t.response and "내과" not in t.response
    assert first != t.response


def test_date_preference_filters_offered_slots(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    service.send("s1", "1번")  # 김도윤: Tue/Thu/Sat
    t = service.send("s1", "목요일 오후 3시 이후로요")
    offered = [line for line in t.response.splitlines() if line[:2].rstrip(".").isdigit()]
    assert offered, t.response
    assert all("(목)" in line for line in offered)
    assert all(int(line.split()[-1].split(":")[0]) >= 15 for line in offered)


def test_check_requires_both_name_and_phone_to_match(service, repo):
    reach_confirmation(service)
    service.send("s1", "예")
    t = service.send("s3", f"김철수 {PHONE} 예약 확인해 주세요")  # right phone, wrong name
    assert t.reservation["status"] == "patient_not_found"
    assert "찾지 못했어요" in t.response
    t = service.send("s4", f"{NAME} {PHONE} 예약 확인해 주세요")
    assert t.reservation["status"] == "found_reservations"
    assert "홍*동" in t.response and NAME not in t.response  # masked


def test_cancel_flow_asks_confirmation_then_cancels(service, repo):
    reach_confirmation(service)
    service.send("s1", "예")
    t = service.send("s1", "예약 취소해 주세요")
    assert t.pending_confirmation and "취소할까요" in t.response
    t = service.send("s1", "네")
    assert "취소되었어요" in t.response
    assert reservations_of(repo) == []  # active_only


def test_change_books_new_slot_and_cancels_old_one(service, repo):
    reach_confirmation(service)
    service.send("s1", "예")
    old = reservations_of(repo)[0]
    t = service.send("s1", "예약 날짜를 변경하고 싶어요")
    assert t.reservation["step"] == "choose_slot"
    t = service.send("s1", "3번")
    assert t.pending_confirmation and "변경 전 예약" in t.response
    service.send("s1", "예")
    active = reservations_of(repo)
    assert len(active) == 1 and active[0].reservation_id != old.reservation_id


def test_user_can_leave_the_flow_from_any_step(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    t = service.send("s1", "그만할래요")
    assert t.reservation["step"] == "idle" and "멈췄어요" in t.response
    t = service.send("s1", "진료시간 알려주세요")
    assert t.kind == "info"


def test_errors_are_not_sticky_across_turns(make_service, repo):
    class FlakyRepo:
        """Delegates to the real repository but fails exactly once on slot lookup."""

        def __init__(self, inner):
            self.inner, self.failed = inner, False

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def upcoming_slots(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("database hiccup")
            return self.inner.upcoming_slots(*args, **kwargs)

    svc = make_service(repository=FlakyRepo(repo))
    svc.send("s1", "예약하고 싶어요")
    svc.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    t = svc.send("s1", "1번")
    assert t.error == "internal_error" and "문제가 생겼어요" in t.response
    assert t.reservation["step"] == "choose_doctor"  # collected state survived the error
    t = svc.send("s1", "1번")
    assert t.error is None and t.reservation["step"] == "choose_slot"


def test_patient_sharing_a_doctors_name_is_not_read_as_preferred_doctor(service):
    # 홍길동 is also a (currently unavailable) doctor in the sample hospital.
    service.send("s1", "예약하고 싶어요")
    t = service.send("s1", f"{NAME} {PHONE} 무릎이 아파요")
    assert t.reservation["step"] == "choose_doctor"
    assert "예약을 받을 수 없어서" not in t.response


def test_symptom_question_recommends_then_booking_reuses_it(service):
    t = service.send("s1", "허리가 아프고 다리가 저린데 어느 과로 가야 하나요?")
    assert t.kind == "recommendation" and "신경외과" in t.response
    assert "진단이 아닌" in t.response  # disclaimer
    t = service.send("s1", "예약할게요")
    assert t.reservation["step"] == "collect_info" and t.reservation["symptoms"]
    t = service.send("s1", f"{NAME} {PHONE}")
    assert t.reservation["step"] == "choose_doctor" and "신경외과" in t.response


def test_sessions_are_isolated(service):
    service.send("a", "예약하고 싶어요")
    service.send("a", f"{NAME} {PHONE} 무릎이 아파요")
    t = service.send("b", "1번")
    assert t.reservation.get("step") in (None, "idle", "collect_info")
    assert service.snapshot("a")["reservation"]["step"] == "choose_doctor"


def test_yes_with_cancel_verb_confirms_a_cancellation(service, repo):
    # "네, 취소해주세요" answers "취소할까요?" with yes; v1-style yes/no rules read "취소" as no.
    reach_confirmation(service)
    service.send("s1", "예")
    service.send("s1", "예약 취소하고 싶어요")
    t = service.send("s1", "네, 취소해주세요")
    assert "취소되었어요" in t.response
    assert reservations_of(repo) == []


def test_negated_cancel_keeps_the_reservation(service, repo):
    reach_confirmation(service)
    service.send("s1", "예")
    service.send("s1", "예약 취소하고 싶어요")
    t = service.send("s1", "아니요 취소 안 할래요")
    assert "유지돼요" in t.response
    assert len(reservations_of(repo)) == 1


def test_user_can_stop_while_giving_identity(service):
    service.send("s1", "예약하고 싶어요")
    service.send("s1", f"{NAME} {PHONE}")
    t = service.send("s1", "그만할게요")
    assert t.reservation["step"] == "idle" and "멈췄어요" in t.response


def test_declined_doctor_is_not_taken_as_the_preferred_one(service):
    service.send("s1", "예약하고 싶어요")
    t = service.send("s1", f"{NAME} {PHONE} 무릎이 아파요, 김도윤 선생님 말고 다른 분으로요")
    assert t.reservation["step"] == "choose_doctor"
    assert t.reservation.get("doctor") is None


def test_unknown_preferred_doctor_without_symptoms_asks_for_symptoms(service):
    service.send("s1", "예약하고 싶어요")
    t = service.send("s1", f"{NAME} {PHONE} 홍길동 선생님께 진료 받고 싶어요")  # doctor 303 is unavailable
    assert t.reservation["step"] == "collect_info"
    assert "증상" in t.response and "찾지 못했어요" not in t.response

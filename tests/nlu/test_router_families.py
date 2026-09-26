"""Degraded-mode routing families: chat-speak bookings, availability questions, lookups without
the word 예약, hospital-service questions, animal patients and medical history.
Sentences are written for this file (not dataset rows)."""

from __future__ import annotations

import copy

import pytest
import yaml

from main.nlu.fallback_router import route_without_llm
from main.nlu.normalizers import LEXICON_PATH, load_lexicon, parse_lexicon


def _route(text: str, **kwargs) -> tuple[str, str, str | None]:
    d = route_without_llm(text, **kwargs)
    return d.intent, d.action, d.info_topic


# --- booking requests in chat-speak / availability with a concrete date -------------------------
@pytest.mark.parametrize(
    "text",
    [
        "예약 좀요",
        "예약 ㄱㄱ",
        "담주 수욜 진료 되나요",
        "낼 오전 자리 있어요?",
        "내일 진료 볼 수 있어요?",
        "다음 주 월요일 진료 가능해요?",
        "10월 15일 오후 진료 돼요?",
        "모레 3시에 진료 받을 수 있을까요",
    ],
)
def test_chat_speak_and_dated_availability_are_bookings(text):
    assert _route(text) == ("reservation", "create", None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("토요일 진료 돼요?", ("hospital_info", "none", "closed_days")),  # is the clinic open that day?
        ("일요일에도 진료 가능해요?", ("hospital_info", "none", "closed_days")),
        ("공휴일에도 진료 돼요?", ("hospital_info", "none", "closed_days")),
        ("예약 없이 가도 진료 받을 수 있나요?", ("hospital_info", "none", "other")),
        ("몇 시까지 진료해요?", ("hospital_info", "none", "hours")),
    ],
)
def test_availability_without_a_date_is_not_a_booking(text, expected):
    assert _route(text) == expected


def test_vague_availability_alone_scores_nothing():
    assert _route("진료 받을 수 있나요") == ("general", "none", None)


# --- lookups of an existing appointment without "예약 확인" ------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "내 진료 언제였죠?",
        "제가 언제 오기로 했죠?",
        "잡아 둔 거 확인",
        "잡아둔 거 확인해 주세요",
        "제가 예약한 날짜가 언제죠?",
        "다음 진료가 언제예요?",
        "잡힌 일정 좀 알려 주세요",
    ],
)
def test_lookups_without_the_word_reservation_are_checks(text):
    assert _route(text) == ("reservation", "check", None)


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("다음 진료 예약하고 싶어요", "create"),
        ("김도윤 선생님 진료 언제 있어요?", "create"),  # the doctor's availability, not my booking
        ("예약한 날짜 바꾸고 싶어요", "change"),
        ("잡아 둔 거 취소해 주세요", "cancel"),
        ("내일 가기로 했는데 못 갈 것 같아요", "cancel"),
        ("예약 날짜 잡아주세요", "create"),
    ],
)
def test_lookup_phrases_do_not_override_other_actions(text, action):
    assert _route(text) == ("reservation", action, None)


# --- hospital services -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "검사 결과 언제 나와요?",
        "혈액검사 할 수 있어요?",
        "비급여 항목 있나요?",
        "CT도 되나요?",
        "진료비 영수증 발급돼요?",
        "실손 청구 서류 뗄 수 있어요?",
        "입원 가능한가요?",
        "골밀도 검사도 해요?",
    ],
)
def test_service_questions_are_hospital_info(text):
    assert _route(text) == ("hospital_info", "none", "other")


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("무릎 아픈데 검사해야 하나요?", "symptom_doctor"),  # bare 검사 with a symptom
        ("MRI 예약하고 싶어요", "reservation"),
        ("건강검진 예약하고 싶어요", "reservation"),
        ("허리가 아파서 검사 받아 보고 싶어요", "symptom_doctor"),
        ("검사 결과 보고 예약할게요", "hospital_info"),  # the booking is deferred
    ],
)
def test_service_words_do_not_steal_other_intents(text, intent):
    assert route_without_llm(text).intent == intent


# --- animal patients -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "우리 강아지가 다리를 절어요",
        "고양이 눈이 부었어요",
        "우리 개가 토해요",
        "반려견이 밥을 안 먹어요",
        "냥이가 자꾸 토해요",
        "강아지 다리가 부었어요",
    ],
)
def test_animal_patients_are_general(text):
    decision = route_without_llm(text)
    assert (decision.intent, decision.symptoms) == ("general", [])


@pytest.mark.parametrize(
    ("text", "symptoms"),
    [
        ("강아지가 물어서 손이 부었어요", ["손 부기"]),  # the speaker was hurt
        ("강아지 발에 긁혀서 팔이 부었어요", ["팔 부기"]),
        ("강아지 산책하다 넘어져서 무릎이 아파요", ["부상", "무릎 통증"]),
        ("고양이 털 알레르기가 있어요", ["알레르기"]),
        ("울 애기가 열이 나요", ["발열"]),
        ("강아지 키우는데 허리가 아파요", ["허리 통증"]),
    ],
)
def test_animals_that_are_not_the_patient(text, symptoms):
    decision = route_without_llm(text)
    assert (decision.intent, decision.symptoms) == ("symptom_doctor", symptoms)


# --- medical history ----------------------------------------------------------------------------------
def test_history_is_a_medical_question_without_current_symptoms():
    decision = route_without_llm("10년 전에 무릎 수술을 했어요")
    assert (decision.intent, decision.symptoms) == ("symptom_doctor", [])


def test_itch_look_alike_is_not_a_symptom_in_routing():
    decision = route_without_llm("모레 아침 9시에 무릎 때문에 가려고요")
    assert "무릎 가려움" not in decision.symptoms


# --- step continuation keeps working -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "step"),
    [
        ("김도윤 선생님 말고 다른 분", "choose_doctor"),
        ("담주 수욜이요", "choose_slot"),
        ("낼 오전", "choose_slot"),
    ],
)
def test_colloquial_answers_continue_the_step(text, step):
    decision = route_without_llm(text, active_step=step, active_action="create")
    assert decision.continues_current_step and (decision.intent, decision.action) == ("reservation", "create")


# --- lexicon validation for the new sections -------------------------------------------------------
def test_new_lexicon_sections_have_no_single_syllable_phrase():
    lex = load_lexicon()
    for group in (lex.availability, lex.symptom_decoys, lex.non_human_patients, lex.harm_to_speaker):
        assert group and all(len(p.replace(" ", "")) >= 2 for p in group)


@pytest.mark.parametrize(
    "path",
    [("availability",), ("patients", "non_human"), ("patients", "harm_to_speaker"), ("symptoms", "decoys")],
)
def test_new_lexicon_sections_reject_single_syllables(path):
    with open(LEXICON_PATH, encoding="utf-8") as f:
        data = copy.deepcopy(yaml.safe_load(f))
    node = data
    for key in path:
        node = node[key]
    node.append("개")
    with pytest.raises(ValueError, match="single-syllable"):
        parse_lexicon(data)

"""Lexicon phrases respect Korean word boundaries.

A phrase may sit inside a compound ("병원위치", "실손보험"), and spacing is free for a phrase that
starts a word ("진료 시간" = "진료시간"), but a match that starts inside a word must not reach into
the next one: "사실 손목" is not "실손" (insurance), "어제 예약" is not "제 예약" (my booking).
Sentences are written for this file.
"""

from __future__ import annotations

import re

import pytest

from main.nlu import fallback_router as fr
from main.nlu.fallback_router import extract_symptom_phrases, route_without_llm
from main.nlu.normalizers import PhraseMatcher, _answer_matchers, is_negative, load_lexicon


# --- the matcher ------------------------------------------------------------------------------------
def test_a_phrase_does_not_start_inside_a_word_and_run_into_the_next():
    matcher = PhraseMatcher([("실손", "insurance"), ("제 예약", "check"), ("예약", "booking")])
    assert matcher.find("사실 손목이 아파요") == []
    assert [h.labels for h in matcher.find("어제 예약했어요")] == [("booking",)]


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("실손보험 청구하려고요", "실손"),  # at a word start, glued to the next noun
        ("실손 보험", "실손"),
        ("병원위치 알려주세요", "위치"),  # inside a compound, written solid
        ("공휴일에도 하나요", "휴일"),
        ("진료 시간 알려주세요", "진료시간"),  # spacing is free at a word start
        ("제 예약 확인해 주세요", "제 예약"),
        ("제예약 확인해 주세요", "제 예약"),
        ("진료예약하고 싶어요", "예약"),
    ],
)
def test_compounds_and_spacing_variants_still_match(text, phrase):
    matcher = PhraseMatcher([(p, p) for p in ("실손", "위치", "휴일", "진료시간", "제 예약", "예약")])
    assert phrase in [h.phrase for h in matcher.find(text)]


def _all_matchers() -> dict[str, PhraseMatcher]:
    lex = load_lexicon()
    model = fr._symptom_model(lex)
    return {
        "routing": fr._routing_matcher(lex),
        "symptom terms": model.terms,
        "symptom words": model.predicates,
        "answers": _answer_matchers(lex)[2],
    }


@pytest.mark.parametrize("name", ["routing", "symptom terms", "symptom words", "answers"])
def test_no_lexicon_phrase_matches_across_a_word_boundary(name):
    """Every split of every lexicon phrase, placed as the tail of one word and the head of the
    next ("사실 손목" for 실손), must not be found as that phrase."""
    matcher = _all_matchers()[name]
    for key in matcher._spelling:
        if not re.search("[가-힣]", key):
            continue
        for i in range(1, len(key)):
            text = f"가{key[:i]} {key[i:]}"
            crossing = [h for h in matcher.find(text) if h.start > 0 and h.start < i + 1 < h.end]
            assert crossing == [], (text, crossing)


# --- routing -----------------------------------------------------------------------------------------
def test_sasil_sonmok_is_a_symptom_not_an_insurance_question():
    decision = route_without_llm("사실 손목이 아파요")
    assert decision.intent == "symptom_doctor"
    assert decision.info_topic is None
    assert decision.symptoms == ["손목 통증"]


def test_symptom_change_at_the_doctor_step_continues_the_step():
    decision = route_without_llm(
        "아 잠깐만요 어깨 말고 사실 손목이 저려요", active_step="choose_doctor", active_action="create"
    )
    assert decision.continues_current_step is True
    assert decision.intent == "reservation"
    assert decision.symptoms == ["손목 저림"]


@pytest.mark.parametrize(
    ("text", "intent", "action"),
    [
        ("어제 예약 못 해서 오늘 예약하고 싶어요", "reservation", "create"),  # not "제 예약" (check)
        ("그 안내 진료 예약할게요", "reservation", "create"),  # not "내 진료" (check)
        ("정민재 예약 부탁해요", "reservation", "create"),  # not "재예약" (rebook)
        ("자주 소화가 안 돼요", "symptom_doctor", "none"),  # not "주소" (location)
        ("치료 받으면 회전근개 좋아지나요", "symptom_doctor", "none"),  # not "면회" (visiting)
    ],
)
def test_cross_boundary_phrases_no_longer_steer_routing(text, intent, action):
    decision = route_without_llm(text)
    assert (decision.intent, decision.action, decision.info_topic) == (intent, action, None)


def test_questions_that_only_look_like_hospital_info():
    assert route_without_llm("질문 닫기 전에 하나만 여쭤볼게요").intent != "hospital_info"  # not "문 닫"
    assert route_without_llm("사실 비용이 궁금해요").info_topic == "other"  # 비용 itself still counts


# --- symptoms ----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "absent"),
    [
        ("무릎이 아파요 통증이 심해요", "요통"),  # 아파"요 통"증
        ("내일 가고 열두시쯤 도착해요", "발열"),  # 가"고 열"두시 is not 고열
        ("손목이 따끔거려요", "인후통"),  # 손"목이 따끔" is not a sore throat
        ("눈이 갑자기 침침해요", "기침"),
        ("예약하구 토요일에 갈게요", "구토"),
        ("제가 대신 물어볼게요", "역류성 식도염"),  # 대"신 물"어볼게요 is not 신물
    ],
)
def test_cross_boundary_symptom_terms_are_gone(text, absent):
    assert absent not in extract_symptom_phrases(text)


def test_real_symptoms_across_spacing_are_kept():
    assert extract_symptom_phrases("가래가 나오고 열도 좀 있어요") == ["가래", "발열"]
    assert extract_symptom_phrases("허리아파요") == ["허리 통증"]
    assert extract_symptom_phrases("벼락두통이 왔어요") == ["두통"]


# --- yes / no ----------------------------------------------------------------------------------------
def test_answer_phrases_do_not_span_words():
    assert is_negative("월요일이나 화요일이나 중에 아무 때나요") is False  # 이"나 중에" is not 나중에
    assert is_negative("나중에 다시 할게요") is True

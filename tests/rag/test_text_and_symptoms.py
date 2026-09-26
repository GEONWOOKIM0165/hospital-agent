"""Tokenisation and the data-driven symptom → department map."""

from __future__ import annotations

import pytest

from rag_doctor_agent.main.agent.symptoms import SymptomEntry, SymptomLexicon
from rag_doctor_agent.main.agent.utils import PII_PLACEHOLDER, char_ngrams, scrub_pii, strip_josa

SAMPLE_DEPARTMENTS = {"정형외과", "신경외과", "신경과", "내과", "마취통증의학과", "재활의학과"}


@pytest.fixture
def lexicon(rules) -> SymptomLexicon:
    return rules.lexicon()


# --- text ------------------------------------------------------------------------------------------
def test_particles_no_longer_break_matching():
    # VERIFIED v1 bug: "허리가 너무 아파요" and "허리 통증" shared no token at all.
    assert set(char_ngrams("허리가 너무 아파요")) & set(char_ngrams("허리 통증")) == {"허리"}


@pytest.mark.parametrize(
    ("word", "stem"),
    [("무릎이", "무릎"), ("허리가", "허리"), ("다리까지", "다리"), ("내과", "내과"), ("피로", "피로"), ("전문의", "전문의")],
)
def test_strip_josa_keeps_domain_words(word, stem):
    assert strip_josa(word) == stem


def test_digits_and_dates_are_not_tokens():
    grams = char_ngrams("2025-09-05부터 두통, 010-1234-5678")
    assert not any(ch.isdigit() for g in grams for ch in g)
    assert "두통" in grams


def test_short_words_do_not_leak_into_compounds():
    assert "목" not in char_ngrams("손목이 아파요")
    assert "목" in char_ngrams("목이 아파요")


@pytest.mark.parametrize(
    "text",
    ["010-1234-5678", "01012345678", "010 1234 5678", "+82 10-1234-5678", "900101-1234567", "me@example.com"],
)
def test_scrub_pii_masks_identifiers(text):
    out = scrub_pii(f"연락처 {text} 입니다")
    assert PII_PLACEHOLDER in out
    assert text not in out


def test_scrub_pii_masks_given_names():
    assert "김환자" not in scrub_pii("김환자 무릎 통증", names=["김환자"])


# --- symptom map --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "department"),
    [
        ("무릎이 너무 아파요", "정형외과"),
        ("어깨가 아파서 팔을 들 수 없어요", "정형외과"),
        ("손목이 아파요", "정형외과"),
        ("허리가 아파요", "신경외과"),
        ("다리까지 저려요", "신경외과"),
        ("목이 뻐근하고 아파요", "신경외과"),
        ("등이 뻐근해요", "신경외과"),
        ("어지러워요", "신경과"),  # VERIFIED v1 miss: key was '어지러움'
        ("어지럼증이 있어요", "신경과"),
        ("두통이 심해요", "신경과"),
        ("머리가 너무 아파요", "신경과"),
        ("잠을 못 자요", "신경과"),
        ("속쓰림이 있어요", "내과"),
        ("속이 쓰려요", "내과"),
        ("위가 아파요", "내과"),
        ("배가 아파요", "내과"),
        ("목이 부었어요", "내과"),  # throat, not neck
        ("감기 때문에 목이 부었어요", "내과"),
        ("목이 따가워요", "내과"),
        ("자세가 틀어진 것 같아요", "재활의학과"),
        ("위내시경 검사 받고 싶어요", "내과"),
        ("대상포진 후 통증", "마취통증의학과"),
        ("수술 후 재활 치료", "재활의학과"),
    ],
)
def test_top_department(lexicon, text, department):
    assert lexicon.analyze([text]).ranked_departments[0] == department


@pytest.mark.parametrize(
    "text",
    [
        "목요일에 예약 가능해요?",  # 목 ⊂ 목요일
        "등록하고 싶어요",  # 등 ⊂ 등록
        "평소 등산을 자주 함",
        "위치가 어디예요?",  # 위 ⊂ 위치
        "배고파요",
        "부담이 걸려요",  # "담 걸" must not match inside 부담
        "목",  # a lone syllable never triggers by itself
        "등",
        "예약 확인하려고요",
        "고개를 위 아래로 끄덕여요",  # "위 아" (stomach hurts) must not match "위 아래"
        "자세히 알려 주세요",  # 자세 ⊂ 자세히
        "자세한 설명 부탁드려요",
    ],
)
def test_single_syllables_do_not_trigger(lexicon, text):
    assert lexicon.analyze([text]).matches == []


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("고개를 위 아래로 움직이면 목이 아파요", ["목 통증"]),
        ("무릎이 아파요. 자세히 알려 주세요", ["무릎 통증"]),
    ],
)
def test_false_friends_do_not_add_departments(lexicon, text, labels):
    assert lexicon.analyze([text]).labels == labels


def test_entry_exclude_words_are_data_driven():
    entry = SymptomEntry(label="자세", terms=["자세"], exclude=["자세히"], departments={"재활의학과": 2})
    lexicon = SymptomLexicon([entry], ["아파요"])
    assert lexicon.analyze(["자세히 봐 주세요"]).matches == []
    assert lexicon.analyze(["자세가 나빠요"]).labels == ["자세"]


def test_short_body_part_needs_a_symptom_cue(lexicon):
    assert lexicon.analyze(["목 좀 봐 주세요"]).matches == []
    assert "목 통증" in lexicon.analyze(["목이 아파요"]).labels
    assert "목 통증" in lexicon.analyze(["목과 어깨도 결려요"]).labels


def test_neck_needs_a_musculoskeletal_cue_and_swelling_means_throat(lexicon):
    assert lexicon.analyze(["목이 부었어요"]).labels == ["감기·호흡기 증상"]
    assert lexicon.analyze(["목이 뻐근해요"]).labels == ["목 통증"]
    assert lexicon.analyze(["목 좀 봐 주세요"]).matches == []  # no cue of either kind


def test_wrist_is_not_neck(lexicon):
    labels = lexicon.analyze(["손목이 아파요"]).labels
    assert labels == ["손목·팔꿈치 통증"]


def test_map_only_uses_sample_hospital_departments(rules, sample_records):
    departments = {d for e in rules.symptom_departments for d in e.departments}
    assert departments <= SAMPLE_DEPARTMENTS
    assert {r.department for r in sample_records} == SAMPLE_DEPARTMENTS


def test_single_syllable_cues_are_rejected():
    with pytest.raises(ValueError):
        SymptomLexicon([], ["목"])
    with pytest.raises(ValueError):
        SymptomEntry(label="x", terms=["x"], cues=["등"], departments={"내과": 1})


def test_chief_complaint_outweighs_background(lexicon):
    texts = ["어지러워요", "빙글빙글 도는 느낌", "구토감도 있어요", "고혈압 있음"]
    analysis = lexicon.analyze(texts, source_weights=[1, 1, 1, 0.5])
    assert analysis.ranked_departments[0] == "신경과"
    # expansions only come from chief complaints, not from background history
    assert "당뇨·고혈압" not in analysis.expansions


def test_repeated_evidence_is_sublinear(lexicon):
    once = lexicon.analyze(["무릎이 아파요"]).department_scores["정형외과"]
    many = lexicon.analyze(["무릎이 아파요"] * 5).department_scores["정형외과"]
    assert once < many < 5 * once


def test_unknown_departments_are_filtered(lexicon):
    analysis = lexicon.analyze(["무릎이 아파요"], known_departments={"정형외과"})
    assert analysis.ranked_departments == ["정형외과"]


def test_department_weights_are_applied(lexicon):
    base = lexicon.analyze(["무릎이 아파요"]).department_scores
    boosted = lexicon.analyze(["무릎이 아파요"], department_weights={"재활의학과": 5.0}).department_scores
    assert boosted["재활의학과"] == pytest.approx(base["재활의학과"] * 5)


def test_longest_match_suppresses_generic_subterms(lexicon):
    scoliosis = lexicon.analyze(["척추측만증이 있어요"])
    assert scoliosis.labels == ["자세·체형 문제"]
    assert scoliosis.ranked_departments[0] == "재활의학과"
    # non-overlapping parts of a compound both count
    assert set(lexicon.analyze(["허리디스크 같아요"]).labels) == {"허리 통증", "척추·디스크"}

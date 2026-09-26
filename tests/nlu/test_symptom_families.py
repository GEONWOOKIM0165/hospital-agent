"""Symptom families: past history vs current complaint, the 가렵다 paradigm, colloquial body parts
and words that merely contain a symptom stem. Sentences are written for this file."""

from __future__ import annotations

import pytest

from main.nlu.fallback_router import extract_symptom_phrases


# --- history is not a current symptom ------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "10년 전에 무릎 수술을 했어요",
        "예전에 허리 디스크였어요",
        "작년에 발목을 다쳤었는데 지금은 괜찮아요",
        "몇 년 전에 어깨 수술 받았어요",
        "전에 오십견 치료 받았어요",
        "어릴 때 팔이 부러졌었어요",
        "발목을 다친 적이 있어요",
        "두 달 전에 손목을 삐었는데 다 나았어요",
        "옛날에 목 디스크 진단 받았었어요",
        "10년 전에 무릎을 다쳐서 수술했어요",
    ],
)
def test_past_history_is_not_a_current_symptom(text):
    assert extract_symptom_phrases(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # history followed by a current complaint
        ("10년 전에 무릎 수술을 했는데 다시 아파요", ["무릎 통증"]),
        ("10년 전에 무릎 수술을 했어요. 요즘 다시 아파요", ["무릎 통증"]),
        ("작년에 발목을 다쳤었는데 요즘 다시 시큰거려요", ["발목 통증"]),
        ("예전에 허리 디스크였는데 요즘 또 아파요", ["허리디스크"]),
        ("예전에 허리 디스크였는데 요즘 무릎이 아파요", ["무릎 통증"]),
        # recent past and onsets stay current
        ("3일 전에 넘어졌어요", ["부상"]),
        ("어제 발목을 삐었어요", ["발목 염좌"]),
        ("3일 전부터 무릎이 아파요", ["무릎 통증"]),
        ("10년 전부터 허리가 아팠어요", ["허리 통증"]),
        ("예전부터 무릎이 안 좋았어요", ["무릎 불편감"]),
        # the time belongs to another event than the complaint
        ("예전에 다쳤던 무릎이 요즘 아파요", ["무릎 통증"]),
        ("작년에 수술한 무릎이 또 아파요", ["무릎 통증"]),
        ("무릎이 아프고 10년 전에 수술했어요", ["무릎 통증"]),
        # "전에" after a verb is "before (doing)", not "previously"
        ("밥 먹기 전에 속이 쓰렸어요", ["속쓰림"]),
        ("자기 전에 다리가 저렸어요", ["다리 저림"]),
        # history of one symptom, a different current one
        ("예전에 허리 디스크였는데 요즘 저려요", ["허리디스크", "저림"]),
        ("전에 발목 삐었는데 또 삐었어요", ["발목 염좌"]),
    ],
)
def test_current_complaints_survive_history_filtering(text, expected):
    assert extract_symptom_phrases(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("어깨가 결렸어요", ["어깨 통증"]), ("손이 떨렸어요", ["손떨림"]), ("종아리가 땡겼어요", ["다리 뻐근함"]),
     ("작년에 손이 떨렸었는데 지금은 괜찮아요", []), ("무릎이 시렸어요", ["무릎 시림"])],
)  # fmt: skip
def test_past_forms_of_symptom_words(text, expected):
    assert extract_symptom_phrases(text) == expected


# --- 가려고 (going) is not 가렵다 (itchy) ------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "모레 아침 9시에 무릎 때문에 가려고요",
        "허리 때문에 병원 가려고 해요",
        "어깨 치료 받으러 가려면 어떻게 해요",
        "목 때문에 가려는데 예약돼요?",
        "발목 때문에 정형외과 가려던 참이에요",
    ],
)
def test_going_is_not_itching(text):
    assert not any("가려움" in phrase for phrase in extract_symptom_phrases(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("등이 가려워요", ["등 가려움"]),
        ("팔이 너무 가려워서 잠을 못 자요", ["팔 가려움", "불면증"]),
        ("머리가 가렵고 비듬이 많아요", ["머리 가려움"]),
        ("다리가 간지러워요", ["다리 가려움"]),
        ("피부가 가려운데", ["가려움"]),
        ("발바닥이 근질근질해요", ["발 가려움"]),
    ],
)
def test_itching_is_still_found(text, expected):
    assert extract_symptom_phrases(text) == expected


# --- colloquial body parts -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("대가리가 깨질 것 같이 아파요", ["두통"]),
        ("모가지가 뻐근해요", ["목 뻐근함"]),
        ("무르팍이 쑤셔요", ["무릎 통증"]),
        ("허벅다리가 저려요", ["다리 저림"]),
        ("궁뎅이가 아파요", ["엉덩이 통증"]),
        ("궁둥이 쪽이 저려요", ["엉덩이 저림"]),
        ("뒷골이 땡겨요", ["머리 뻐근함"]),
        ("발모가지를 접질렸어요", ["발목 염좌"]),
        ("팔목이 시큰해요", ["손목 통증"]),
        ("등허리가 결려요", ["허리 통증"]),
    ],
)
def test_colloquial_body_parts(text, expected):
    assert extract_symptom_phrases(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("모가지는 괜찮은데 허리가 아파요", ["허리 통증"]),
        ("무르팍 말고 발목이 아파요", ["발목 통증"]),
        ("궁뎅이는 안 아파요", []),
        ("대가리 말고 배가 아파요", ["복통"]),
        ("뒷골은 괜찮아요", []),
    ],
)
def test_colloquial_body_parts_follow_negation_and_exclusion(text, expected):
    assert extract_symptom_phrases(text) == expected


# --- words that contain a symptom stem ----------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("허리 치료 예약을 앞당기고 싶어요", ["허리"]),  # not 허리 뻐근함 (당기다)
        ("무릎 진료 좀 앞당겨 주세요", ["무릎"]),
        ("아파트 계단에서 넘어져서 무릎이 아파요", ["부상", "무릎 통증"]),
        ("드라마 시리즈 보다가 목이 뻐근해졌어요", ["목 뻐근함"]),
        ("어깨 때문에 아파트 앞 병원 다녀요", ["어깨"]),
    ],
)
def test_decoy_words_do_not_become_symptoms(text, expected):
    assert extract_symptom_phrases(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("허리가 당겨요", ["허리 뻐근함"]), ("무릎이 시려요", ["무릎 시림"]), ("종아리가 땡겨요", ["다리 뻐근함"]),
     ("무릎이 아파서 왔어요", ["무릎 통증"]), ("손이 시린데요", ["손 시림"])],
)  # fmt: skip
def test_the_real_stems_still_work(text, expected):
    assert extract_symptom_phrases(text) == expected

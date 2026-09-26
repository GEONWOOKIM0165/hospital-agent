"""Two-syllable patient names (surname + one syllable: 김구, 권율, 이산) in degraded mode.

They need a naming cue — a copula in a name reply or a contact clause, the word next to a phone
number, "이름은 X", "저는 X예요" — and must not be an everyday word, body part, symptom or booking
word. Sentences are written for this file.
"""

from __future__ import annotations

import pytest

from main.nlu.normalizers import extract_name, load_lexicon, name_candidates, parse_lexicon


# --- accepted: a naming cue ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("김구 010-1111-2222", "김구"),  # the bot's own "이름 전화번호" example format
        ("권율 010-1717-2828 허리 아파서 예약할게요", "권율"),
        ("허리 아파서 예약할게요 권율 010-1717-2828", "권율"),
        ("010-3030-4040, 이산입니다", "이산"),
        ("010-5151-6262 윤슬", "윤슬"),
        ("예약 확인 부탁해요 오건, 010-2323-4545", "오건"),
        ("변혁입니다. 010-2222-3333으로 연락 주세요", "변혁"),  # a name clause in a contact message
        ("유진이에요, 여자고요", "유진"),  # gender is contact detail too
        ("제 이름은 김구예요", "김구"),
        ("성함은 하람입니다", "하람"),
        ("저는 권율인데요 예약 확인하려고요", "권율"),
        ("저 한결이에요", "한결"),
    ],
)
def test_two_syllable_name_with_a_naming_cue(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("김구입니다", "김구"),
        ("김구예요", "김구"),
        ("김구요", "김구"),  # after an open syllable 요 is the copula: 김구요 = 김철이요
        ("권율이에요", "권율"),
        ("권율이요", "권율"),
        ("권율이예요", "권율"),  # linking 이 + 예요
        ("이산이라고 해요", "이산"),
        ("네, 서아예요", "서아"),
        ("저 조이입니다", "조이"),
        ("김구 입니다", "김구"),
    ],
)
def test_two_syllable_name_as_a_reply_to_the_name_question(text, expected):
    assert extract_name(text, expecting_name=True) == expected


def test_two_syllable_name_reply_needs_the_name_question():
    assert extract_name("김구예요") is None  # no name question, no contact details: not enough


# --- rejected: words that are never names ------------------------------------------------------
# Body parts, booking words, time words and fillers the reviewer listed, in every naming context.
_NEVER_NAMES = ["무릎", "허리", "예약", "확인", "진료", "내일", "오늘", "다음", "그냥"]
_CONTEXTS = [
    ("{} 010-1234-5678", False),
    ("010-1234-5678 {}", False),
    ("{}입니다. 010-1234-5678", False),
    ("저는 {}예요", False),
    ("이름은 {}요", False),
    ("{}입니다", True),
    ("{}이에요", True),
    ("{}예요", True),
    ("{}요", True),
    ("{}", True),
]


@pytest.mark.parametrize("word", _NEVER_NAMES)
@pytest.mark.parametrize(("template", "expecting"), _CONTEXTS)
def test_stop_words_never_become_two_syllable_names(word, template, expecting):
    assert name_candidates(template.format(word), expecting_name=expecting) == []


@pytest.mark.parametrize(
    ("text", "expecting"),
    [
        ("정말 010-1234-5678", False),
        ("여기 010-1234-5678로 문자 주세요", False),
        ("010-1234-5678 이에요", False),  # the copula written apart is not a name
        ("010-1234-5678 이랑 010-2222-3333", False),
        ("손녀 010-1234-5678 번호로 연락 주세요", False),
        ("이상입니다. 010-1234-5678", False),  # 이상 = "that's all"
        ("신규예요, 010-1234-5678", False),
        ("저는 여기예요", False),
        ("진짜요", True),
        ("정말요", True),  # after a final consonant 요 is a sentence ending, not the copula
        ("여기요", True),
        ("제가요?", True),
        ("김구요?", True),  # a question is not an answer
        ("나이예요", True),  # a dropped linking 이 is put back: 나이, not the name 나이
        ("고양이예요", True),
        ("오후요", True),
        ("한시요", True),
        ("손님이요", True),
        ("주차요", True),  # routing words of the lexicon are words, not names
        ("김철", True),  # a bare two-syllable word with no copula is not enough
        ("환자 김구 예약 확인", False),  # "환자 X" is a weak cue: full names only
        ("김구 선생님으로 해주세요", False),  # a doctor request, not the patient
    ],
)
def test_everyday_words_are_not_two_syllable_names(text, expecting):
    assert extract_name(text, expecting_name=expecting) is None


# --- the lexicon's everyday-word list --------------------------------------------------------------
def test_everyday_words_include_the_lexicon_routing_words():
    words = load_lexicon().everyday_words
    assert {"정말", "여기", "연락"} <= words  # listed
    assert {"주차", "위치", "진행"} <= words  # derived from routing / answer phrases


@pytest.mark.parametrize("bad", ["차라리", "그냥", "김"])
def test_everyday_words_must_be_two_syllables_starting_with_a_surname(bad):
    data = {"names": {"surnames": ["김", "이"], "everyday_words": [bad]}}
    with pytest.raises(ValueError, match="everyday word"):
        parse_lexicon(data)

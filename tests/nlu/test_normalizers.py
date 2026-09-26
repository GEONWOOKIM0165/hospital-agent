from __future__ import annotations

import pytest

from main.nlu.normalizers import (
    PhraseMatcher,
    extract_doctor_name,
    extract_gender,
    extract_name,
    extract_phone,
    extract_phones,
    is_affirmative,
    is_negative,
    mask_phone,
    name_candidates,
    normalize_phone,
    parse_option_number,
    remove_phones,
)


# --- phone -------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("010-1234-5678", "010-1234-5678"),
        ("01012345678", "010-1234-5678"),
        ("01012345678입니다", "010-1234-5678"),  # v1: `\b` failed between digits and Hangul
        ("010 1234 5678", "010-1234-5678"),
        ("010.1234.5678", "010-1234-5678"),
        ("010 - 1234 - 5678", "010-1234-5678"),
        ("+82 10-1234-5678", "010-1234-5678"),
        ("제 번호는 011-123-4567이에요", "011-123-4567"),
        ("0161234567", "016-123-4567"),
        ("019-9876-5432로 연락주세요", "019-9876-5432"),
        ("010–1234–5678", "010-1234-5678"),  # en dash pasted from another app
        ("010-1234-56789", None),  # longer digit string
        ("010-123-4567", None),  # 010 numbers always have a 4-digit middle part: re-ask
        ("1010-1234-5678", None),
        ("02-123-4567", None),  # landline
        ("015-1234-5678", None),  # not a mobile prefix
        ("2025-10-07", None),
        ("", None),
    ],
)
def test_extract_phone(text, expected):
    assert extract_phone(text) == expected


def test_extract_phones_keeps_order_and_dedupes():
    assert extract_phones("010-1111-2222 또는 01033334444, 010-1111-2222") == [
        "010-1111-2222",
        "010-3333-4444",
    ]


def test_normalize_phone_requires_only_a_phone():
    assert normalize_phone(" 01012345678 ") == "010-1234-5678"
    assert normalize_phone("홍길동 01012345678") is None


def test_remove_phones_keeps_length():
    text = "홍길동 010-1234-5678 예약"
    blanked = remove_phones(text)
    assert len(blanked) == len(text) and "1234" not in blanked


@pytest.mark.parametrize(
    ("value", "masked"),
    [("010-1234-5678", "010-****-5678"), ("01012345678", "010-****-5678"), ("011-123-4567", "011-***-4567"),
     ("123-45", "***-**")],
)  # fmt: skip
def test_mask_phone(value, masked):
    assert mask_phone(value) == masked


# --- name ----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("홍길동 010-1234-5678 예약확인", "홍길동"),  # v1 picked "예약확인"
        ("재예약 홍길동 010-1111-2222", "홍길동"),  # v1 picked "재예약"
        ("이름은 홍길동이에요", "홍길동"),
        ("제 이름은 김민수입니다", "김민수"),
        ("성함: 이서연", "이서연"),
        ("성함은 김수정입니다", "김수정"),  # 수정 is a stop-word only on an exact match
        ("저는 김철수입니다", "김철수"),
        ("전 박지훈인데요 예약하려고요", "박지훈"),
        ("010-1234-5678 홍길동입니다", "홍길동"),
        ("홍길동님 010-2222-3333", "홍길동"),
        ("환자 이서연 예약 확인", "이서연"),
        ("이름은 남궁민이에요", "남궁민"),
        ("이름은 김철이요", "김철"),
        ("제 이름이요? 박지민이요", "박지민"),
        # common names that contain a stop-word (정도, 재진, 정보, 남성, 전신, 편도) or end in 을
        ("정도윤 010-1234-5678", "정도윤"),
        ("이름은 김재진입니다", "김재진"),
        ("정보람, 010-1234-5678", "정보람"),
        ("남성우 010-1234-5678 예약 확인", "남성우"),
        ("저는 전신영이에요", "전신영"),
        ("편도윤 010-1234-5678", "편도윤"),
        ("김가을 010-1234-5678", "김가을"),
        ("010-1234-5678, 홍길동이요", "홍길동"),
        ("이름은 김 철수입니다", "김철수"),  # surname written apart
        ("이름은 황보 민이에요", "황보민"),
    ],
)
def test_extract_name_positive(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "허리 통증입니다",  # v1 took "허리 통증" as a name
        "두통입니다",
        "예약입니다",
        "저는 무릎이 아파요",  # v1: "무릎이"
        "저는 처음인데요",
        "저는 학생인데요",
        "예약확인 010-1234-5678",
        "010-1234-5678 예약 확인해 주세요",
        "환자 정보 변경하고 싶어요",
        "안녕하세요 010-1234-5678",
        "내일 010-1234-5678",
        "이름이 어떻게 되냐면요",
        "정형외과 예약하고 싶어요",
        # Hangul glued to the digits is a particle / copula, not a name
        "010-1234-5678인데 예약 확인해 주세요",
        "010-1234-5678이고 예약 확인해 주세요",
        "010-1234-5678이랑 같이 봐 주세요",
        "010-1234-5678이라서 문자 주세요",
        "010-1234-5678이었는데 바뀌었어요",
        # two-syllable everyday words next to a phone number (lexicon names.everyday_words)
        "정말 010-1234-5678",
        "연락 010-1234-5678로 주세요",
        "문자 010-1234-5678로 보내 주세요",
        "이거 010-1234-5678 제 번호예요",
        "환자 나이는 45세예요",  # particle ending
        "환자 정보를 바꾸고 싶어요",  # exact stop-word + particle
        "성함은 황보",  # a surname alone
        "",
    ],
)
def test_extract_name_negative(text):
    assert extract_name(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [("홍길동", "홍길동"), ("홍길동입니다", "홍길동"), ("홍길동 이에요", "홍길동"), ("김민수요", "김민수"),
     ("좋아요", None), ("정말요", None), ("네", None), ("진행해주세요", None), ("오늘이요", None),
     ("나중에요", None)],
)  # fmt: skip
def test_extract_name_when_the_assistant_asked_for_it(text, expected):
    assert extract_name(text, expecting_name=True) == expected
    assert extract_name(text) is None  # a bare word is only a name when a name was asked for


@pytest.mark.parametrize(
    ("text", "expected"),
    [("네, 홍길동입니다", "홍길동"), ("홍 길동", "홍길동"), ("홍길동 이라고 합니다", "홍길동"), ("남궁 민수요", "남궁민수"),
     ("제가 김민수예요", "김민수"), ("예 박지훈", "박지훈"),
     # a short sentence is not a name, even when it starts with a surname syllable
     ("이게 뭐예요?", None), ("주차는요?", None), ("위치는요?", None), ("주차 돼요?", None), ("정말", None),
     ("김도윤 선생님이요", None), ("남성분이요", None), ("김철", None)],
)  # fmt: skip
def test_bare_reply_shapes(text, expected):
    assert extract_name(text, expecting_name=True) == expected


def test_name_candidates_lists_all_in_reliability_order():
    assert name_candidates("이름은 홍길동이고 보호자는 김영희 010-1234-5678") == ["홍길동", "김영희"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("김도윤 선생님으로 할게요", "김도윤"), ("이서연교수님 진료 있어요?", "이서연"), ("정민재 원장님", "정민재"),
     ("여자 선생님이면 좋겠어요", None), ("다른 선생님은 없나요?", None), ("어떤 선생님이 잘 보세요?", None),
     ("같은 선생님으로 해주세요", None), ("무릎이 아파요", None),
     # descriptions and departments are not names
     ("원래 선생님으로 해주세요", None), ("유명한 선생님 추천해 주세요", None), ("주치의 선생님으로", None),
     ("지난번 선생님으로요", None), ("소아과 선생님", None), ("안과 선생님", None), ("무릎 전문 선생님 있어요?", None)],
)  # fmt: skip
def test_extract_doctor_name(text, expected):
    assert extract_doctor_name(text) == expected


# --- gender --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("남자입니다", "남"),
        ("여성이요", "여"),
        ("성별: 여", "여"),
        ("성별은 남자", "남"),
        ("남", "남"),
        ("여요", "여"),
        ("여자 선생님으로 해주세요", None),  # the doctor's gender, not the patient's
        ("여자친구가 무릎이 아파요", None),
        ("남자인데 여자라고 잘못 썼어요", None),  # contradictory
        ("남편이 예약해요", None),
        ("무릎이 아파요", None),
    ],
)
def test_extract_gender(text, expected):
    assert extract_gender(text) == expected


# --- numbered choices ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "n", "expected"),
    [
        ("2번", 5, 2),
        ("2", 5, 2),
        ("2번이요", 5, 2),
        ("2 번째요", 5, 2),
        ("두 번째", 5, 2),
        ("두번째 선생님이요", 5, 2),
        ("첫번째로", 5, 1),
        ("첫째요", 5, 1),
        ("셋째", 5, 3),
        ("네 번째", 5, 4),
        ("마지막", 5, 5),
        ("마지막 거요", 3, 3),
        ("3 선생님으로 할게요", 5, 3),
        ("3시에 2번", 5, 2),
        ("1번 말고 2번", 5, 2),  # v1 took the first number
        ("2번이요 아니 3번이요", 5, 3),
        ("7번", 5, None),  # out of range: re-ask instead of booking a hidden option
        ("0번", 5, None),
        ("2번 아니면 3번", 5, None),  # undecided
        ("1번이랑 2번 중에 뭐가 나아요?", 5, None),
        ("3월 2일", 5, None),
        ("2일", 5, None),
        ("3시", 5, None),
        ("30분", 5, None),
        ("2주 뒤", 5, None),
        ("10:30", 5, None),
        ("10/7", 5, None),
        ("010-1234-5678", 5, None),
        ("01012345678", 5, None),
        ("다른 선생님이요", 5, None),
        ("2번", 0, None),
        ("첫째 주 화요일", 5, None),  # calendar positions, not choices
        ("10월 둘째 주에 가능한가요?", 5, None),
        ("2번째 주 화요일", 5, None),
        ("둘째 날", 5, None),
        ("두 번째 주세요", 5, 2),
        ("2번째요", 5, 2),
    ],
)
def test_parse_option_number(text, n, expected):
    assert parse_option_number(text, n) == expected


# --- yes / no ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    ["네", "네네", "예", "응", "넵", "ㅇㅇ", "ok", "네, 그렇게 해주세요", "좋아요", "맞아요", "그걸로 할게요",
     "진행해 주세요", "진행해주세요", "확정해 주세요", "예약해 주세요", "네 부탁드려요", "알겠습니다"],
)  # fmt: skip
def test_is_affirmative(text):
    assert is_affirmative(text) is True
    assert is_negative(text) is False


@pytest.mark.parametrize(
    "text",
    ["아니요", "아니오", "아뇨", "아니 다른 걸로요", "싫어요", "취소", "취소해 주세요", "잠깐만요", "잠시만요",
     "다른 걸로 할게요", "다른 시간으로 해주세요", "다음에 할게요", "안 할게요", "예약 안 할래요",
     "진행하지 마세요", "안 좋아요", "맞지 않아요", "ㄴㄴ", "no", "그만", "그만해요", "그만두고 싶어요"],
)  # fmt: skip
def test_is_negative(text):
    assert is_negative(text) is True
    assert is_affirmative(text) is False


@pytest.mark.parametrize("text", ["네?", "예?", "좋아요?", "진료시간 확정됐나요?", "그걸로 할까요?"])
def test_a_question_is_not_consent(text):
    assert is_affirmative(text) is False


def test_an_explicit_yes_before_a_side_question_is_consent():
    assert is_affirmative("네, 근데 주차는 되나요?") is True


@pytest.mark.parametrize("text", ["네 취소해 주세요", "네 근데 잠깐만요", "좋아요 아니 다른 걸로요"])
def test_mixed_answers_never_count_as_consent(text):
    assert is_affirmative(text) is False
    assert is_negative(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "예약",
        "예약하고 싶어요",
        "네 번째",
        "세 시",
        "아니면 3번",
        "안녕하세요",
        "편안해요",
        "괜찮아요",
        "무릎이 아파요",
        "그만큼 아파요",  # "그만" inside another word is not "stop"
        "",
    ],
)
def test_neither_yes_nor_no(text):
    assert is_affirmative(text) is False
    assert is_negative(text) is False


# --- phrase matcher ------------------------------------------------------------------------------
def test_phrase_matcher_is_leftmost_longest_and_space_insensitive():
    matcher = PhraseMatcher([("예약", "a"), ("재예약", "b"), ("예약 확인", "c")])
    hits = matcher.find("재예약 말고 예약확인이요")
    assert [(h.phrase, h.labels) for h in hits] == [("재예약", ("b",)), ("예약 확인", ("c",))]
    assert [h.labels for h in matcher.find("예약 확인")] == [("c",)]


def test_phrase_matcher_ignores_spacing_and_bounds_latin_words():
    matcher = PhraseMatcher([("진료시간", "hours"), ("ct", "other")])
    assert [h.labels for h in matcher.find("진료 시간 알려주세요")] == [("hours",)]
    assert matcher.find("doctor") == []
    assert [h.labels for h in matcher.find("CT 찍을 수 있나요")] == [("other",)]


def test_phrase_matcher_merges_labels_of_identical_phrases():
    matcher = PhraseMatcher([("취소", "action:cancel"), ("취소", "no")])
    assert matcher.find("취소해줘")[0].labels == ("action:cancel", "no")

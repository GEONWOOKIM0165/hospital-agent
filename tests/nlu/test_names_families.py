"""Name families: the linking 이 before a copula, a name clause in a contact message, compound
surnames, and doctors the user declines. Sentences are written for this file."""

from __future__ import annotations

import pytest

from main.nlu.normalizers import declined_doctor_names, extract_doctor_name, extract_name, has_past_tense


# --- consonant-final names + 이 + copula ----------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("저는 김민준이예요", "김민준"),  # 이예요 (common spelling of 이에요) must not leave 김민준이
        ("이름은 박서준이야", "박서준"),
        ("저는 최지훈이라고 해요", "최지훈"),
        ("제 이름은 이도현이라고 합니다", "이도현"),
        ("저는 서준이예요", "서준"),  # a given name alone after 저는
        ("이름은 민준이라고 해요", "민준"),
        ("전 정우성이구요 예약하려고요", "정우성"),
    ],
)
def test_linking_i_before_the_copula_is_not_part_of_the_name(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("김민준이예요", "김민준"), ("한지민이야", "한지민"), ("윤서진이라고 해요", "윤서진"), ("민준이에요", "민준"),
     ("서준이야", "서준"), ("도윤이요", "도윤")],
)  # fmt: skip
def test_name_reply_with_linking_i(text, expected):
    assert extract_name(text, expecting_name=True) == expected


@pytest.mark.parametrize(
    ("text", "expecting"),
    [
        ("저는 군인이에요", False),  # 군 is no common surname
        ("저는 학생이야", False),
        ("저는 처음이라고 해요", False),
        ("정말이에요?", True),  # a question is not a name
        ("고양이예요", True),  # a word that ends in 이 itself
        ("강아지예요", True),
        ("무릎이에요", True),
        ("오늘이요", True),
    ],
)
def test_linking_i_does_not_make_names_out_of_words(text, expecting):
    assert extract_name(text, expecting_name=expecting) is None


# --- a name clause in a message that gives contact details ---------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("남궁민수입니다. 연락처는 010-2468-1357", "남궁민수"),
        ("홍길동이에요, 번호는 010-1234-5678이요", "홍길동"),
        ("선우진입니다! 010-3333-4444", "선우진"),
        ("제갈현우예요. 010-1111-2222로 연락 주세요", "제갈현우"),
        ("김민준이예요. 남자고요", "김민준"),  # gender is contact detail too
        ("오지현이고요, 여자예요", "오지현"),
    ],
)
def test_name_clause_in_a_contact_message(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "허리 통증입니다. 010-1234-5678",
        "예약입니다. 010-1234-5678",
        "처음입니다. 010-1234-5678",
        "정형외과예요. 010-1234-5678",
        "오른쪽이에요, 010-1234-5678",
        "김민준이에요",  # no contact details and no name question: not enough on its own
        "강아지예요. 010-1234-5678",
    ],
)
def test_non_name_clauses_in_a_contact_message(text):
    assert extract_name(text) is None


# --- compound surnames -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("황보혜진입니다 010-5555-6666", "황보혜진"),
        ("독고영재예요, 010-7777-8888", "독고영재"),
        ("저는 서문탁이에요", "서문탁"),
        ("이름은 사공민이에요", "사공민"),
        ("저는 남궁민수예요", "남궁민수"),
    ],
)
def test_compound_surnames(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    ("text", "expecting"), [("남궁이요", True), ("성함은 제갈", False), ("황보예요", True)]
)
def test_a_compound_surname_alone_is_not_a_name(text, expecting):
    assert extract_name(text, expecting_name=expecting) is None


# --- declined doctors ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "김도윤 선생님 말고 다른 분으로 해주세요",
        "김도윤 교수님은 빼고 알려주세요",
        "김도윤 선생님 아닌 분으로요",
        "김도윤 선생님 싫어요",
        "김도윤 선생님한테는 안 갈래요",
        "김도윤 교수님께서는 좀 별로예요",
        "김도윤 원장님 제외하고 보여 주세요",
    ],
)
def test_declined_doctor_is_not_the_requested_one(text):
    assert extract_doctor_name(text) is None
    assert declined_doctor_names(text) == ["김도윤"]


def test_declined_doctor_then_another_one():
    text = "김도윤 선생님 말고 박서준 선생님으로 해주세요"
    assert extract_doctor_name(text) == "박서준"
    assert declined_doctor_names(text) == ["김도윤"]


@pytest.mark.parametrize(
    "text",
    [
        "김도윤 선생님으로 해주세요",
        "김도윤 선생님 아니면 박서준 선생님이요",  # 아니면 = "or"
        "김도윤 선생님 아닌가요?",  # asking, not refusing
        "김도윤 선생님은 안 되나요?",  # asking for that doctor
        "김도윤 선생님 좋아요",
        "김도윤 교수님 진료 받고 싶어요",
    ],
)
def test_doctor_requests_that_look_negative(text):
    assert extract_doctor_name(text) == "김도윤"
    assert declined_doctor_names(text) == []


# --- past tense helper --------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["다쳤어요", "수술했는데", "아팠었어요", "넘어졌고", "받았어요", "하셨나요"])
def test_has_past_tense(text):
    assert has_past_tense(text)


@pytest.mark.parametrize("text", ["아파요", "있어요", "가겠습니다", "시간 있으세요?", "예약할게요", ""])
def test_has_no_past_tense(text):
    assert not has_past_tense(text)

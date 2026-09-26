from __future__ import annotations

from collections import namedtuple

import pytest

from main.infra.privacy import contains_pii, mask_name, mask_phone, redact, redact_data


@pytest.mark.parametrize(
    ("raw", "masked"),
    [
        ("010-1234-5678", "010-****-5678"),
        ("01012345678", "010-****-5678"),
        ("010 1234 5678", "010-****-5678"),
        ("010.1234.5678", "010-****-5678"),
        ("011-123-4567", "011-***-4567"),
        ("+82 10-1234-5678", "010-****-5678"),
        ("02-123-4567", "02-***-4567"),
        ("031-123-4567", "031-***-4567"),
        ("1234", "****"),
        ("", ""),
    ],
)
def test_mask_phone(raw, masked):
    assert mask_phone(raw) == masked


@pytest.mark.parametrize(
    ("raw", "masked"),
    [
        ("홍길동", "홍*동"),
        ("김철", "김*"),
        ("남궁민수", "남**수"),
        (" 홍길동 ", "홍*동"),
        ("김", "*"),
        ("", ""),
    ],
)
def test_mask_name(raw, masked):
    assert mask_name(raw) == masked


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("홍길동 010-1234-5678 예약확인", "홍길동 010-****-5678 예약확인"),
        ("번호는 01012345678입니다", "번호는 010-****-5678입니다"),
        ("홍길동01012345678", "홍길동010-****-5678"),
        ("010 9876 5432로 연락 주세요", "010-****-5432로 연락 주세요"),
        ("연락처: 010.9876.5432", "연락처: 010-****-5432"),
        ("tel=+82-10-1111-2222", "tel=010-****-2222"),
        ("집 전화 02-555-1234", "집 전화 02-***-1234"),
        ("주민번호 900101-1234567 입니다", "주민번호 ******-******* 입니다"),
        ("주민번호9001012234567", "주민번호******-*******"),
        ("메일은 bag.user+test@example.co.kr 입니다", "메일은 b***@example.co.kr 입니다"),
    ],
)
def test_redact_masks_pii(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "2025-09-30 10:30 예약",  # dates and clock times
        "슬롯 20250930013 확인",  # long digit runs are not partially masked
        "주문번호 1201012345678901",
        "key=3f01012345678abc",  # hex-looking ids
        "무릎이 아파요",
        "3번이요",
        "https://barunjoint.kr/",
    ],
)
def test_redact_leaves_non_pii_untouched(text):
    assert redact(text) == text
    assert not contains_pii(text)


def test_redact_is_idempotent():
    text = "홍길동 010-1234-5678, 900101-1234567, me@example.com"
    once = redact(text, names=["홍길동"])
    assert redact(once, names=["홍길동"]) == once
    assert "010-1234-5678" not in once and "홍길동" not in once


def test_redact_known_names_but_never_single_characters():
    assert redact("환자 홍길동님, 김철님", names=["홍길동", "김철"]) == "환자 홍*동님, 김*님"
    assert redact("목이 아파요", names=["목"]) == "목이 아파요"


def test_redact_data_recurses_into_containers():
    Pair = namedtuple("Pair", "name phone")
    data = {
        "phone": "010-1234-5678",
        "nested": [{"msg": "01098765432"}, ("02-123-4567",)],
        "pair": Pair("홍길동", "010-1111-2222"),
        "count": 3,
        "flag": None,
    }
    out = redact_data(data, names=["홍길동"])
    assert out == {
        "phone": "010-****-5678",
        "nested": [{"msg": "010-****-5432"}, ("02-***-4567",)],
        "pair": Pair("홍*동", "010-****-2222"),
        "count": 3,
        "flag": None,
    }
    assert data["phone"] == "010-1234-5678"  # input not mutated


# --------------------------------------------------------------------------------------
# Review additions
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("대표번호 +82 2-555-1234", "대표번호 02-***-1234"),  # international Seoul landline
        ("fax +82-31-123-4567", "fax 031-***-4567"),
        ("010 - 1234 - 5678 로 주세요", "010-****-5678 로 주세요"),  # spaces around the dashes
        ("tel 02)555-1234", "tel 02-***-1234"),
    ],
)
def test_redact_international_and_spaced_numbers(text, expected):
    assert redact(text) == expected
    assert redact(expected) == expected


def test_mask_phone_international_landline():
    assert mask_phone("+82 2-555-1234") == "02-***-1234"
    assert mask_phone("+82 010-1234-5678") == "010-****-5678"


def test_redact_name_order_is_deterministic():
    text = "김철수김 님"
    assert redact(text, names=["철수김", "김철수"]) == redact(text, names=["김철수", "철수김"])


def test_redact_data_masks_models_dataclasses_and_objects_whose_text_has_pii():
    import dataclasses
    import threading
    from datetime import date

    from pydantic import BaseModel

    class Patient(BaseModel):
        name: str
        phone: str

    @dataclasses.dataclass
    class Contact:
        phone: str

    @dataclasses.dataclass
    class WithLock:  # asdict() cannot deepcopy a lock: must fall back, never raise
        phone: str
        lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

        def __str__(self) -> str:
            return f"WithLock({self.phone})"

    out = redact_data(
        {
            "patient": Patient(name="홍길동", phone="010-1234-5678"),
            "contact": Contact("01098765432"),
            "locked": WithLock("010-2222-3333"),
            "error": RuntimeError("insert failed for 010-4444-5555"),
            "day": date(2025, 9, 30),
        },
        names=["홍길동"],
    )
    assert out["patient"] == {"name": "홍*동", "phone": "010-****-5678"}
    assert out["contact"] == {"phone": "010-****-5432"}
    assert out["locked"] == "WithLock(010-****-3333)"
    assert out["error"] == "insert failed for 010-****-5555"
    assert out["day"] == date(2025, 9, 30)  # clean objects keep their type


def test_redact_names_context_is_scoped_and_not_shared_with_other_threads():
    import threading

    from main.infra.privacy import current_names, redact_names

    seen_in_thread: list[tuple[str, ...]] = []
    assert current_names() == ()
    with redact_names("홍길동", "", "김"):  # empty and single-character names are ignored
        with redact_names("남궁민수"):
            assert current_names() == ("남궁민수", "홍길동")
            worker = threading.Thread(target=lambda: seen_in_thread.append(current_names()))
            worker.start()
            worker.join()
        assert current_names() == ("홍길동",)
    assert current_names() == ()
    assert seen_in_thread == [()]

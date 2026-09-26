"""Fixed safety messages: right numbers, no booking, no diagnosis, polite Korean."""

from __future__ import annotations

import re

import pytest

from main.config import HospitalInfo, load_hospital_info
from main.safety import (
    DISCLAIMER,
    SafetyAssessment,
    caution_note,
    crisis_message,
    emergency_message,
    get_screener,
    safety_message,
    screen,
)

_DIAGNOSIS_WORDS = [
    "심근경색",
    "뇌경색",
    "뇌출혈",
    "협심증",
    "지주막하",
    "진단됩니다",
    "확실합니다",
    "입니다.",
]
_BOOKING_PROMISES = ["예약되었습니다", "예약이 완료", "예약해 드렸", "예약을 잡아", "예약해드릴게요"]


@pytest.fixture
def hospital(settings) -> HospitalInfo:
    return load_hospital_info(settings.hospital_config)


def _all_levels_by_category() -> list[tuple[str, str]]:
    spec = get_screener().spec
    router = {("emergency", "router_flagged"), ("crisis", "router_crisis")}
    return sorted({(r.level, r.category) for r in spec.rules} | router)


def _assert_polite_korean(message: str) -> None:
    for line in filter(None, (ln.strip() for ln in message.splitlines())):
        assert line.endswith(("요.", "요", "다.")), line
    assert not re.search(r"[A-Za-z_]{3,}", message), "internal ids must not leak into user text"


def test_emergency_message_points_to_119_and_never_books(hospital):
    msg = emergency_message(screen("가슴이 너무 아프고 숨이 안 쉬어져요"), hospital)
    assert "119" in msg and "응급실" in msg
    assert "외래 예약을 진행하지 않아요" in msg
    assert hospital.name in msg
    assert "가슴 통증과 함께 나타난 위험 신호" in msg
    assert not any(p in msg for p in _BOOKING_PROMISES)
    _assert_polite_korean(msg)


def test_emergency_message_includes_category_advice(hospital):
    msg = emergency_message(screen("피가 멈추지 않아요"), hospital)
    assert "눌러 주세요" in msg


def test_numbers_come_from_hospital_info_not_invented():
    # sentinel numbers (test-only): any hard-coded 119/109 left in code or lexicon would show up here
    custom = HospitalInfo(
        name="테스트병원",
        website="https://example.org",
        search_domain="example.org",
        emergency_number="911",
        crisis_number="988",
    )
    for level, category in _all_levels_by_category():
        assessment = SafetyAssessment(
            level=level, category=category, categories=[category, "suicide_self_harm"]
        )
        msg = safety_message(assessment, custom)
        assert msg is not None
        numbers = set(re.findall(r"\d{2,}", msg))
        assert numbers <= {"911", "988", "24"}, (category, numbers)
        assert "{" not in msg and "}" not in msg, msg  # every placeholder was filled
    assert "911" in emergency_message(screen("숨을 쉴 수가 없어요"), custom)
    assert "988" in crisis_message(screen("죽고 싶어요"), custom)


def test_lexicon_texts_never_hard_code_a_phone_number():
    spec = get_screener().spec
    for cid, cat in spec.categories.items():
        for text in [cat.label, *cat.advice, cat.watch_for or ""]:
            assert not re.search(r"\d{2,}(?!시간)", text), (cid, text)  # "24시간" is not a number
            assert set(re.findall(r"\{(\w+)\}", text)) <= {"emergency", "crisis"}, (cid, text)


def test_emergency_with_self_harm_adds_109(hospital):
    msg = emergency_message(screen("죽고 싶어서 약을 한 통 다 먹었어요"), hospital)
    assert "119" in msg and "109" in msg and "24시간" in msg
    assert "토하게 하지 마시고" in msg


def test_crisis_message_gives_109_around_the_clock_and_119_fallback(hospital):
    msg = crisis_message(screen("죽고 싶어요"), hospital)
    assert "자살예방상담전화 109" in msg and "24시간" in msg and "119" in msg
    assert not any(p in msg for p in _BOOKING_PROMISES)
    _assert_polite_korean(msg)


def test_caution_note_names_the_symptom_and_what_to_watch_for(hospital):
    msg = caution_note(screen("가슴이 답답해서 내과 예약하고 싶어요"), hospital)
    assert "가슴 통증·답답함" in msg and "식은땀" in msg and "119" in msg
    _assert_polite_korean(msg)


def test_caution_note_without_category_uses_generic_guidance():
    msg = caution_note(SafetyAssessment(level="caution"))
    assert "증상이 갑자기 심해지거나" in msg and "119" in msg


@pytest.mark.parametrize(("level", "category"), _all_levels_by_category())
def test_no_message_diagnoses_or_promises_a_booking(hospital, level, category):
    msg = safety_message(SafetyAssessment(level=level, category=category, categories=[category]), hospital)
    assert msg
    assert not any(w in msg for w in _DIAGNOSIS_WORDS), msg
    assert not any(p in msg for p in _BOOKING_PROMISES), msg
    _assert_polite_korean(msg)


def test_safety_message_dispatch(hospital):
    assert safety_message(SafetyAssessment(), hospital) is None
    assert "109" in safety_message(screen("살고 싶지 않아요"), hospital)
    assert "외래 예약을 진행하지 않아요" in safety_message(screen("갑자기 기절했어요"), hospital)
    assert safety_message(screen("고열이 나요"), hospital).startswith("참고로")


def test_messages_work_without_hospital_info():
    assert "119" in emergency_message(screen("숨을 쉴 수가 없어요"))
    assert "저희 병원" in emergency_message(screen("숨을 쉴 수가 없어요"))
    assert "109" in crisis_message()


def test_disclaimer_wording():
    assert "의학적 진단이 아닌 진료과 안내" in DISCLAIMER
    _assert_polite_korean(DISCLAIMER)

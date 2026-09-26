"""Date expression families: month context, native day counts, colloquial spellings, deadlines,
holidays. Each family has positives and hard negatives written for this file (not dataset rows)."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from main.nlu.dates import has_date_preference, parse_date_preference, slot_matches

TODAY = date(2025, 9, 30)  # Tuesday; matches the `clock` fixture
SEOUL = ZoneInfo("Asia/Seoul")
D = date


def _parse(text: str, today: date = TODAY) -> dict:
    p = parse_date_preference(text, today)
    return {k: v for k, v in p.model_dump().items() if v not in ([], None, "any")}


# --- a bare "D일" takes the month just named ------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "today", "expected"),
    [
        ("담달 7일에 갈게요", TODAY, {"dates": [D(2025, 10, 7)]}),
        ("다음 달은 12일이 좋아요", TODAY, {"dates": [D(2025, 10, 12)]}),
        ("다음달, 3일이요", TODAY, {"dates": [D(2025, 10, 3)]}),
        ("다음 달 되면 가능하면 20일로요", TODAY, {"dates": [D(2025, 10, 20)]}),
        ("11월에 4일이나 5일", TODAY, {"dates": [D(2025, 11, 4), D(2025, 11, 5)]}),
        ("다음 달 초에 6일", TODAY, {"dates": [D(2025, 10, 6)]}),
        # the month is "next" relative to today, also across a year boundary
        ("담달 9일", D(2025, 12, 15), {"dates": [D(2026, 1, 9)]}),
        ("다음 달 2일", D(2025, 9, 3), {"dates": [D(2025, 10, 2)]}),
    ],
)
def test_bare_day_takes_the_named_month(text, today, expected):
    assert _parse(text, today) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a bound on the day keeps the month as the other bound ("11월 중 5일 이후" = Nov 5–30)
        ("11월 중에 5일 이후", {"after": D(2025, 11, 5), "before": D(2025, 12, 1)}),
        ("다음 달 5일에서 10일 사이", {"after": D(2025, 10, 5), "before": D(2025, 10, 11)}),
        # no day: the month (part) stays a range
        ("다음 달 중순쯤", {"after": D(2025, 10, 11), "before": D(2025, 10, 21)}),
        ("이번 달 말에 가능해요?", {"after": D(2025, 9, 21), "before": D(2025, 10, 1)}),
        # a bare day without a month is still this month, else the next
        ("12일", {"dates": [D(2025, 10, 12)]}),
    ],
)
def test_month_context_does_not_swallow_bounds_or_ranges(text, expected):
    assert _parse(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("다음 달 말일", {"dates": [D(2025, 10, 31)]}),
        ("11월 말일에 가능할까요", {"dates": [D(2025, 11, 30)]}),
        ("담달 초", {"after": D(2025, 10, 1), "before": D(2025, 10, 11)}),
        ("다음 달 중순", {"after": D(2025, 10, 11), "before": D(2025, 10, 21)}),
        ("다음 달 말", {"after": D(2025, 10, 21), "before": D(2025, 11, 1)}),
        ("이번 달 말일까지", {"before": D(2025, 10, 1)}),
    ],
)
def test_month_parts(text, expected):
    assert _parse(text) == expected


# --- relative offsets ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("나흘 뒤에 갈게요", {"dates": [D(2025, 10, 4)]}),
        ("닷새 후", {"dates": [D(2025, 10, 5)]}),
        ("열흘 뒤 오전", {"dates": [D(2025, 10, 10)], "time_band": "morning"}),
        ("보름 후에 예약해 주세요", {"dates": [D(2025, 10, 15)]}),
        ("사흘 있다가", {"dates": [D(2025, 10, 3)]}),
        ("1주일 뒤", {"dates": [D(2025, 10, 7)]}),
        ("두 달 뒤", {"dates": [D(2025, 11, 30)]}),
        ("보름 안에", {"after": D(2025, 9, 30), "before": D(2025, 10, 16)}),
    ],
)
def test_native_day_counts_and_offsets(text, expected):
    assert _parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "보름 전에 다쳤어요",  # past, not a preference
        "열흘째 아파요",  # duration
        "나흘 동안 잠을 못 잤어요",
        "열이 나요",  # 열 is a fever here, not ten
        "보름달이 떴어요",
        "사흘",  # a count without 후/뒤/안에 is not a date
    ],
)
def test_native_counts_that_are_not_preferences(text):
    assert parse_date_preference(text, TODAY).is_empty


# --- colloquial spellings ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("월욜", {"weekdays": [0]}),
        ("목욜 오후", {"weekdays": [3], "time_band": "afternoon"}),
        ("토욜이나 일욜", {"weekdays": [5, 6]}),
        ("화욜은 안 되고 금욜", {"weekdays": [4]}),
        ("담주 수욜", {"dates": [D(2025, 10, 8)]}),
        ("담주금욜 3시", {"dates": [D(2025, 10, 10)], "exact_time": time(15, 0)}),
        ("낼", {"dates": [D(2025, 10, 1)]}),
        ("낼 오전에 돼요?", {"dates": [D(2025, 10, 1)], "time_band": "morning"}),
        ("낼모레", {"dates": [D(2025, 10, 2)]}),
        ("낼 모레 저녁", {"dates": [D(2025, 10, 2)], "time_band": "evening"}),
        ("다담주", {"after": D(2025, 10, 13), "before": D(2025, 10, 20)}),
        ("다담주 목요일", {"dates": [D(2025, 10, 16)]}),
    ],
)
def test_colloquial_spellings(text, expected):
    assert _parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "진료비는 제가 낼게요",  # 내다 (to pay), not tomorrow
        "서류 낼 때 뭐가 필요해요?",
        "진료비 낼 수 있어요?",
        "보험 서류 어디에 낼까요",
        "보낼게요",
        "무릎 때문에 가려고요",
        "욜로",
    ],
)
def test_colloquial_look_alikes_are_not_dates(text):
    assert parse_date_preference(text, TODAY).is_empty


# --- deadlines: "전까지" is exclusive, "까지" inclusive, "부터/이후" inclusive -------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15일 전까지", {"before": D(2025, 10, 15)}),
        ("15일 전까지 가능해요?", {"before": D(2025, 10, 15)}),
        ("20일 되기 전에", {"before": D(2025, 10, 20)}),
        ("20일이 되기 전에 가고 싶어요", {"before": D(2025, 10, 20)}),
        ("다음 달 15일 전까지", {"before": D(2025, 10, 15)}),
        ("10월 12일 넘기 전에", {"before": D(2025, 10, 12)}),
        ("15일 이전에 가능할까요", {"before": D(2025, 10, 15)}),
        ("15일 전에 진료 받고 싶어요", {"before": D(2025, 10, 15)}),
        ("15일까지", {"before": D(2025, 10, 16)}),
        ("15일부터", {"after": D(2025, 10, 15)}),
        ("15일 이후로 잡아 주세요", {"after": D(2025, 10, 15)}),
    ],
)
def test_deadlines_and_starts(text, expected):
    assert _parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "3일 전에 넘어졌어요",  # N days ago
        "3일 전에요",  # a bare answer to "언제 다치셨어요?"
        "5일 전부터 아파요",  # onset
        "3일 전까지는 괜찮았는데",  # until three days ago
        "2일 전에 삐었는데 계속 부어요",
        "일주일 전까지 예약해야 하나요?",  # a policy question, not a date
    ],
)
def test_past_n_days_are_not_deadlines(text):
    assert parse_date_preference(text, TODAY).is_empty


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15일 전에는 안 돼요", {"after": D(2025, 10, 15)}),  # refused "before 15" = from the 15th
        ("15일 이후는 어려워요", {"before": D(2025, 10, 15)}),
        ("15일까지는 안 됩니다", {"after": D(2025, 10, 16)}),
        ("15일부터는 힘들어요", {"before": D(2025, 10, 15)}),
        ("10월 10일 이전은 곤란해요", {"after": D(2025, 10, 10)}),
        ("10일 전후", {"dates": [D(2025, 10, 10)]}),  # around, not a bound
    ],
)
def test_refused_bounds_flip(text, expected):
    assert _parse(text) == expected


def test_exclusive_and_inclusive_deadlines_on_slots():
    def at(day: int) -> datetime:
        return datetime(2025, 10, day, 10, 0, tzinfo=SEOUL)

    before = parse_date_preference("15일 전까지", TODAY)
    until = parse_date_preference("15일까지", TODAY)
    start = parse_date_preference("15일부터", TODAY)
    assert slot_matches(at(14), before) and not slot_matches(at(15), before)
    assert slot_matches(at(15), until) and not slot_matches(at(16), until)
    assert slot_matches(at(15), start) and not slot_matches(at(14), start)


# --- public holidays are not guessed -------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "추석 연휴 끝나고요",
        "설날 전에",
        "크리스마스에 가능해요?",
        "어린이날 이후로",
        "한글날 전에 가고 싶어요",
        "개천절",
    ],
)
def test_holidays_stay_unparsed(text):
    assert parse_date_preference(text, TODAY).is_empty
    assert has_date_preference(text) is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10월 3일 개천절에", {"dates": [D(2025, 10, 3)]}),
        ("추석 끝나고 10월 10일", {"dates": [D(2025, 10, 10)]}),
        ("설 연휴 지나서 다음 주 화요일", {"dates": [D(2025, 10, 7)]}),
    ],
)
def test_holiday_with_a_stated_date_uses_the_date(text, expected):
    assert _parse(text) == expected

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from main.nlu.dates import (
    TimeWindow,
    describe_preference,
    has_date_preference,
    parse_date_preference,
    parse_time_window,
    slot_matches,
)
from main.nlu.schemas import DatePreference

TODAY = date(2025, 9, 30)  # Tuesday; matches the `clock` fixture
SEOUL = ZoneInfo("Asia/Seoul")
D = date


def _parse(text: str, today: date = TODAY) -> dict:
    p = parse_date_preference(text, today)
    return {k: v for k, v in p.model_dump().items() if v not in ([], None, "any")}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # relative days
        ("오늘", {"dates": [D(2025, 9, 30)]}),
        ("내일", {"dates": [D(2025, 10, 1)]}),
        ("모레", {"dates": [D(2025, 10, 2)]}),
        ("내일모레", {"dates": [D(2025, 10, 2)]}),
        ("글피", {"dates": [D(2025, 10, 3)]}),
        ("3일 후", {"dates": [D(2025, 10, 3)]}),
        ("이틀 뒤", {"dates": [D(2025, 10, 2)]}),
        ("2주 뒤", {"dates": [D(2025, 10, 14)]}),
        ("일주일 뒤에 예약하고 싶어요", {"dates": [D(2025, 10, 7)]}),
        ("한 달 뒤", {"dates": [D(2025, 10, 30)]}),
        # weeks (Monday-start); "다음 주" alone = [next Monday, next Sunday + 1)
        ("다음 주", {"after": D(2025, 10, 6), "before": D(2025, 10, 13)}),
        ("이번 주", {"after": D(2025, 9, 29), "before": D(2025, 10, 6)}),
        ("다다음주", {"after": D(2025, 10, 13), "before": D(2025, 10, 20)}),
        ("다음 주 화요일", {"dates": [D(2025, 10, 7)]}),
        ("다음주 일요일", {"dates": [D(2025, 10, 12)]}),
        ("이번 주 금요일", {"dates": [D(2025, 10, 3)]}),
        ("다다음 주 월요일이나 수요일", {"dates": [D(2025, 10, 13), D(2025, 10, 15)]}),
        ("이번 주말", {"dates": [D(2025, 10, 4), D(2025, 10, 5)]}),
        ("다음 주부터", {"after": D(2025, 10, 6)}),
        # weekdays without a week → a weekday filter
        ("목요일에 예약 가능해요?", {"weekdays": [3]}),
        ("화요일이나 목요일", {"weekdays": [1, 3]}),
        ("주말", {"weekdays": [5, 6]}),
        ("평일", {"weekdays": [0, 1, 2, 3, 4]}),
        ("월요일은 안 돼요, 화요일 좋아요", {"weekdays": [1]}),
        # calendar dates with rollover
        ("10월 7일", {"dates": [D(2025, 10, 7)]}),
        ("9월 30일", {"dates": [D(2025, 9, 30)]}),
        ("9월 29일", {"dates": [D(2026, 9, 29)]}),
        ("3월 26일 이후", {"after": D(2026, 3, 26)}),  # v1: 2025-09-26 (wrong month and year)
        ("10/7", {"dates": [D(2025, 10, 7)]}),
        ("2025-10-15", {"dates": [D(2025, 10, 15)]}),
        ("2026년 1월 2일", {"dates": [D(2026, 1, 2)]}),
        ("내년 3월 2일", {"dates": [D(2026, 3, 2)]}),
        ("2월 30일", {}),
        # bare day of month: this month if not past, else the next month that has it
        ("30일", {"dates": [D(2025, 9, 30)]}),
        ("15일", {"dates": [D(2025, 10, 15)]}),
        ("31일", {"dates": [D(2025, 10, 31)]}),
        ("10월 7일이나 8일", {"dates": [D(2025, 10, 7), D(2025, 10, 8)]}),
        # months
        ("다음 달", {"after": D(2025, 10, 1), "before": D(2025, 11, 1)}),
        ("다음 달 5일", {"dates": [D(2025, 10, 5)]}),
        ("11월", {"after": D(2025, 11, 1), "before": D(2025, 12, 1)}),
        ("11월 말", {"after": D(2025, 11, 21), "before": D(2025, 12, 1)}),
        ("다음 달 초", {"after": D(2025, 10, 1), "before": D(2025, 10, 11)}),
        ("이번 달 말", {"after": D(2025, 9, 21), "before": D(2025, 10, 1)}),
        ("3월", {"after": D(2026, 3, 1), "before": D(2026, 4, 1)}),
        # bounds: after inclusive, before exclusive
        ("10월 5일 이후", {"after": D(2025, 10, 5)}),
        ("10월 5일부터", {"after": D(2025, 10, 5)}),
        ("10월 5일 지나서", {"after": D(2025, 10, 6)}),
        ("10월 5일 전", {"before": D(2025, 10, 5)}),
        ("10월 5일 이전에", {"before": D(2025, 10, 5)}),
        ("10월 5일까지", {"before": D(2025, 10, 6)}),
        ("내일 이후", {"after": D(2025, 10, 1)}),
        ("10월 5일부터 10일까지", {"after": D(2025, 10, 5), "before": D(2025, 10, 11)}),
        ("10/5~10/10", {"after": D(2025, 10, 5), "before": D(2025, 10, 11)}),
        ("이번 주 말고 다음 주", {"after": D(2025, 10, 6), "before": D(2025, 10, 13)}),
        ("이번주말고 다음주", {"after": D(2025, 10, 6), "before": D(2025, 10, 13)}),  # "말고", not 주말
        ("11월 말고 12월에 가능해요?", {"after": D(2025, 12, 1), "before": D(2026, 1, 1)}),  # not 월말
        ("10월 10일 전후", {"dates": [D(2025, 10, 10)]}),  # "전후" = around, not "before"
        # "N일 안에" is a duration from today, not the Nth day of the month
        ("일주일 이내", {"after": D(2025, 9, 30), "before": D(2025, 10, 8)}),
        ("30일 이내", {"after": D(2025, 9, 30), "before": D(2025, 10, 31)}),
        ("2주 안에", {"after": D(2025, 9, 30), "before": D(2025, 10, 15)}),
        ("다음 주 안에", {"before": D(2025, 10, 13)}),
        # a weekday next to explicit dates is an alternative day, not an (empty) filter
        ("내일이나 목요일", {"dates": [D(2025, 10, 1), D(2025, 10, 2)]}),
        ("목요일이나 내일", {"dates": [D(2025, 10, 1), D(2025, 10, 2)]}),
        ("내일이나 주말", {"dates": [D(2025, 10, 1), D(2025, 10, 4), D(2025, 10, 5)]}),
        ("목요일 10월 9일", {"dates": [D(2025, 10, 9)]}),  # restated before the date
        # times; morning < 12:00, afternoon 12:00–17:59, evening >= 18:00
        ("오전", {"time_band": "morning"}),
        ("아침에", {"time_band": "morning"}),
        ("점심때", {"time_band": "afternoon"}),
        ("오후", {"time_band": "afternoon"}),
        ("저녁", {"time_band": "evening"}),
        ("점심 전", {"time_band": "morning"}),
        ("오전이나 오후", {}),
        ("오전 말고 오후", {"time_band": "afternoon"}),
        ("3시", {"exact_time": time(15, 0)}),  # clinic hours: "3시" means 15:00
        ("세 시", {"exact_time": time(15, 0)}),
        ("10시", {"exact_time": time(10, 0)}),
        ("3시 반", {"exact_time": time(15, 30)}),
        ("10시 30분", {"exact_time": time(10, 30)}),
        ("14:30", {"exact_time": time(14, 30)}),
        ("오후 3시", {"time_band": "afternoon", "exact_time": time(15, 0)}),
        ("오전 11시", {"time_band": "morning", "exact_time": time(11, 0)}),
        ("저녁 7시", {"time_band": "evening", "exact_time": time(19, 0)}),
        ("네 시간 걸려요", {}),
        ("정오에 가능해요?", {"exact_time": time(12, 0)}),
        ("아침마다 허리가 뻣뻣해요", {}),  # when the symptom happens, not a preferred time
        ("밤만 되면 무릎이 쑤셔요", {}),
        # combinations
        (
            "다음 주 화요일 오후 3시",
            {"dates": [D(2025, 10, 7)], "time_band": "afternoon", "exact_time": time(15, 0)},
        ),
        ("내일모레 오전", {"dates": [D(2025, 10, 2)], "time_band": "morning"}),
        ("평일 오후", {"weekdays": [0, 1, 2, 3, 4], "time_band": "afternoon"}),
        ("10월 5일 이후 오전", {"after": D(2025, 10, 5), "time_band": "morning"}),
        # a weekday right after a date only restates it
        ("11월 5일 수요일 오전", {"dates": [D(2025, 11, 5)], "time_band": "morning"}),
        (
            "10/2 (목) 오후 2시 반",
            {"dates": [D(2025, 10, 2)], "time_band": "afternoon", "exact_time": time(14, 30)},
        ),
    ],
)
def test_parse_date_preference(text, expected):
    assert _parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "010-1234-5678",  # v1 `_has_date_preference` said True
        "01012345678",
        "홍길동 010-1234-5678",
        "2번이요",
        "3일 전에 넘어졌어요",  # past, not a preference
        "지난주 화요일에 다쳤어요",
        "어제부터 무릎이 아파요",
        "2주 전부터 허리가 아파요",
        "가능한 시간 있어요?",  # v1 counted "가능한" as a date preference
        "시간 있어요?",
        "무릎이 아파요",
        "",
    ],
)
def test_no_date_preference(text):
    assert parse_date_preference(text, TODAY).is_empty
    assert has_date_preference(text) is False


def test_december_to_january_rollover():
    dec20 = date(2025, 12, 20)
    assert _parse("12월 31일 이후", dec20) == {"after": D(2025, 12, 31)}
    assert _parse("1월 3일", dec20) == {"dates": [D(2026, 1, 3)]}
    assert _parse("1/3", dec20) == {"dates": [D(2026, 1, 3)]}
    assert _parse("5일", dec20) == {"dates": [D(2026, 1, 5)]}
    assert _parse("다음 주", dec20) == {"after": D(2025, 12, 22), "before": D(2025, 12, 29)}
    assert _parse("다음 달", dec20) == {"after": D(2026, 1, 1), "before": D(2026, 2, 1)}
    assert _parse("1월", dec20) == {"after": D(2026, 1, 1), "before": D(2026, 2, 1)}


def test_within_n_days_is_relative_to_today():
    oct15 = date(2025, 10, 15)  # "3일 안에" is not "by the 3rd" (which would be November 3rd here)
    assert _parse("3일 안에", oct15) == {"after": D(2025, 10, 15), "before": D(2025, 10, 19)}
    assert _parse("10일 안에", oct15) == {"after": D(2025, 10, 15), "before": D(2025, 10, 26)}


def test_parser_is_pure_and_deterministic():
    first = parse_date_preference("다음 주 화요일 오후 3시", TODAY)
    assert all(parse_date_preference("다음 주 화요일 오후 3시", TODAY) == first for _ in range(5))
    assert parse_date_preference("내일", date(2026, 2, 28)).dates == [date(2026, 3, 1)]


@pytest.mark.parametrize(
    ("text", "window"),
    [
        ("3시 이후", TimeWindow(start=time(15, 0))),
        ("오후 3시부터", TimeWindow(start=time(15, 0))),
        ("2시 넘어서", TimeWindow(start=time(14, 0), start_inclusive=False)),
        ("11시 전", TimeWindow(end=time(11, 0))),
        ("오전 11시까지", TimeWindow(end=time(11, 0), end_inclusive=True)),
        ("3시", TimeWindow()),
        # ranges: both bounds, end inclusive
        ("3시에서 5시 사이", TimeWindow(start=time(15, 0), end=time(17, 0), end_inclusive=True)),
        ("오후 1시~3시", TimeWindow(start=time(13, 0), end=time(15, 0), end_inclusive=True)),
        ("3시부터 5시", TimeWindow(start=time(15, 0), end=time(17, 0), end_inclusive=True)),
        ("4시 넘어서 5시 전", TimeWindow(start=time(16, 0), end=time(17, 0), start_inclusive=False)),
        ("3시 전후", TimeWindow()),  # around 3: an exact time, not "before 3"
    ],
)
def test_parse_time_window(text, window):
    assert parse_time_window(text) == window
    if not window.is_empty:
        assert parse_date_preference(text, TODAY).exact_time is None


# --- slot_matches ----------------------------------------------------------------------------------
def _slot(y, m, d, hh, mm=0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=SEOUL)


@pytest.mark.parametrize(
    ("text", "slot", "ok"),
    [
        ("다음 주 화요일", _slot(2025, 10, 7, 9), True),
        ("다음 주 화요일", _slot(2025, 10, 8, 9), False),
        ("다음 주", _slot(2025, 10, 6, 9), True),
        ("다음 주", _slot(2025, 10, 12, 16), True),
        ("다음 주", _slot(2025, 10, 13, 9), False),  # before is exclusive
        ("목요일", _slot(2025, 10, 2, 10), True),
        ("목요일", _slot(2025, 10, 3, 10), False),
        ("오전", _slot(2025, 10, 2, 11, 30), True),
        ("오전", _slot(2025, 10, 2, 12, 0), False),
        ("오후", _slot(2025, 10, 2, 12, 0), True),
        ("오후", _slot(2025, 10, 2, 17, 59), True),
        ("오후", _slot(2025, 10, 2, 18, 0), False),
        ("저녁", _slot(2025, 10, 2, 18, 0), True),
        ("10월 5일 이후 오후 3시", _slot(2025, 10, 7, 15), True),
        ("10월 5일 이후 오후 3시", _slot(2025, 10, 7, 15, 30), False),
        ("10월 5일 이후 오후 3시", _slot(2025, 10, 2, 15), False),
        ("", _slot(2025, 10, 2, 15), True),
    ],
)
def test_slot_matches(text, slot, ok):
    assert slot_matches(slot, parse_date_preference(text, TODAY)) is ok


def test_slot_matches_converts_to_seoul_time():
    pref = parse_date_preference("10월 7일 오후 3시", TODAY)
    utc = datetime(2025, 10, 7, 6, 0, tzinfo=UTC)  # 15:00 KST
    assert slot_matches(utc, pref)


def test_a_later_time_in_another_clause_does_not_close_the_range():
    text = "3시부터 가능하고 모레 10시도 돼요"
    assert parse_time_window(text) == TimeWindow(start=time(15, 0))
    assert parse_date_preference(text, TODAY).exact_time == time(10, 0)


def test_time_range_is_a_window_not_an_exact_time():
    text = "내일 3시에서 5시 사이"
    pref, window = parse_date_preference(text, TODAY), parse_time_window(text)
    assert pref.exact_time is None
    hours = [h for h in (14, 15, 16, 17, 18) if slot_matches(_slot(2025, 10, 1, h), pref, window)]
    assert hours == [15, 16, 17]
    assert parse_date_preference("3시 전후", TODAY).exact_time == time(15, 0)


def test_slot_matches_with_time_window():
    window = parse_time_window("3시 이후")
    pref = parse_date_preference("3시 이후", TODAY)
    assert slot_matches(_slot(2025, 10, 7, 15), pref, window)
    assert slot_matches(_slot(2025, 10, 7, 16, 30), pref, window)
    assert not slot_matches(_slot(2025, 10, 7, 14, 30), pref, window)
    exclusive = parse_time_window("11시 전")
    assert slot_matches(_slot(2025, 10, 7, 10, 30), DatePreference(), exclusive)
    assert not slot_matches(_slot(2025, 10, 7, 11), DatePreference(), exclusive)


# --- describe_preference -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("다음 주 화요일 오후 3시", "10월 7일(화), 오후 3시"),
        ("다음 주", "10월 6일(월)~10월 12일(일)"),
        ("3월 26일 이후", "3월 26일(목)부터"),
        ("10월 5일까지", "10월 5일(일)까지"),
        ("화요일이나 목요일 오전", "화·목요일, 오전"),
        ("주말", "주말"),
        ("평일 저녁", "평일, 저녁"),
        ("3시 반", "오후 3시 30분"),
        ("다음주 평일", "10월 6일(월) 외 4일"),
        ("", "날짜·시간 상관없음"),
    ],
)
def test_describe_preference(text, expected):
    assert describe_preference(parse_date_preference(text, TODAY)) == expected


def test_describe_preference_with_window():
    text = "오후 3시 이후"
    assert describe_preference(parse_date_preference(text, TODAY), parse_time_window(text)) == "오후 3시부터"
    assert describe_preference(DatePreference(), parse_time_window("11시 전")) == "오전 11시 전"

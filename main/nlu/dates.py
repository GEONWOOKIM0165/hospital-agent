"""Deterministic Korean date/time preference parser.

``parse_date_preference("다음 주 화요일 오후", today)`` → :class:`DatePreference`. The parser is
pure: *today* is injected and nothing reads the clock, so "내일" means the same thing in tests,
offline evaluation and production. One bound convention is used everywhere:
``after`` is inclusive and ``before`` is exclusive ("다음 주" = [next Monday, the Monday after)).

Phone numbers are blanked before parsing (``010-1234-5678`` is never a date) and past references
("3일 전에 다쳤어요", "지난주 화요일") are consumed without producing a preference. Colloquial
spellings ("담주 수욜", "낼", "다담주") are rewritten to the standard form first. Public holidays
("추석", "설날 전에") are deliberately *not* resolved: without a maintained holiday calendar a
guess would be a fabricated date, so they stay unparsed unless a date is also stated.
Time bounds such as "3시 이후" do not fit :class:`DatePreference` (it only has ``exact_time``);
they are returned separately by :func:`parse_time_window` and honoured by :func:`slot_matches`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from main.nlu.normalizers import has_past_tense, normalize_text, remove_phones
from main.nlu.schemas import DatePreference, TimeBand

SEOUL = ZoneInfo("Asia/Seoul")
_WEEKDAYS_KO = "월화수목금토일"  # index = date.weekday() (0 = Monday)
_MASK = "\x00"
_REFERENCE_DAY = date(2000, 1, 3)  # for date-independent questions ("is there a date at all?")

# Time bands: morning < 12:00, afternoon 12:00–17:59, evening >= 18:00.
_NOON, _SIX_PM = time(12, 0), time(18, 0)
_BAND_WORDS: dict[str, TimeBand] = {
    "오전": "morning", "아침": "morning", "새벽": "morning",
    "점심": "afternoon", "오후": "afternoon", "낮": "afternoon",
    "저녁": "evening", "밤": "evening", "퇴근": "evening",
}  # fmt: skip
# "점심 전" is the morning, "저녁 전"/"퇴근 전" the afternoon.
_BAND_BEFORE: dict[str, TimeBand] = {"점심": "morning", "저녁": "afternoon", "퇴근": "afternoon"}
_BAND_LABEL = {"morning": "오전", "afternoon": "오후", "evening": "저녁"}

# --- regex building blocks ------------------------------------------------------------------------
_WEEKDAY_WORD = r"[월화수목금토일]요일"
_DAY_SET = rf"(?:{_WEEKDAY_WORD}|주말|평일)"
_SET_JOIN = r"\s*(?:이나|나|,|또는|아니면|혹은|이랑|랑|하고|과|와|및|/|·)?\s*"
_DAY_LIST = rf"{_DAY_SET}(?:{_SET_JOIN}{_DAY_SET})*"
_YEAR_WORD = r"(?:(?P<yr>내년|올해|금년)\s*)?"
# Native numerals used with a unit ("두 달", "일주일") and native day counts, which carry the unit
# themselves ("사흘 뒤" = 3 days later, "보름 안에" = within 15 days).
_NATIVE_COUNT = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8,
                 "아홉": 9, "열": 10, "일": 1}  # fmt: skip
_DAY_COUNT = {"하루": 1, "이틀": 2, "사흘": 3, "나흘": 4, "닷새": 5, "엿새": 6, "이레": 7,
              "여드레": 8, "아흐레": 9, "열흘": 10, "보름": 15}  # fmt: skip
_DAY_COUNT_ALT = "|".join(sorted(_DAY_COUNT, key=len, reverse=True))
_COUNT_ALT = "|".join(sorted([*_NATIVE_COUNT, *_DAY_COUNT], key=len, reverse=True))

# Colloquial spellings rewritten to the standard form before any extractor runs, so the patterns
# below only know the standard vocabulary: "담주 수욜" = "담주 수요일", "낼 오전" = "내일 오전".
_COLLOQUIAL: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([월화수목금토일])욜"), r"\1요일"),
    (re.compile(r"(?<![가-힣])낼\s*모레"), "내일모레"),
    # "낼" is also the verb 내다 (to pay / hand in) before an ending or a bound noun:
    # "낼게요", "낼까요", "낼 수 있어요", "낼 거예요", "낼 때".
    (re.compile(r"(?<![가-힣])낼(?![게께까래])(?!\s*(?:수(?![가-힣])|거|것|때|건|줄|테))"), "내일"),
    (re.compile(r"(?<![가-힣])다담(?=\s*[주달])"), "다다음"),
)

_ABS_RE = re.compile(r"(?<!\d)(\d{4})\s*[-./년]\s*(\d{1,2})\s*[-./월]\s*(\d{1,2})\s*일?(?!\d)")
_MONTH_DAY_RE = re.compile(
    rf"{_YEAR_WORD}(?<![\d.])(?P<m>\d{{1,2}})\s*월\s*(?P<d>\d{{1,2}})\s*일(?!\s*(?:간|째|동안))"
)
_SLASH_RE = re.compile(r"(?<![\d/.\-:])(\d{1,2})\s*/\s*(\d{1,2})(?![\d/:])")
# "D일 전" is either "D days ago" or "before the D-th": the ``dayref`` alternative is only consumed
# as the past when it is not a deadline (see ``_is_deadline``: "15일 전까지 가능해요" is a bound).
_PAST_RE = re.compile(
    rf"어제|그제|그저께|엊그제|(?:지난|저번)\s*(?:주(?:\s*(?:의|에)?\s*{_DAY_LIST})?|달)|작년|"
    r"(?P<dayref>(?<![\d.\-/:])\d{1,2}\s*일\s*전(?!후))|"
    rf"(?:\d{{1,2}}|{_COUNT_ALT}|며칠|몇)\s*(?:일|주일|주|달|개월|년)\s*(?:전(?!후)|째|간|동안)|"
    rf"(?:{_DAY_COUNT_ALT}|며칠|한참)\s*(?:전|째|동안)"
)
_DEADLINE_TAIL_RE = re.compile(r"^\s*(?P<p>까지|에(?:는|도|만)?)(?P<rest>[^.!?;,\n]*)")
_CONNECTIVE_RE = re.compile(r"(?:는데|은데|지만)")
_REL_DAY_RE = re.compile(r"(?<![가-힣])(내일\s*모레|모레|글피|오늘|내일|금일)")
_REL_OFFSET_RE = re.compile(
    rf"(?<![\d가-힣])(?P<n>\d{{1,2}}|{_COUNT_ALT})\s*(?P<unit>일|주일|주|달|개월)?"
    r"\s*(?:후|뒤|있다가|지나서)"
)
# "말" right before 고/구 is "말고" (= not), not "주말"/"월말": "이번주말고 다음주", "11월 말고 12월".
_END = r"말(?![고구])"
_PART = rf"(?P<part>초|중순|중|말일|{_END})"  # 말일 = the last day
_WEEK_RE = re.compile(
    rf"(?P<scope>다다음|다음\s*다음|이번|요번|다음|담)\s*주(?P<end>{_END})?(?!\s*(?:후|뒤|전|간|차|일(?!요일)))"
    rf"(?:\s*(?:의|에|에는|중에?)?\s*(?P<set>{_DAY_LIST}))?"
)
_MONTH_SCOPE_RE = re.compile(
    r"(?P<scope>다다음|이번|요번|다음|담)\s*달"
    rf"(?:\s*(?:의|에)?\s*(?P<d>\d{{1,2}})\s*일(?!\s*(?:간|째|동안))|\s*{_PART})?"
)
_MONTH_RE = re.compile(rf"{_YEAR_WORD}(?<![\d.\-/])(?P<m>\d{{1,2}})\s*월(?!\s*\d)(?:\s*{_PART})?")
# "3일 안에", "일주일 이내", "한 달 안으로": within N days/weeks/months from today.
_WITHIN_RE = re.compile(
    rf"(?<![\d가-힣])(?P<n>\d{{1,2}}|{_COUNT_ALT})\s*(?P<unit>일|주일|주|달|개월)?"
    r"\s*(?:이내|안에|안으로|내로|내에)"
)
_DAY_ONLY_RE = re.compile(r"(?<![\d.\-/:])(\d{1,2})\s*일(?!\s*(?:간|째|동안|치|분|주일|요일|정도|이상|마다))")
_DAY_LIST_RE = re.compile(_DAY_LIST)

# Bound semantics: 이후/부터 → ``after`` = that day (inclusive); 지나서/넘어서/후로 → the day after;
# 까지/이내 → ``before`` = the day after (the day itself included); 전/이전/전까지/되기 전 → ``before``
# = that day (excluded: "15일 전까지" means the 14th at the latest). "이전" follows everyday usage
# (= 전), not the legal reading that includes the day. "전후" (= around) is listed so that it is not
# read as "전"; it maps to no bound.
_RELATION_RE = re.compile(
    r"^\s*(?:에|의)?\s*(?P<rel>(?:이|가)?\s*(?:되기|넘기|지나기)\s*전|"
    r"이후|부터|에서|지나서|넘어서|후로|뒤로|이내|안에|까지|사이|이전|전후|전|[~∼〜])"
)
_REL_KIND = {
    "이후": "after", "부터": "after", "에서": "after", "~": "after", "∼": "after", "〜": "after",
    "지나서": "after_excl", "넘어서": "after_excl", "후로": "after_excl", "뒤로": "after_excl",
    "까지": "before_incl", "사이": "before_incl", "이내": "before_incl", "안에": "before_incl",
    "전": "before", "이전": "before",
}  # fmt: skip
_TILDE_BEFORE_RE = re.compile(r"[~∼〜]\s*$")
_EXCLUDED_RE = re.compile(
    r"^\s*(?:은|는|에는|엔)?\s*(?:말고|빼고|제외|안\s*돼|안\s*되|안\s*됩|싫|어렵|어려워|힘들|불가|곤란)"
)

_HOUR_WORDS = {"열두": 12, "열한": 11, "열": 10, "한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5,
               "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}  # fmt: skip
_BAND_PREFIX = r"(?P<band>오전|오후|아침|낮|저녁|밤|새벽)"
# "시" must not start another word (시간, 시작, 시험, 시술 ...).
_AFTER_SI = r"(?=$|[^가-힣]|에|반|까지|부터|이후|이전|전|쯤|경|정각|로|으로|요|이요|이나|나|도|가|는|께|즈음|넘|지나|정도)"
_TIME_RE = re.compile(
    rf"(?:{_BAND_PREFIX}\s*|(?<![\d:가-힣]))"
    rf"(?P<h>\d{{1,2}}|{'|'.join(sorted(_HOUR_WORDS, key=len, reverse=True))})\s*시{_AFTER_SI}"
    r"(?:\s*(?P<half>반)|\s*(?P<min>\d{1,2})\s*분)?"
)
_CLOCK_RE = re.compile(rf"(?:{_BAND_PREFIX}\s*|(?<![\d:]))(?P<h>\d{{1,2}}):(?P<min>\d{{2}})(?![\d:])")
_NOON_RE = re.compile(r"정오")
_TIME_RELATION_RE = re.compile(
    r"^\s*(?:에|쯤|경|정각)?\s*(?P<rel>이후|부터|에서|넘어서|넘어|지나서|이전|전후|전|까지|사이|[~∼〜])"
)
_BAND_RE = re.compile(
    r"(?P<w>오전|오후|아침|점심|저녁|새벽|퇴근)|(?<![가-힣])(?P<s>낮|밤)(?=$|[^가-힣]|에|엔|중|시|이나|도|으로|쯤)"
)
_HABITUAL_RE = re.compile(r"^\s*(?:마다|만\s*되면|이면\s*(?:항상|늘))")
_BAND_BEFORE_RE = re.compile(r"^\s*(?:시간\s*)?(?:전|이전)")


@dataclass(frozen=True)
class TimeWindow:
    """Time-of-day bounds ("3시 이후", "11시 전") that :class:`DatePreference` cannot express."""

    start: time | None = None
    end: time | None = None
    start_inclusive: bool = True
    end_inclusive: bool = False

    @property
    def is_empty(self) -> bool:
        return self.start is None and self.end is None

    def contains(self, t: time) -> bool:
        if self.start is not None and (t < self.start or (t == self.start and not self.start_inclusive)):
            return False
        return not (self.end is not None and (t > self.end or (t == self.end and not self.end_inclusive)))


@dataclass(eq=False)
class _Hit:
    start: int
    end: int
    dates: tuple[date, ...] = ()
    span: tuple[date, date] | None = None  # [first, end)
    weekdays: tuple[int, ...] = ()
    month_ctx: tuple[int, int] | None = None  # (year, month) for a following bare "D일"
    # Bare "D일" hits that took their month from this hit ("다음 달은 5일" → the 5th of next month).
    context_users: list[_Hit] = field(default_factory=list)

    @property
    def lower(self) -> date | None:
        return self.dates[0] if self.dates else (self.span[0] if self.span else None)

    @property
    def upper(self) -> date | None:
        """Exclusive upper bound."""
        if self.dates:
            return self.dates[-1] + timedelta(days=1)
        return self.span[1] if self.span else None


@dataclass
class _Scan:
    text: str  # normalised, phones blanked
    masked: str = ""
    hits: list[_Hit] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.masked = self.text

    def run(
        self,
        regex: re.Pattern[str],
        build: Callable[[re.Match[str]], _Hit | None],
        consume: Callable[[re.Match[str]], bool] | None = None,
    ) -> None:
        """Apply one extractor; matched spans are masked even when they build nothing, unless
        ``consume`` says a match is not this extractor's to take (it is left for later ones)."""
        spans = []
        for m in regex.finditer(self.masked):
            if consume is not None and not consume(m):
                continue
            spans.append((m.start(), m.end()))
            hit = build(m)
            if hit is not None:
                self.hits.append(hit)
        for start, end in spans:
            self.masked = self.masked[:start] + _MASK * (end - start) + self.masked[end:]


# --- calendar helpers -------------------------------------------------------------------------------
def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _next_month(year: int, month: int, n: int = 1) -> tuple[int, int]:
    index = year * 12 + (month - 1) + n
    return index // 12, index % 12 + 1


def _add_months(d: date, n: int) -> date:
    year, month = _next_month(d.year, d.month, n)
    for day in (d.day, 30, 29, 28):
        cand = _safe_date(year, month, day)
        if cand:
            return cand
    raise AssertionError("unreachable")


def _explicit_year(word: str | None, today: date) -> int | None:
    if word == "내년":
        return today.year + 1
    if word in ("올해", "금년"):
        return today.year
    return None


def _month_day(month: int, day: int, today: date, year: int | None) -> date | None:
    """``M월 D일``: this year, or next year when that day has already passed."""
    if year is not None:
        return _safe_date(year, month, day)
    cand = _safe_date(today.year, month, day)
    if cand is not None and cand >= today:
        return cand
    return _safe_date(today.year + 1, month, day)


def _day_of_month(day: int, today: date, ctx: tuple[int, int] | None) -> date | None:
    """``D일``: in the month just mentioned, else this month if not past, else the next month having it."""
    if ctx is not None:
        return _safe_date(ctx[0], ctx[1], day)
    year, month = today.year, today.month
    for _ in range(13):
        cand = _safe_date(year, month, day)
        if cand is not None and cand >= today:
            return cand
        year, month = _next_month(year, month)
    return None


def _month_hit(m: re.Match[str], year: int, month: int) -> _Hit:
    """A month (or its 초/중순/말) as a span; its 말일 as the single last day."""
    if m["part"] == "말일":
        last = date(*_next_month(year, month), 1) - timedelta(days=1)
        return _Hit(m.start(), m.end(), dates=(last,), month_ctx=(year, month))
    return _Hit(m.start(), m.end(), span=_month_span(year, month, m["part"]), month_ctx=(year, month))


def _month_span(year: int, month: int, part: str | None) -> tuple[date, date]:
    """[first, end) of a month or of its 초 (1–10) / 중순 (11–20) / 말 (21–end)."""
    first, after = date(year, month, 1), date(*_next_month(year, month), 1)
    if part == "초":
        return first, first.replace(day=11)
    if part == "중순":
        return first.replace(day=11), first.replace(day=21)
    if part == "말":
        return first.replace(day=21), after
    return first, after


def _offset(today: date, n: int, unit: str) -> date:
    if unit in ("달", "개월"):
        return _add_months(today, n)
    return today + (timedelta(days=n) if unit == "일" else timedelta(weeks=n))


def _next_weekday(today: date, weekday: int) -> date:
    return today + timedelta(days=(weekday - today.weekday()) % 7)


def _weekdays_in(text: str) -> tuple[int, ...]:
    days: set[int] = set()
    for word in re.findall(rf"{_WEEKDAY_WORD}|주말|평일", text):
        if word == "주말":
            days |= {5, 6}
        elif word == "평일":
            days |= {0, 1, 2, 3, 4}
        else:
            days.add(_WEEKDAYS_KO.index(word[0]))
    return tuple(sorted(days))


def _count(token: str) -> int:
    if token.isdigit():
        return int(token)
    return _DAY_COUNT[token] if token in _DAY_COUNT else _NATIVE_COUNT[token]


def _canonical_spelling(text: str) -> str:
    for pattern, standard in _COLLOQUIAL:
        text = pattern.sub(standard, text)
    return text


def _is_deadline(text: str, end: int) -> bool:
    """Is the "D일 전" ending at ``end`` a bound ("before the D-th") rather than "D days ago"?

    "전까지" is a deadline unless its clause is in the past tense ("3일 전까지 괜찮았는데" = until
    three days ago); "전에" only when a non-past predicate follows ("15일 전에 가능할까요?"), so a
    bare answer "3일 전에요" or "3일 전에 넘어졌어요" stays in the past. "전부터" is always the past
    (the onset of a symptom: "3일 전부터 아파요").
    """
    m = _DEADLINE_TAIL_RE.match(text[end:])
    if m is None:
        return False
    clause = _CONNECTIVE_RE.split(m["rest"], maxsplit=1)[0]
    if has_past_tense(clause):
        return False
    if m["p"] == "까지":
        return True
    return len(re.sub(r"[^가-힣]|요$", "", clause.strip())) >= 2


# --- extraction --------------------------------------------------------------------------------------
def _extract_dates(scan: _Scan, today: date) -> None:
    monday = today - timedelta(days=today.weekday())

    def absolute(m: re.Match[str]) -> _Hit | None:
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return _Hit(m.start(), m.end(), dates=(d,), month_ctx=(d.year, d.month)) if d else None

    def month_day(m: re.Match[str]) -> _Hit | None:
        d = _month_day(int(m["m"]), int(m["d"]), today, _explicit_year(m["yr"], today))
        return _Hit(m.start(), m.end(), dates=(d,), month_ctx=(d.year, d.month)) if d else None

    def slash(m: re.Match[str]) -> _Hit | None:
        d = _month_day(int(m.group(1)), int(m.group(2)), today, None)
        return _Hit(m.start(), m.end(), dates=(d,), month_ctx=(d.year, d.month)) if d else None

    def relative_day(m: re.Match[str]) -> _Hit:
        word = re.sub(r"\s+", "", m.group(1))
        offset = {"오늘": 0, "금일": 0, "내일": 1, "모레": 2, "내일모레": 2, "글피": 3}[word]
        return _Hit(m.start(), m.end(), dates=(today + timedelta(days=offset),))

    def count_unit(m: re.Match[str]) -> tuple[int, str] | None:
        unit = m["unit"]
        if m["n"] in _DAY_COUNT:  # "사흘 뒤", "보름 안에": the unit is part of the word
            return (_DAY_COUNT[m["n"]], "일") if unit is None else None
        if unit is None:  # a bare "3 뒤" / "두 뒤" is not a date
            return None
        return _count(m["n"]), unit

    def relative_offset(m: re.Match[str]) -> _Hit | None:
        parsed = count_unit(m)
        return _Hit(m.start(), m.end(), dates=(_offset(today, *parsed),)) if parsed else None

    def within(m: re.Match[str]) -> _Hit | None:
        parsed = count_unit(m)
        if parsed is None:
            return None
        return _Hit(m.start(), m.end(), span=(today, _offset(today, *parsed) + timedelta(days=1)))

    def week(m: re.Match[str]) -> _Hit:
        scope = re.sub(r"\s+", "", m["scope"])
        offset = {"이번": 0, "요번": 0, "다음": 1, "담": 1, "다다음": 2, "다음다음": 2}[scope]
        start = monday + timedelta(weeks=offset)
        days = (5, 6) if m["end"] else (_weekdays_in(m["set"]) if m["set"] else ())
        if days:
            return _Hit(m.start(), m.end(), dates=tuple(start + timedelta(days=i) for i in days))
        return _Hit(m.start(), m.end(), span=(start, start + timedelta(weeks=1)))

    def month_scope(m: re.Match[str]) -> _Hit | None:
        offset = {"이번": 0, "요번": 0, "다음": 1, "담": 1, "다다음": 2}[m["scope"]]
        year, month = _next_month(today.year, today.month, offset)
        if m["d"]:
            d = _safe_date(year, month, int(m["d"]))
            return _Hit(m.start(), m.end(), dates=(d,), month_ctx=(year, month)) if d else None
        return _month_hit(m, year, month)

    def month(m: re.Match[str]) -> _Hit | None:
        mm = int(m["m"])
        if not 1 <= mm <= 12:
            return None
        year = _explicit_year(m["yr"], today)
        if year is None:
            year = today.year if mm >= today.month else today.year + 1
        return _month_hit(m, year, mm)

    scan.run(_ABS_RE, absolute)
    scan.run(_MONTH_DAY_RE, month_day)
    scan.run(_SLASH_RE, slash)
    # "3일 전에 다쳤어요", "지난주 화요일": not a preference; "15일 전까지" is left to "D일" below.
    scan.run(_PAST_RE, lambda m: None, lambda m: not (m["dayref"] and _is_deadline(scan.text, m.end())))
    scan.run(_WITHIN_RE, within)  # before "D일": "3일 안에" is a duration, not the 3rd
    scan.run(_REL_DAY_RE, relative_day)
    scan.run(_REL_OFFSET_RE, relative_offset)
    scan.run(_WEEK_RE, week)
    scan.run(_MONTH_SCOPE_RE, month_scope)
    scan.run(_MONTH_RE, month)

    def day_only(m: re.Match[str]) -> _Hit | None:
        ctx_hits = [h for h in scan.hits if h.month_ctx and h.end <= m.start()]
        ctx_hit = max(ctx_hits, key=lambda h: h.end) if ctx_hits else None
        d = _day_of_month(int(m.group(1)), today, ctx_hit.month_ctx if ctx_hit else None)
        if d is None:
            return None
        hit = _Hit(m.start(), m.end(), dates=(d,))
        if ctx_hit is not None:
            ctx_hit.context_users.append(hit)
        return hit

    scan.run(_DAY_ONLY_RE, day_only)
    scan.run(_DAY_LIST_RE, lambda m: _Hit(m.start(), m.end(), weekdays=_weekdays_in(m.group(0))))


def _restates_a_date(hit: _Hit, scan: _Scan) -> bool:
    """A weekday right next to a date restates it: "11월 5일 수요일", "10/2 (목)", "목요일 10월 2일"."""
    for other in scan.hits:
        if not other.dates:
            continue
        if other.end <= hit.start and re.fullmatch(r"[\s(,]*", scan.text[other.end : hit.start]):
            return True
        if hit.end <= other.start and re.fullmatch(r"[\s,]*", scan.text[hit.end : other.start]):
            return True
    return False


# A refused bound is the opposite bound: "15일 전에는 안 돼요" = from the 15th on (after 15),
# "15일 이후는 어려워요" = before the 15th, "15일까지는 안 돼요" = after the 15th.
_NEGATED_KIND = {
    "after": "before",
    "after_excl": "before_incl",
    "before": "after",
    "before_incl": "after_excl",
}


def _relation_kind(hit: _Hit, scan: _Scan) -> str | None:
    """How a date hit is used: a bound (after / after_excl / before / before_incl) or ``None``."""
    rel = _RELATION_RE.match(scan.text[hit.end :])
    if rel is not None:
        word = re.sub(r"\s+", "", rel["rel"])
        kind = "before" if word.endswith("기전") else _REL_KIND.get(word)
        if kind is not None and _EXCLUDED_RE.match(scan.text[hit.end + rel.end() :]):
            return _NEGATED_KIND[kind]
        return kind
    if _TILDE_BEFORE_RE.search(scan.text[: hit.start]):
        return "before_incl"  # the second half of "10/5~10/10"
    return None


def _combine(scan: _Scan, today: date) -> tuple[list[date], date | None, date | None, list[int]]:
    dates: set[date] = set()
    weekdays: set[int] = set()
    span_lo: date | None = None
    span_hi: date | None = None
    bound_lo: list[date] = []
    bound_hi: list[date] = []
    kinds = {id(hit): _relation_kind(hit, scan) for hit in scan.hits}
    for hit in sorted(scan.hits, key=lambda h: h.start):
        if _EXCLUDED_RE.match(scan.text[hit.end :]):  # "이번 주 말고", "월요일은 안 돼요"
            continue
        if hit.weekdays and _restates_a_date(hit, scan):
            continue
        if hit.weekdays:
            weekdays.update(hit.weekdays)
            continue
        lower, upper = hit.lower, hit.upper
        if lower is None or upper is None:
            continue
        kind = kinds[id(hit)]
        if hit.span and any(kinds[id(u)] is None for u in hit.context_users):
            continue  # "다음 달은 5일": the month only located the day, it is not a second range
        if kind == "after":
            bound_lo.append(lower)
        elif kind == "after_excl":
            bound_lo.append(upper)
        elif kind == "before":
            bound_hi.append(lower)
        elif kind == "before_incl":
            bound_hi.append(upper)
        elif hit.dates:
            dates.update(hit.dates)
        else:
            span_lo = lower if span_lo is None else min(span_lo, lower)
            span_hi = upper if span_hi is None else max(span_hi, upper)
    if dates and weekdays:
        # "내일이나 목요일": the weekday is an alternative day, not a filter on the dates (the
        # intersection would be empty); it becomes its next occurrence.
        dates.update(_next_weekday(today, wd) for wd in weekdays)
        weekdays.clear()
    # Explicit bounds narrow plain ranges ("다음 주" + "10월 8일 이후" → the overlap).
    after = max([*bound_lo, *([span_lo] if span_lo else [])], default=None)
    before = min([*bound_hi, *([span_hi] if span_hi else [])], default=None)
    return sorted(dates), after, before, sorted(weekdays)


def _resolve_hour(hour: int, band: str | None) -> int:
    if band in ("오전", "아침", "새벽"):
        return 0 if hour == 12 else hour
    if band in ("오후", "낮", "저녁", "밤"):
        return hour + 12 if hour < 12 else hour
    # No band: clinic hours make "3시" mean 15:00; 7–12 stay as said.
    return hour + 12 if 1 <= hour <= 6 else hour


def _extract_times(scan: _Scan) -> tuple[time | None, TimeWindow]:
    exact: time | None = None
    start = end = None
    start_incl, end_incl = True, False
    found: list[tuple[int, int, time]] = []
    for regex in (_TIME_RE, _CLOCK_RE):
        for m in regex.finditer(scan.masked):
            token = m["h"]
            hour = int(token) if token.isdigit() else _HOUR_WORDS[token]
            minute = 30 if m.groupdict().get("half") else int(m["min"] or 0)
            hour = _resolve_hour(hour, m["band"])
            if 0 <= hour <= 23 and 0 <= minute <= 59:
                found.append((m.start(), m.end(), time(hour, minute)))
    found += [(m.start(), m.end(), time(12, 0)) for m in _NOON_RE.finditer(scan.masked)]
    open_start = -1  # end of a "3시부터" that a directly following time closes ("3시부터 5시")
    for begin, stop, t in sorted(found):
        rel = _TIME_RELATION_RE.match(scan.masked[stop:])
        word = rel["rel"] if rel else None
        closes = open_start >= 0 and not scan.masked[open_start:begin].strip()
        if word is None and (closes or _TILDE_BEFORE_RE.search(scan.masked[:begin])):
            word = "까지"  # the second half of "1시~3시", "3시부터 5시"
        opens = word in ("이후", "부터", "에서", "~", "∼", "〜")
        open_start = stop + rel.end() if opens and rel else -1
        if opens:  # "3시에서 5시 사이", "1시~3시"
            start, start_incl = t, True
        elif word in ("넘어서", "넘어", "지나서"):
            start, start_incl = t, False
        elif word in ("전", "이전"):
            end, end_incl = t, False
        elif word in ("까지", "사이"):
            end, end_incl = t, True
        elif exact is None:  # also "3시 전후" (= around 3)
            exact = t
    return exact, TimeWindow(start, end, start_incl, end_incl)


def _extract_band(scan: _Scan) -> TimeBand:
    bands: set[TimeBand] = set()
    for m in _BAND_RE.finditer(scan.text):
        word = m["w"] or m["s"]
        rest = scan.text[m.end() :]
        if _EXCLUDED_RE.match(re.sub(r"^\s*시간", "", rest)) or _HABITUAL_RE.match(rest):
            continue
        if word in _BAND_BEFORE and _BAND_BEFORE_RE.match(rest):
            bands.add(_BAND_BEFORE[word])
        else:
            bands.add(_BAND_WORDS[word])
    return bands.pop() if len(bands) == 1 else "any"


def _parse(text: str, today: date) -> tuple[DatePreference, TimeWindow]:
    scan = _Scan(_canonical_spelling(remove_phones(normalize_text(text))))
    _extract_dates(scan, today)
    dates, after, before, weekdays = _combine(scan, today)
    exact, window = _extract_times(scan)
    pref = DatePreference(
        dates=dates,
        after=after,
        before=before,
        weekdays=weekdays,
        time_band=_extract_band(scan),
        exact_time=exact,
    )
    return pref, window


# --- public API --------------------------------------------------------------------------------------
def parse_date_preference(text: str, today: date) -> DatePreference:
    """Parse a Korean date/time expression relative to ``today`` (Asia/Seoul calendar day).

    Supports 오늘/내일/모레/글피 (낼/낼모레), 이번 주·다음 주·다다음 주 (담주/다담주, + 요일/주말/평일),
    bare 요일 (→ weekdays; also 월욜..일욜), 주말/평일, ``M월 D일`` (next year when already past),
    ``D일`` (in the month just named — "다음 달은 5일" —, else this month, else next month),
    ``M/D``, ``YYYY-MM-DD``, 이번 달/다음 달/``M월`` (+초/중순/말, 말일 = the last day), "N일 후"
    (also 사흘/나흘/열흘/보름, 일주일, 2주), "N일 안에" (today .. today + N), 오전/점심/오후/저녁,
    ``N시``, ``N시 반``, ``오후 N시``, ``N시 N분``, ``HH:MM`` and 이후/부터 → ``after``,
    전/이전/전까지/되기 전 → ``before`` (exclusive), 까지 → ``before`` = that day + 1, "전후"/"쯤" →
    the day itself. A weekday next to explicit dates is an alternative day ("내일이나 목요일" → both
    dates), not a filter that would leave nothing. Holidays (추석, 설날, 크리스마스) are not resolved.
    """
    return _parse(text, today)[0]


def parse_time_window(text: str) -> TimeWindow:
    """Time-of-day bounds: "3시 이후" → start 15:00, "오전 11시 전" → end 11:00 (exclusive),
    "3시에서 5시 사이" / "1시~3시" / "3시부터 5시" → both bounds (end inclusive)."""
    return _parse(text, _REFERENCE_DAY)[1]


def has_date_preference(text: str) -> bool:
    """True when the text states any date/time condition (a phone number never does)."""
    pref, window = _parse(text, _REFERENCE_DAY)
    return not pref.is_empty or not window.is_empty


def slot_matches(start: datetime, pref: DatePreference, window: TimeWindow | None = None) -> bool:
    """Does a slot starting at ``start`` satisfy the preference (and optional time window)?"""
    local = start.astimezone(SEOUL) if start.tzinfo else start
    day, clock = local.date(), local.time().replace(second=0, microsecond=0)
    if pref.dates and day not in pref.dates:
        return False
    if pref.after and day < pref.after:
        return False
    if pref.before and day >= pref.before:
        return False
    if pref.weekdays and day.weekday() not in pref.weekdays:
        return False
    if pref.time_band != "any" and _band_of(clock) != pref.time_band:
        return False
    if pref.exact_time and (clock.hour, clock.minute) != (pref.exact_time.hour, pref.exact_time.minute):
        return False
    return window is None or window.contains(clock)


def _band_of(t: time) -> TimeBand:
    return "morning" if t < _NOON else ("afternoon" if t < _SIX_PM else "evening")


def _fmt_date(d: date) -> str:
    return f"{d.month}월 {d.day}일({_WEEKDAYS_KO[d.weekday()]})"


def _fmt_time(t: time) -> str:
    half = "오전" if t.hour < 12 else "오후"
    hour = t.hour % 12 or 12
    return f"{half} {hour}시" + (f" {t.minute}분" if t.minute else "")


def _fmt_weekdays(days: Iterable[int]) -> str:
    ordered = sorted(set(days))
    if ordered == [5, 6]:
        return "주말"
    if ordered == [0, 1, 2, 3, 4]:
        return "평일"
    return "·".join(_WEEKDAYS_KO[d] for d in ordered) + "요일"


def describe_preference(pref: DatePreference, window: TimeWindow | None = None) -> str:
    """Korean summary, e.g. ``"10월 7일(화), 오후 3시"`` or ``"10월 6일(월)~10월 12일(일)"``."""
    parts: list[str] = []
    if pref.dates:
        shown = [_fmt_date(d) for d in sorted(pref.dates)]
        parts.append(", ".join(shown) if len(shown) <= 3 else f"{shown[0]} 외 {len(shown) - 1}일")
    last = pref.before - timedelta(days=1) if pref.before else None
    if pref.after and last:
        parts.append(
            _fmt_date(pref.after) if last == pref.after else f"{_fmt_date(pref.after)}~{_fmt_date(last)}"
        )
    elif pref.after:
        parts.append(f"{_fmt_date(pref.after)}부터")
    elif last:
        parts.append(f"{_fmt_date(last)}까지")
    if pref.weekdays:
        parts.append(_fmt_weekdays(pref.weekdays))
    window = window or TimeWindow()
    stated = [t for t in (pref.exact_time, window.start) if t is not None]
    if pref.time_band != "any" and not any(_band_of(t) == pref.time_band for t in stated):
        parts.append(_BAND_LABEL[pref.time_band])  # "오후 3시" already says 오후
    if pref.exact_time:
        parts.append(_fmt_time(pref.exact_time))
    if window.start is not None:
        parts.append(_fmt_time(window.start) + ("부터" if window.start_inclusive else " 이후"))
    if window.end is not None:
        parts.append(_fmt_time(window.end) + ("까지" if window.end_inclusive else " 전"))
    return ", ".join(parts) if parts else "날짜·시간 상관없음"


__all__ = [
    "SEOUL",
    "TimeWindow",
    "describe_preference",
    "has_date_preference",
    "parse_date_preference",
    "parse_time_window",
    "slot_matches",
]

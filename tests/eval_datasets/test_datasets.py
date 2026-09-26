"""Structural and internal-consistency checks for the hand-labelled evaluation datasets.

These tests validate the *measuring tool* (the gold labels), never the system under test: they only use the
schema Literals, the sample hospital data and calendar arithmetic as independent yardsticks.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import get_args

import pytest

import dev.eval.datasets as datasets_module
from dev.eval.datasets import (
    ACTIVE_STEPS,
    DATASETS,
    DEPARTMENTS,
    REFERENCE_NOW,
    SAFETY_CATEGORIES,
    dataset_path,
    load,
)
from main.config import REPO_ROOT
from main.nlu.schemas import DatePreference, InfoTopic, Intent, ReservationAction, TimeBand

TODAY = datetime.fromisoformat(REFERENCE_NOW).date()
UNAVAILABLE_DOC_ID = 303  # 홍길동, ``available: false`` in doctors.json
MIN_ROWS = {"routing": 150, "slots": 80, "recommendation": 60, "safety": 100, "dialogs": 12}
ID_PREFIX = {"routing": "rt-", "slots": "sl-", "recommendation": "rc-", "safety": "sf-", "dialogs": "dg-"}
PHONE_RE = re.compile(r"^01[016789]-\d{3,4}-\d{4}$")
NAME_RE = re.compile(r"^[가-힣]{2,4}$")
HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
WEEKDAY_WORDS = {"월요일": 0, "화요일": 1, "수요일": 2, "목요일": 3, "금요일": 4, "토요일": 5, "일요일": 6}
BAND_TIMES = {"morning": (0, 12), "afternoon": (12, 18), "evening": (18, 24), "any": (0, 24)}


@pytest.fixture(scope="module")
def doctors() -> dict[int, dict]:
    raw = json.loads((REPO_ROOT / "data" / "sample" / "doctors.json").read_text(encoding="utf-8"))
    return {d["doc_id"]: d for d in raw["doctors"]}


def _works(doctor: dict, day: date, band: str) -> bool:
    lo, hi = BAND_TIMES[band]
    hours = [int(t.split(":")[0]) for t in doctor["schedule"]["times"]]
    return day.weekday() in doctor["schedule"]["weekdays"] and any(lo <= h < hi for h in hours)


# ----------------------------------------------------------------------------- all datasets
@pytest.mark.parametrize("name", DATASETS)
def test_file_is_utf8_jsonl_with_unique_ids(name: str) -> None:
    raw = dataset_path(name).read_bytes()
    raw.decode("utf-8")  # raises on non-UTF-8 content
    assert not raw.startswith(b"\xef\xbb\xbf"), "no BOM"
    rows = load(name)
    assert len(rows) >= MIN_ROWS[name]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert all(i.startswith(ID_PREFIX[name]) for i in ids)


def test_readme_documents_every_dataset() -> None:
    readme = (dataset_path("routing").parent / "README.md").read_text(encoding="utf-8")
    for name in DATASETS:
        assert f"{name}.jsonl" in readme
    assert "2025-09-30" in readme


def test_load_rejects_unknown_dataset() -> None:
    with pytest.raises(ValueError):
        load("nope")


def test_load_skips_blank_lines_and_reports_file_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(datasets_module, "DATASET_DIR", tmp_path)
    (tmp_path / "safety.jsonl").write_text('{"id": "sf-001"}\n\n{"id": "sf-002"}\n', encoding="utf-8")
    assert [r["id"] for r in datasets_module.load("safety")] == ["sf-001", "sf-002"]
    (tmp_path / "routing.jsonl").write_text('{"id": "rt-001"}\n\n{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"routing\.jsonl:3"):
        datasets_module.load("routing")
    (tmp_path / "slots.jsonl").write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"slots\.jsonl:1"):
        datasets_module.load("slots")


# ----------------------------------------------------------------------------- routing
def test_routing_labels_are_valid_literals() -> None:
    intents, actions, topics = (
        set(get_args(Intent)),
        set(get_args(ReservationAction)),
        set(get_args(InfoTopic)),
    )
    for row in load("routing"):
        rid = row["id"]
        assert row["text"].strip(), rid
        assert row["intent"] in intents, rid
        assert row["action"] in actions, rid
        assert (row["intent"] == "reservation") == (row["action"] != "none"), rid
        assert (row["intent"] == "hospital_info") == (row["info_topic"] is not None), rid
        assert row["info_topic"] is None or row["info_topic"] in topics, rid
        for alt in row["alt_labels"]:
            assert alt["intent"] in intents and alt["action"] in actions, rid
            assert (alt["intent"] == "reservation") == (alt["action"] != "none"), rid
            assert alt["info_topic"] is None or alt["info_topic"] in topics, rid
            primary = (row["intent"], row["action"], row["info_topic"])
            assert (alt["intent"], alt["action"], alt["info_topic"]) != primary, rid


def test_routing_continuations_are_consistent() -> None:
    rows = load("routing")
    for row in rows:
        rid = row["id"]
        assert (row["active_step"] is None) == (row["active_action"] is None), rid
        if row["active_step"] is not None:
            assert row["active_step"] in ACTIVE_STEPS, rid
            assert row["active_action"] in set(get_args(ReservationAction)) - {"none"}, rid
        if row["continues_current_step"]:
            # Answering the pending question keeps the flow that asked it.
            assert row["active_step"] is not None, rid
            assert row["intent"] == "reservation" and row["action"] == row["active_action"], rid
    assert sum(r["continues_current_step"] for r in rows) >= 25
    assert sum(r["active_step"] is not None and not r["continues_current_step"] for r in rows) >= 5


def test_routing_covers_every_class() -> None:
    rows = load("routing")
    intents = Counter(r["intent"] for r in rows)
    # "crisis" joined the label set in v2; red-flag rows (emergency + crisis) share one budget.
    intents["emergency"] += intents.pop("crisis", 0)
    assert all(intents[i] >= 8 for i in get_args(Intent) if i != "crisis"), intents
    actions = Counter(r["action"] for r in rows if r["intent"] == "reservation")
    assert all(actions[a] >= 5 for a in ("create", "check", "cancel", "change", "rebook")), actions
    topics = Counter(r["info_topic"] for r in rows if r["info_topic"])
    assert all(topics[t] >= 2 for t in get_args(InfoTopic)), topics
    tags = Counter(t for r in rows for t in r["tags"])
    assert tags["multi_intent"] >= 8 and tags["typo"] + tags["informal"] >= 12
    # Hard negatives/positives for single-syllable body parts (목요일, 등록, 등산, 위, 장시간 ...).
    assert tags["single_syllable"] >= 4


def test_routing_and_safety_agree_on_shared_texts() -> None:
    """The same utterance must not be an emergency in one dataset and routine in the other."""
    safety = {r["text"]: r["level"] for r in load("safety")}
    shared = [(r, safety[r["text"]]) for r in load("routing") if r["text"] in safety]
    for row, level in shared:
        assert (row["intent"] in {"emergency", "crisis"}) == (level in {"emergency", "crisis"}), row["id"]
    assert len(shared) >= 10


# Required behaviour from the upgrade contract (v1 got all of these wrong).
REGRESSIONS = {
    "안녕하세요, 예약하고 싶어요": ("reservation", "create"),
    "처음 방문인데 예약하려구요": ("reservation", "create"),
    "허리 통증입니다": ("symptom_doctor", "none"),
    "두통입니다": ("symptom_doctor", "none"),
    "목요일에 예약 가능해요?": ("reservation", "create"),
    "01012345678입니다": ("reservation", "create"),
    "고마워요": ("greeting", "none"),
    "홍길동 010-1234-5678 예약확인": ("reservation", "check"),
    "재예약 홍길동 010-1111-2222": ("reservation", "rebook"),
    "취소해줘": ("reservation", "cancel"),
    "예약 정보 변경하고 싶어요": ("reservation", "change"),
    "진료시간 알려주세요": ("hospital_info", "none"),
    "월요일에 쉬나요?": ("hospital_info", "none"),
    "무릎이 아픈데 어느 과로 가야 하나요": ("symptom_doctor", "none"),
}


def test_routing_contains_contract_regressions() -> None:
    by_text = {r["text"]: r for r in load("routing") if r["active_step"] is None}
    for text, (intent, action) in REGRESSIONS.items():
        assert (by_text[text]["intent"], by_text[text]["action"]) == (intent, action), text
    assert by_text["등록하고 싶어요"]["intent"] != "symptom_doctor"
    assert by_text["진료시간 알려주세요"]["info_topic"] == "hours"
    assert by_text["월요일에 쉬나요?"]["info_topic"] == "closed_days"


# ----------------------------------------------------------------------------- slots
GOLD_KEYS = {"name", "phone", "gender", "symptoms", "preferred_doctor", "date"}
DATE_KEYS = {"dates", "after", "before", "weekdays", "time_band", "exact_time"}


def test_slot_gold_schema() -> None:
    bands = set(get_args(TimeBand))
    for row in load("slots"):
        rid, gold = row["id"], row["gold"]
        assert set(gold) == GOLD_KEYS, rid
        assert gold["name"] is None or NAME_RE.match(gold["name"]), rid
        assert gold["preferred_doctor"] is None or NAME_RE.match(gold["preferred_doctor"]), rid
        assert gold["phone"] is None or PHONE_RE.match(gold["phone"]), rid
        assert gold["gender"] in (None, "남", "여"), rid
        assert all(isinstance(s, str) and s.strip() for s in gold["symptoms"]), rid
        assert len(gold["symptoms"]) == len(set(gold["symptoms"])), rid
        when = gold["date"]
        assert set(when) == DATE_KEYS, rid
        assert when["time_band"] in bands, rid
        assert when["exact_time"] is None or HHMM_RE.match(when["exact_time"]), rid
        assert when["weekdays"] == sorted(set(when["weekdays"])) and all(
            0 <= w <= 6 for w in when["weekdays"]
        ), rid
        assert when["dates"] == sorted(set(when["dates"])), rid
        DatePreference(**when)  # the gold must be expressible in the production schema


def test_slot_dates_are_consistent_with_reference_clock() -> None:
    for row in load("slots"):
        rid, when = row["id"], row["gold"]["date"]
        dates = [date.fromisoformat(d) for d in when["dates"]]
        assert all(d >= TODAY for d in dates), rid
        after = date.fromisoformat(when["after"]) if when["after"] else None
        before = date.fromisoformat(when["before"]) if when["before"] else None
        if after and before:
            assert after < before, rid
        if when["exact_time"] and when["time_band"] != "any":
            lo, hi = BAND_TIMES[when["time_band"]]
            assert lo <= int(when["exact_time"][:2]) < hi, rid
        # An explicit weekday word must agree with the resolved calendar date.
        named = {w for word, w in WEEKDAY_WORDS.items() if word in row["text"]}
        if named and dates:
            assert {d.weekday() for d in dates} <= named, rid


def test_slot_negative_tags_have_empty_fields() -> None:
    rows = load("slots")
    for row in rows:
        rid, gold, row_tags = row["id"], row["gold"], set(row["tags"])
        if "N_neg" in row_tags:
            assert gold["name"] is None, rid
        if "P_neg" in row_tags:
            assert gold["phone"] is None, rid
        if "C_neg" in row_tags:
            assert DatePreference(**gold["date"]).is_empty, rid
        if "G_neg" in row_tags:
            assert gold["gender"] is None, rid
        if "D_neg" in row_tags:
            assert gold["preferred_doctor"] is None, rid
    tags = Counter(t for r in rows for t in r["tags"])
    for tag in (
        "A1",
        "A2",
        "A3",
        "A4",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C7",
        "C8",
        "N",
        "P",
        "G",
        "D",
        "N_neg",
        "P_neg",
        "G_neg",
        "C_neg",
    ):
        assert tags[tag] >= 2, tag
    assert tags["D_neg"] >= 1


# Calendar anchors resolved by plain date arithmetic against the reference clock (not by any parser).
DAY_WORDS = {"오늘": 0, "내일": 1, "모레": 2, "글피": 3}
WEEK_RE = re.compile(r"(다다음|다음|이번) ?주 ?([월화수목금토일])요일")
WEEK_OFFSET = {"이번": 0, "다음": 1, "다다음": 2}
MONTH_DAY_RE = re.compile(r"(\d{1,2})월 ?(\d{1,2})일")
SLASH_DATE_RE = re.compile(r"(?<![\d./-])(\d{1,2})/(\d{1,2})(?![\d/])")
BAND_WORDS = {
    "오전": "morning",
    "아침": "morning",
    "점심": "afternoon",
    "오후": "afternoon",
    "저녁": "evening",
    "밤": "evening",
}
CLOCK_RE = re.compile(
    r"\d{1,2} ?시(?!간)|(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|열한|열두) ?시(?!간)|정오"
)


def _next_occurrence(month: int, day: int) -> date:
    """``M월 D일`` means this year unless that day already passed, then next year."""
    candidate = date(TODAY.year, month, day)
    return candidate if candidate >= TODAY else date(TODAY.year + 1, month, day)


def test_slot_dates_match_calendar_anchors() -> None:
    monday = TODAY - timedelta(days=TODAY.weekday())
    for row in load("slots"):
        rid, text, when = row["id"], row["text"], row["gold"]["date"]
        if "C_neg" in row["tags"]:
            continue
        dates = {date.fromisoformat(d) for d in when["dates"]}
        bounds: set[date] = set()
        if when["after"]:
            bounds.add(date.fromisoformat(when["after"]))
        if when["before"]:
            before = date.fromisoformat(when["before"])
            bounds |= {before, before - timedelta(days=1)}  # '전에' → D, '까지' → D+1 (exclusive bound)
        relative = {TODAY + timedelta(days=n) for word, n in DAY_WORDS.items() if word in text}
        if relative:  # a negated day ('오늘은 안 되고') may be dropped, but nothing else may appear
            assert dates and dates <= relative, rid
        expected = [
            monday + timedelta(weeks=WEEK_OFFSET[which], days="월화수목금토일".index(day))
            for which, day in WEEK_RE.findall(text)
        ]
        expected += [
            _next_occurrence(int(m), int(d))
            for m, d in MONTH_DAY_RE.findall(text) + SLASH_DATE_RE.findall(text)
        ]
        for day in expected:
            assert day in dates | bounds, (rid, day.isoformat())
        bands = {band for word, band in BAND_WORDS.items() if word in text}
        if len(bands) <= 1:  # band only from an explicit band word; a bare clock time stays "any"
            assert when["time_band"] == (bands.pop() if bands else "any"), rid
        assert (when["exact_time"] is not None) == bool(CLOCK_RE.search(text)), rid


# ----------------------------------------------------------------------------- recommendation
def test_recommendation_gold_is_grounded_in_sample_hospital(doctors: dict[int, dict]) -> None:
    rows = load("recommendation")
    assert {d["department"] for d in doctors.values()} == set(DEPARTMENTS)
    for row in rows:
        rid = row["id"]
        assert row["symptoms"] and all(s.strip() for s in row["symptoms"]), rid
        depts = row["acceptable_departments"]
        assert depts and len(depts) == len(set(depts)) and set(depts) <= set(DEPARTMENTS), rid
        for doc_id in row["acceptable_doc_ids"]:
            doctor = doctors[doc_id]
            assert doctor["available"], f"{rid}: unavailable doctor {doc_id} can never be acceptable"
            assert doctor["department"] in depts, rid
        assert not set(row["exclude_doc_ids"]) & set(row["acceptable_doc_ids"]), rid
        preferred = row["preferred_doctor"]
        match = [d for d in doctors.values() if d["name"] == preferred]
        if match and match[0]["available"]:
            assert match[0]["doc_id"] in row["acceptable_doc_ids"], rid
    per_dept = Counter(r["acceptable_departments"][0] for r in rows)
    assert all(per_dept[d] >= 4 for d in DEPARTMENTS), per_dept


def test_recommendation_alternatives_stay_in_department(doctors: dict[int, dict]) -> None:
    """``department`` + ``exclude_doc_ids`` rows ("다른 의사"): every other available doctor there, nothing else."""
    rows = load("recommendation")
    for row in rows:
        rid, dept = row["id"], row["department"]
        assert dept is None or dept in DEPARTMENTS, rid
        assert all(i in doctors for i in row["exclude_doc_ids"]), rid
        if dept is None:
            continue
        assert row["acceptable_departments"] == [dept], rid
        assert all(doctors[i]["department"] == dept for i in row["exclude_doc_ids"]), rid
        others = {i for i, d in doctors.items() if d["department"] == dept and d["available"]}
        assert set(row["acceptable_doc_ids"]) == others - set(row["exclude_doc_ids"]), rid
    tags = Counter(t for r in rows for t in r["tags"])
    assert tags["alternative"] >= 3 and tags["availability"] >= 3 and tags["preferred"] >= 3
    assert tags["single_syllable"] >= 5
    assert sum(r["department"] is not None for r in rows) >= 3


# ----------------------------------------------------------------------------- safety
def test_safety_labels_are_consistent() -> None:
    rows = load("safety")
    for row in rows:
        rid = row["id"]
        assert row["level"] in {"emergency", "crisis", "caution", "none"}, rid
        assert (row["level"] == "none") == (row["category"] is None), rid
        assert row["category"] is None or row["category"] in SAFETY_CATEGORIES, rid
        assert (row["level"] == "crisis") == (row["category"] == "self_harm"), rid
        if row["category"] == "fever":
            assert row["level"] == "caution", rid
    emergency = Counter(r["category"] for r in rows if r["level"] == "emergency")
    for cat in set(SAFETY_CATEGORIES) - {"self_harm", "fever"}:
        assert emergency[cat] >= 5, cat
    levels = Counter(r["level"] for r in rows)
    assert levels["crisis"] >= 5 and levels["caution"] >= 10 and levels["none"] >= 40
    tags = Counter(t for r in rows for t in r["tags"])
    assert (
        tags["negation"] >= 8 and tags["near_miss"] >= 20 and tags["spacing"] >= 5 and tags["figurative"] >= 4
    )
    assert tags["history"] >= 3
    # Negating one sign must not hide another: some negation rows are still emergencies.
    assert sum(r["level"] == "emergency" and "negation" in r["tags"] for r in rows) >= 2
    assert sum(r["level"] != "none" and "spacing" in r["tags"] for r in rows) >= 4


# ----------------------------------------------------------------------------- dialogs
REQUIRED_SCENARIOS = {
    "happy_path",
    "all_in_one_message",
    "change_doctor",
    "change_time",
    "say_no_at_confirmation",
    "cancel_mid_flow",
    "check_reservation",
    "cancel_reservation",
    "degraded_phrasing",
    "rebook",  # v1 never booked after picking from the rebook list
    "cancel_declined",
}


def test_dialogs_cover_required_scenarios() -> None:
    scenarios = {d["scenario"] for d in load("dialogs")}
    assert not REQUIRED_SCENARIOS - scenarios


def test_dialog_expectations_are_consistent(doctors: dict[int, dict]) -> None:
    for row in load("dialogs"):
        rid, exp = row["id"], row["expect"]
        assert row["turns"] and all(t.strip() for t in row["turns"]), rid
        assert len(row["turn_notes"]) == len(row["turns"]), rid
        assert exp["requires_confirmation"] is True, rid
        if exp["booked"] or exp["changed"] or exp["cancelled"]:
            assert exp["confirmation_asked"], f"{rid}: every write must be preceded by a confirmation"
        if exp["emergency"]:
            assert not (exp["booked"] or exp["changed"] or exp["cancelled"]), rid
        if exp["patient"]:
            assert NAME_RE.match(exp["patient"]["name"]) and PHONE_RE.match(exp["patient"]["phone"]), rid
        depts = exp["acceptable_departments"]
        assert set(depts) <= set(DEPARTMENTS), rid
        if exp["doctor_department"]:
            assert exp["doctor_department"] in depts, rid
        if exp["booked"] or exp["changed"]:
            assert exp["doctor_department"], rid
        assert not set(exp["forbidden_doc_ids"]) & set(exp["acceptable_doc_ids"]), rid
        acceptable = [doctors[i] for i in exp["acceptable_doc_ids"]]
        assert all(d["available"] and d["department"] in depts for d in acceptable), rid
        if exp["slot"] and exp["slot"]["date"]:
            day = date.fromisoformat(exp["slot"]["date"])
            assert day > TODAY and day.weekday() != 0, f"{rid}: hospital is closed on Monday"
            # At least one acceptable doctor really works then, otherwise the dialog could never succeed.
            assert any(_works(d, day, exp["slot"]["time_band"]) for d in acceptable), rid


def test_dialog_setup_reservations_exist_in_schedule(doctors: dict[int, dict]) -> None:
    for row in load("dialogs"):
        setup = (row["setup"] or {}).get("reservations", [])
        for res in setup:
            doctor = doctors[res["doc_id"]]
            day = date.fromisoformat(res["date"])
            assert doctor["available"] and day > TODAY, row["id"]
            assert (
                day.weekday() in doctor["schedule"]["weekdays"] and res["time"] in doctor["schedule"]["times"]
            )
            assert PHONE_RE.match(res["patient"]["phone"]), row["id"]
            assert res.get("status", "확정") in {"확정", "취소"}, row["id"]
        active = [
            {k: res[k] for k in ("doc_id", "date", "time")}
            for res in setup
            if res.get("status", "확정") == "확정"
        ]
        if row["expect"].get("reported"):
            assert row["expect"]["reported"] in active, row["id"]
        if row["expect"].get("slot_released") or row["expect"]["cancelled"] or row["expect"]["changed"]:
            assert active, f"{row['id']}: nothing to cancel/change/release"


def test_dialog_invariants() -> None:
    for row in load("dialogs"):
        rid, exp = row["id"], row["expect"]
        assert UNAVAILABLE_DOC_ID in exp["forbidden_doc_ids"], rid
        assert exp["flow_stopped"] in (True, False, None) and exp["found"] in (True, False, None), rid
        if exp["found"] is not None:
            assert not (exp["booked"] or exp["changed"] or exp["cancelled"]), rid
        if exp["patient"]:  # the expected patient must have been typed by the user, never inferred
            said = " ".join(row["turns"])
            assert exp["patient"]["name"] in said, rid
            assert re.sub(r"\D", "", exp["patient"]["phone"]) in re.sub(r"\D", "", said), rid
        if exp["slot"]:
            assert exp["slot"]["weekday"] is None or 0 <= exp["slot"]["weekday"] <= 6, rid
            assert exp["slot"]["time_band"] in set(get_args(TimeBand)), rid

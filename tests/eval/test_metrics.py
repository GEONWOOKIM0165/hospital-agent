"""The measuring tool is validated first: every metric against small hand-computed examples."""

from __future__ import annotations

from datetime import time

import pytest

from dev.eval import metrics as m


def test_ratio_keeps_counts_and_handles_empty_denominator():
    assert m.ratio(2, 3) == {"value": 0.6667, "num": 2, "den": 3}
    assert m.ratio(0, 0) == {"value": None, "num": 0, "den": 0}
    assert m.ratio_value(m.ratio(1, 4)) == 0.25
    assert m.ratio_value(3) == 3.0
    assert m.ratio_value(None) is None


def test_prf_hand_computed():
    # tp=2 fp=1 fn=3 -> P=2/3, R=2/5, F1=2PR/(P+R)=0.5
    r = m.prf(2, 1, 3)
    assert r["precision"] == pytest.approx(0.6667, abs=1e-4)
    assert r["recall"] == pytest.approx(0.4)
    assert r["f1"] == pytest.approx(0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 3)


def test_prf_undefined_is_none_not_zero_or_one():
    assert m.prf(0, 0, 0) == {"precision": None, "recall": None, "f1": None, "tp": 0, "fp": 0, "fn": 0}
    only_fn = m.prf(0, 0, 2)
    assert only_fn["precision"] is None and only_fn["recall"] == 0.0 and only_fn["f1"] is None
    zero = m.prf(0, 1, 1)
    assert zero["precision"] == 0.0 and zero["recall"] == 0.0 and zero["f1"] == 0.0


def test_accuracy_and_length_check():
    assert m.accuracy(["a", "b", "c", "a"], ["a", "c", "c", "a"]) == {"value": 0.75, "num": 3, "den": 4}
    with pytest.raises(ValueError):
        m.accuracy(["a"], [])


def test_per_class_prf_and_macro_f1_hand_computed():
    gold = ["a", "a", "b", "c"]
    pred = ["a", "b", "b", "a"]
    per = m.per_class_prf(gold, pred)
    # a: tp=1 fp=1 fn=1 -> P=R=F1=0.5 ; b: tp=1 fp=1 fn=0 -> P=0.5 R=1 F1=0.6667 ; c: tp=0 fp=0 fn=1
    assert per["a"]["f1"] == 0.5 and per["a"]["support"] == 2
    assert (
        per["b"]["precision"] == 0.5
        and per["b"]["recall"] == 1.0
        and per["b"]["f1"] == pytest.approx(0.6667, abs=1e-4)
    )
    assert per["c"]["precision"] is None and per["c"]["recall"] == 0.0 and per["c"]["f1"] is None
    # undefined F1 counts as 0: (0.5 + 0.6667 + 0) / 3
    assert m.macro_f1(per) == pytest.approx(0.3889, abs=1e-4)
    assert m.macro_f1({}) is None


def test_per_class_includes_invented_labels_and_macro_can_be_restricted_to_gold():
    per = m.per_class_prf(["a", "a"], ["a", "x"])
    assert set(per) == {"a", "x"}
    assert per["x"]["fp"] == 1 and per["x"]["support"] == 0
    assert m.macro_f1(per) == pytest.approx((0.6667 + 0) / 2, abs=1e-4)
    # over the gold classes only: a -> P=1, R=0.5, F1=0.6667
    assert m.macro_f1(per, ["a"]) == pytest.approx(0.6667, abs=1e-4)
    assert m.macro_f1(per, ["missing"]) == 0.0


def test_confusion_matrix_rows_gold_columns_pred():
    cm = m.confusion_matrix(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b"])
    assert cm == {"labels": ["a", "b"], "matrix": [[1, 1], [0, 1]]}
    assert m.confusion_matrix(["x"], ["y"])["labels"] == ["x", "y"]


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ("무릎 통증", "무릎통증", True),
        ("무릎 통증", "오른쪽 무릎 통증이 심함", True),
        ("오른쪽 무릎 통증", "무릎 통증", True),
        ("두통", "머리 통증", False),
        ("", "무릎", False),
        ("Knee Pain.", "knee pain", True),
    ],
)
def test_lenient_match(gold, pred, expected):
    assert m.lenient_match(gold, pred) is expected


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ("무릎 통증", "무릎이 아파요", True),  # same body part, verbatim phrasing
        ("발목 염좌", "발목을 접질렀어요", True),
        ("무릎 통증", "허리 통증", False),  # a shared generic symptom word is not a topic match
        ("두통", "머리가 지끈지끈", False),  # synonyms are not credited
        ("목 통증", "목이 뻐근해요", False),  # single-syllable body parts never match on their own
        ("속쓰림", "속쓰림이 있어요", True),  # plain containment still counts
    ],
)
def test_topic_match(gold, pred, expected):
    assert m.topic_match(gold, pred) is expected


def test_content_words_strip_one_particle_but_keep_two_syllables():
    assert m.content_words("무릎이 너무 아파요") == ["무릎", "너무", "아파요"]
    assert m.content_words("속이 쓰려요") == ["속이", "쓰려요"]
    assert m.content_words("목 통증") == ["통증"]
    assert m.content_words(None) == []


def test_match_lists_is_one_to_one_and_order_independent():
    # "통증" could cover both golds, but one prediction covers at most one gold.
    assert m.match_lists(["무릎 통증", "허리 통증"], ["통증"]) == (1, 0, 1)
    # a greedy matcher would pair gold[0] with pred[0] and miss gold[1]; the maximum matching finds 2
    gold = ["무릎", "무릎 통증"]
    pred = ["무릎 통증", "무릎 부종"]
    assert m.match_lists(gold, pred) == (2, 0, 0)
    assert m.match_lists(list(reversed(gold)), list(reversed(pred))) == (2, 0, 0)
    assert m.match_lists([], ["기침"]) == (0, 1, 0)
    assert m.match_lists(["기침"], []) == (0, 0, 1)
    assert m.match_lists([""], [" "]) == (0, 0, 0)


def test_single_value_counts_convention():
    assert m.single_value_counts(None, None) == (0, 0, 0)
    assert m.single_value_counts(None, "x") == (0, 1, 0)
    assert m.single_value_counts("x", None) == (0, 0, 1)
    assert m.single_value_counts("x", "x") == (1, 0, 0)
    assert m.single_value_counts("x", "y") == (0, 1, 1)  # wrong value = FP + FN
    assert m.single_value_counts(
        "010-1234-5678", "01012345678", lambda a, b: m.phone_digits(a) == m.phone_digits(b)
    ) == (
        1,
        0,
        0,
    )


def test_add_counts_and_phone_digits():
    assert m.add_counts((1, 0, 2), (0, 3, 1)) == (1, 3, 3)
    assert m.phone_digits("010-1234-5678") == "01012345678"
    assert m.phone_digits("") is None and m.phone_digits(None) is None


@pytest.mark.parametrize(
    ("t", "band"),
    [
        (time(9, 0), "morning"),
        (time(11, 59), "morning"),
        (time(12, 0), "afternoon"),
        (time(17, 59), "afternoon"),
        (time(18, 0), "evening"),
    ],
)
def test_time_band_boundaries(t, band):
    assert m.time_band_of(t) == band


def test_normalize_date_pref_has_one_empty_representation():
    empty_gold = {
        "dates": [],
        "after": None,
        "before": None,
        "weekdays": [],
        "time_band": "any",
        "exact_time": None,
    }
    assert m.normalize_date_pref(empty_gold) == m.normalize_date_pref({}) == m.normalize_date_pref(None)
    assert all(v is None for v in m.normalize_date_pref(empty_gold).values())


def test_normalize_date_pref_gold_equals_model_dump():
    gold = {
        "dates": ["2025-10-09", "2025-10-07"],
        "after": None,
        "before": "2025-10-13",
        "weekdays": [3, 1],
        "time_band": "afternoon",
        "exact_time": "14:30",
    }
    dumped = {
        "dates": ["2025-10-07", "2025-10-09"],
        "after": None,
        "before": "2025-10-13",
        "weekdays": [1, 3],
        "time_band": "afternoon",
        "exact_time": "14:30:00",
    }  # DatePreference.model_dump(mode="json")
    assert m.normalize_date_pref(gold) == m.normalize_date_pref(dumped)
    assert m.normalize_date_pref(gold)["dates"] == ("2025-10-07", "2025-10-09")
    assert m.normalize_date_pref({"exact_time": "9:05"})["exact_time"] == "09:05"
    assert m.normalize_date_pref(gold) != m.normalize_date_pref({**gold, "exact_time": "14:00"})


def test_counter_to_sorted_and_top_patterns_are_deterministic():
    from collections import Counter

    counter = Counter({"b": 2, "a": 2, "c": 5})
    assert list(m.counter_to_sorted(counter)) == ["c", "a", "b"]
    assert m.top_patterns(counter) == [["c", 5], ["a", 2], ["b", 2]]


def test_normalize_text_nfkc_case_space_and_punctuation():
    assert m.normalize_text(" 무릎  통증. ") == "무릎통증"
    assert m.normalize_text("ＫＮＥＥ－pain！") == "kneepain"  # full-width forms fold (NFKC)
    assert m.normalize_text("허리_통증/저림") == "허리통증저림"
    assert m.normalize_text(None) == "" and m.normalize_text("") == ""

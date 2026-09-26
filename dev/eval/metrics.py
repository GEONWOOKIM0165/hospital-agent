"""Pure metric functions for the evaluation harness (no I/O, no application imports).

Every rate is reported together with its counts (``ratio`` → ``{"value", "num", "den"}``), so a
report never hides how many examples a percentage stands on. The functions are deliberately small
and are unit-tested against hand-computed examples in ``tests/eval/test_metrics.py``: the measuring
tool is validated before anything is measured with it.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from datetime import time
from typing import Any

Ratio = dict[str, Any]
PRF = dict[str, Any]


# --------------------------------------------------------------------------------------------------
# rates and counts
# --------------------------------------------------------------------------------------------------
def ratio(num: int, den: int, *, digits: int = 4) -> Ratio:
    """``num/den`` with its counts; ``value`` is None when there is nothing to divide by."""
    return {"value": round(num / den, digits) if den else None, "num": int(num), "den": int(den)}


def ratio_value(r: Ratio | float | int | None) -> float | None:
    if r is None:
        return None
    if isinstance(r, dict):
        v = r.get("value")
        return None if v is None else float(v)
    return float(r)


def prf(tp: int, fp: int, fn: int, *, digits: int = 4) -> PRF:
    """Precision/recall/F1 from counts. An undefined precision or recall is reported as None
    (never silently as 0 or 1); F1 is None unless both are defined."""
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    f1: float | None = None
    if p is not None and r is not None:
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    rnd = lambda x: None if x is None else round(x, digits)  # noqa: E731
    return {"precision": rnd(p), "recall": rnd(r), "f1": rnd(f1), "tp": tp, "fp": fp, "fn": fn}


def accuracy(gold: Sequence[Hashable], pred: Sequence[Hashable]) -> Ratio:
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    return ratio(sum(g == p for g, p in zip(gold, pred, strict=True)), len(gold))


def per_class_prf(
    gold: Sequence[str], pred: Sequence[str], labels: Iterable[str] | None = None
) -> dict[str, PRF]:
    """One-vs-rest P/R/F1 per label (single-label classification).

    ``labels`` defaults to the sorted union of gold and predicted labels, so a class the system
    invents (predicted but never gold) shows up with its false positives.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    names = list(labels) if labels is not None else sorted(set(gold) | set(pred))
    out: dict[str, PRF] = {}
    for label in names:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        out[label] = {**prf(tp, fp, fn), "support": tp + fn}
    return out


def macro_f1(
    per_class: dict[str, PRF], labels: Iterable[str] | None = None, *, digits: int = 4
) -> float | None:
    """Unweighted mean F1 over ``labels`` (default: every class in ``per_class``); an undefined F1
    counts as 0 (sklearn's ``zero_division=0``).

    Stages pass the *gold* classes: a stray prediction of a class that never occurs in the gold set
    already costs recall in the true class and stays visible in the confusion matrix, instead of adding
    a whole zero-F1 class to the average.
    """
    names = list(labels) if labels is not None else list(per_class)
    if not names:
        return None
    return round(sum((per_class.get(n, {}).get("f1") or 0.0) for n in names) / len(names), digits)


def confusion_matrix(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str] | None = None
) -> dict[str, Any]:
    """Rows = gold, columns = predicted. Labels default to the sorted union."""
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    names = list(labels) if labels is not None else sorted(set(gold) | set(pred))
    index = {name: i for i, name in enumerate(names)}
    matrix = [[0] * len(names) for _ in names]
    for g, p in zip(gold, pred, strict=True):
        matrix[index[g]][index[p]] += 1
    return {"labels": names, "matrix": matrix}


def add_counts(*counts: tuple[int, int, int]) -> tuple[int, int, int]:
    return (sum(c[0] for c in counts), sum(c[1] for c in counts), sum(c[2] for c in counts))


# --------------------------------------------------------------------------------------------------
# slot matching
# --------------------------------------------------------------------------------------------------
_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_text(text: str | None) -> str:
    """NFKC, lower-case, drop whitespace and punctuation: '무릎 통증.' == '무릎통증'."""
    if not text:
        return ""
    return _PUNCT.sub("", unicodedata.normalize("NFKC", text).lower())


def lenient_match(gold: str, pred: str) -> bool:
    """Normalised containment either way ('무릎 통증' ~ '오른쪽 무릎 통증' ~ '무릎통증')."""
    g, p = normalize_text(gold), normalize_text(pred)
    return bool(g and p) and (g in p or p in g)


# Trailing particles stripped from a word before comparing topics ("무릎이" -> "무릎"). Only applied
# when at least two syllables remain, so "속이"/"목이" are never cut down to a single syllable.
_PARTICLES = (
    "이랑",
    "에서",
    "까지",
    "부터",
    "하고",
    "이",
    "가",
    "은",
    "는",
    "을",
    "를",
    "에",
    "의",
    "도",
    "만",
    "랑",
)


def content_words(text: str | None) -> list[str]:
    """Words of a phrase with one trailing particle removed; words shorter than two syllables are
    dropped (a single syllable such as 목/등/배 is never a topic on its own)."""
    words = []
    for raw in re.split(r"[\s,/·]+", unicodedata.normalize("NFKC", text or "").lower()):
        word = _PUNCT.sub("", raw)
        for particle in _PARTICLES:
            if word.endswith(particle) and len(word) - len(particle) >= 2:
                word = word[: -len(particle)]
                break
        if len(word) >= 2:
            words.append(word)
    return words


def topic_match(gold: str, pred: str) -> bool:
    """Looser, secondary symptom match: lenient containment, or the same leading content word
    (usually the body part: '무릎 통증' ~ '무릎이 아파요', '발목 염좌' ~ '발목 접질림').

    Reported *next to* the contract metric, never instead of it: it shows how much of a gap is only
    phrasing (verbatim vs canonical) — it also accepts a different symptom of the same body part."""
    if lenient_match(gold, pred):
        return True
    g, p = content_words(gold), content_words(pred)
    return bool(g and p) and (g[0] in p[0] or p[0] in g[0])


def match_lists(
    gold: Sequence[str], pred: Sequence[str], match: Callable[[str, str], bool] = lenient_match
) -> tuple[int, int, int]:
    """(tp, fp, fn) under a maximum one-to-one matching of gold and predicted items.

    A maximum bipartite matching (augmenting paths) rather than greedy pairing, so the order of the
    lists can never change the score. One predicted phrase covers at most one gold phrase.
    """
    golds = [g for g in gold if normalize_text(g)]
    preds = [p for p in pred if normalize_text(p)]
    edges = [[j for j, p in enumerate(preds) if match(g, p)] for g in golds]
    owner: dict[int, int] = {}  # pred index -> gold index

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(golds)))
    return tp, len(preds) - tp, len(golds) - tp


def single_value_counts(
    gold: Any, pred: Any, eq: Callable[[Any, Any], bool] | None = None
) -> tuple[int, int, int]:
    """(tp, fp, fn) for a single-valued slot where None means "not stated".

    A wrong value is both a false positive (something wrong was filled) and a false negative
    (the right value was missed) — the usual slot-filling convention.
    """
    same = eq or (lambda a, b: a == b)
    if gold is None and pred is None:
        return 0, 0, 0
    if gold is None:
        return 0, 1, 0
    if pred is None:
        return 0, 0, 1
    return (1, 0, 0) if same(gold, pred) else (0, 1, 1)


def phone_digits(phone: str | None) -> str | None:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    return digits or None


def time_band_of(t: time) -> str:
    """Contract bands: morning < 12:00, afternoon 12:00–17:59, evening >= 18:00."""
    if t.hour < 12:
        return "morning"
    if t.hour < 18:
        return "afternoon"
    return "evening"


# --------------------------------------------------------------------------------------------------
# date preferences
# --------------------------------------------------------------------------------------------------
DATE_FIELDS = ("dates", "after", "before", "weekdays", "time_band", "exact_time")


def _hhmm(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    m = re.match(r"^(\d{1,2}):(\d{2})", text)
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else text


def normalize_date_pref(pref: dict[str, Any] | None) -> dict[str, Any]:
    """Canonical comparable form of a DatePreference-like dict (gold or predicted).

    Empty values become None (``time_band='any'`` and empty lists included), so "not stated" has
    exactly one representation.
    """
    pref = pref or {}
    dates = sorted(str(d) for d in pref.get("dates") or [])
    weekdays = sorted(int(w) for w in pref.get("weekdays") or [])
    band = pref.get("time_band") or "any"
    return {
        "dates": tuple(dates) or None,
        "after": str(pref["after"]) if pref.get("after") else None,
        "before": str(pref["before"]) if pref.get("before") else None,
        "weekdays": tuple(weekdays) or None,
        "time_band": None if band == "any" else band,
        "exact_time": _hhmm(pref.get("exact_time")),
    }


def counter_to_sorted(counter: Counter[str]) -> dict[str, int]:
    """Deterministic dict (count desc, then key) for reports."""
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def top_patterns(counter: Counter[str]) -> list[list[Any]]:
    """``[[pattern, count], ...]`` most frequent first — a list, so the order survives sorted-key JSON."""
    return [[k, v] for k, v in counter_to_sorted(counter).items()]


__all__ = [
    "DATE_FIELDS",
    "accuracy",
    "add_counts",
    "confusion_matrix",
    "content_words",
    "counter_to_sorted",
    "lenient_match",
    "macro_f1",
    "match_lists",
    "normalize_date_pref",
    "normalize_text",
    "per_class_prf",
    "phone_digits",
    "prf",
    "ratio",
    "ratio_value",
    "single_value_counts",
    "time_band_of",
    "top_patterns",
    "topic_match",
]

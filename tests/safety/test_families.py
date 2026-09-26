"""Generalised mechanisms: phrase families, clause-scoped history/settled guards, reassurance, idioms."""

from __future__ import annotations

import re

import pytest

from main.safety import get_screener, screen
from main.safety.red_flags import LexiconSpec, RedFlagScreener, _clause_spans, _expand
from tests.safety.cases import POSITIVES, REVIEW_POSITIVES
from tests.safety.family_cases import FAMILIES, PRECISION_NEAR_MISSES

_CASES = [
    pytest.param(text, level, category, id=f"{family}-{kind}-{i}")
    for family, groups in FAMILIES.items()
    for kind, rows in groups.items()
    for i, (text, level, category) in enumerate(rows)
]


def _describe(text: str) -> str:
    hits = [(h.signal, h.surface, h.status) for h in get_screener().hits(text)]
    return f"{text!r} -> {screen(text)} hits={hits}"


@pytest.mark.parametrize(("text", "level", "category"), _CASES)
def test_phrase_families(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_has_five_positives_and_five_hard_negatives(family):
    groups = FAMILIES[family]
    assert len(groups["positives"]) >= 5 and len(groups["negatives"]) >= 5
    eval_marked = {"가슴 통증이 왼쪽 팔로 퍼져요", "피를 많이 토했어요"}  # sanity: tables are mostly our own
    assert sum(t in eval_marked for t, _, _ in groups["positives"]) <= 1


@pytest.mark.parametrize("text", PRECISION_NEAR_MISSES)
def test_new_families_do_not_fire_on_everyday_phrasing(text):
    assert screen(text).level == "none", _describe(text)


# ---- statuses explain the decision ----------------------------------------------------------------
def test_history_and_settled_statuses():
    screener = get_screener()
    assert {h.status for h in screener.hits("어릴 때 경련을 한 적이 있어요")} == {"history"}
    assert {h.status for h in screener.hits("숨이 찼는데 지금은 괜찮아요")} == {"settled"}
    # the guard is clause-scoped: the past clause is history, the current one stays active
    hits = screener.hits("예전에 기절한 적이 있는데 지금은 숨을 못 쉬겠어요")
    assert [(h.signal, h.status) for h in hits] == [
        ("loss_of_consciousness", "history"),
        ("dyspnea_severe", "active"),
    ]
    # a recurrence report in a later clause brings the past episode back
    assert {h.status for h in screener.hits("예전에 기절한 적이 있는데 오늘 또 그래요")} == {"active"}


def test_settled_symptom_still_counts_for_an_emergency_rule():
    # a transient chest pain with breathlessness still needs 119, although 숨참 alone would be settled
    assert screen("가슴이 아프고 숨이 찼는데 지금은 괜찮아요").level == "emergency"


# ---- metamorphic: an unrelated past episode must not cancel a current emergency --------------------
@pytest.mark.parametrize("prefix", ["어릴 때 수술한 적이 있는데, ", "예전에 입원한 적이 있어요. "])
def test_history_clause_does_not_leak_into_the_current_complaint(prefix):
    for text, level, _ in POSITIVES + REVIEW_POSITIVES:
        assert screen(prefix + text).level == level, _describe(prefix + text)


# ---- engine pieces --------------------------------------------------------------------------------
def test_clause_spans_split_on_punctuation_and_contrast_endings():
    compact = "헬스하다가숨이찼는데,지금은괜찮아요"
    breaks = re.compile("[,.!?]+|는데|다가")
    assert [compact[s:e] for s, e in _clause_spans(compact, breaks)] == ["헬스하", "숨이찼", "지금은괜찮아요"]


def test_fragments_nest_and_builtin_final_n_class():
    frags = {"A": "가<<B>>", "B": "나|다"}
    assert re.fullmatch(_expand("<<A>>", frags), "가다")
    final_n = re.compile(_expand("<<JONG_N>>적", {}))
    assert final_n.fullmatch("한적") and final_n.fullmatch("던적")
    assert not final_n.fullmatch("릴적")  # "어릴 적" (= when young) is not the experiential form
    with pytest.raises(ValueError, match="too deep"):
        _expand("<<X>>", {"X": "<<X>>"})


def _mini_spec(**extra) -> dict:
    spec = {
        "negation": {
            "connectors": "과",
            "links": "은|는|이|가",
            "cues": "없|괜찮",
            "contrast_after": "다가",
            "question_after": "까",
        },
        "temporal": {
            "clause_breaks": "[,.]+|는데",
            "remote_past": "예전에",
            "experiential": "<<JONG_N>>적이있",
            "present": "지금|오늘",
            "recurrence": "또(?:했|해요)",
            "settled_lead": "지금은",
            "settled": "괜찮",
        },
        "categories": {"demo": {"label": "데모 증상", "watch_for": "심해지면"}},
        "signals": {
            "sig": {"label": "데모", "patterns": ["코끼리발"], "settles": True},
            "ok": {"label": "안심", "patterns": ["호흡은괜찮"]},
        },
        "rules": [{"category": "demo", "level": "caution", "all_of": [["sig"]], "cleared_by": ["ok"]}],
    }
    spec.update(extra)
    return spec


def test_temporal_guards_are_data_driven():
    screener = RedFlagScreener(LexiconSpec.model_validate(_mini_spec()))
    assert screener.screen("코끼리발이 생겼어요").level == "caution"
    assert screener.screen("예전에 코끼리발이 생긴 적이있어요").level == "none"
    assert screener.screen("예전에 코끼리발이 생긴 적이있는데 또 했어요").level == "caution"
    assert screener.screen("코끼리발이 생겼는데 지금은 괜찮아요").level == "none"
    assert screener.screen("코끼리발이 생겼는데 호흡은 괜찮아요").level == "none"  # cleared_by


def test_temporal_false_exempts_a_signal():
    spec = _mini_spec()
    spec["signals"]["sig"]["temporal"] = False
    screener = RedFlagScreener(LexiconSpec.model_validate(spec))
    assert screener.screen("예전에 코끼리발이 생긴 적이있어요").level == "caution"


def test_cleared_by_is_validated():
    bad_level = _mini_spec(
        rules=[{"category": "demo", "level": "emergency", "all_of": [["sig"]], "cleared_by": ["ok"]}]
    )
    with pytest.raises(ValueError, match="only allowed on caution"):
        LexiconSpec.model_validate(bad_level)
    unknown = _mini_spec(
        rules=[{"category": "demo", "level": "caution", "all_of": [["sig"]], "cleared_by": ["nope"]}]
    )
    with pytest.raises(ValueError, match="cleared_by unknown"):
        LexiconSpec.model_validate(unknown)

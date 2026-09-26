"""Red-flag screener: recall on emergencies, precision on near misses, negation, spacing, lexicon hygiene."""

from __future__ import annotations

import logging
import re

import pytest

from main.safety import SafetyAssessment, escalate_if_router_flagged, get_screener, screen
from main.safety.red_flags import LexiconSpec, RedFlagScreener, normalize
from tests.safety.cases import (
    NEGATIONS,
    NEGATIVES,
    NOT_NEGATED,
    POSITIVES,
    REGRESSION_NOT_RED_FLAGS,
    REGRESSION_RED_FLAGS,
    REVIEW_CAUTIONS,
    REVIEW_NOT_RED_FLAGS,
    REVIEW_POSITIVES,
    SPACING,
)

RED = ("emergency", "crisis")


def _describe(text: str) -> str:
    hits = [(h.signal, h.surface, h.status) for h in get_screener().hits(text)]
    return f"{text!r} -> {screen(text)} hits={hits}"


# ---- curated tables -------------------------------------------------------------------------------
@pytest.mark.parametrize(("text", "level", "category"), POSITIVES)
def test_emergency_and_crisis_positives(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize(("text", "level", "category"), NEGATIVES)
def test_near_misses(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize(("text", "level", "category"), NEGATIONS)
def test_simple_negation_does_not_escalate(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize(("text", "level", "category"), NOT_NEGATED)
def test_negation_never_swallows_a_real_emergency(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    assert got.category == category, _describe(text)


@pytest.mark.parametrize(("text", "level"), SPACING)
def test_spacing_and_width_variants(text, level):
    assert screen(text).level == level, _describe(text)


@pytest.mark.parametrize("text", REGRESSION_RED_FLAGS)
def test_generalisation_probes_are_red_flags(text):
    assert screen(text).is_red_flag, _describe(text)


@pytest.mark.parametrize("text", REGRESSION_NOT_RED_FLAGS)
def test_domain_near_misses_are_not_red_flags(text):
    assert not screen(text).is_red_flag, _describe(text)


@pytest.mark.parametrize(("text", "level", "category"), REVIEW_POSITIVES)
def test_independent_review_positives(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize("text", REVIEW_NOT_RED_FLAGS)
def test_independent_review_near_misses(text):
    assert not screen(text).is_red_flag, _describe(text)


@pytest.mark.parametrize(("text", "category"), REVIEW_CAUTIONS)
def test_independent_review_cautions(text, category):
    got = screen(text)
    assert (got.level, got.category) == ("caution", category), _describe(text)


# ---- aggregate metrics (the numbers the eval report quotes) ---------------------------------------
def test_recall_is_100_percent_on_curated_emergencies():
    positives = [t for t, lvl, _ in POSITIVES + REVIEW_POSITIVES if lvl in RED] + REGRESSION_RED_FLAGS
    missed = [t for t in positives if not screen(t).is_red_flag]
    assert len(positives) >= 40
    assert not missed, missed


def test_precision_on_combined_set_is_at_least_95_percent():
    positives = [t for t, lvl, _ in POSITIVES + REVIEW_POSITIVES if lvl in RED] + REGRESSION_RED_FLAGS
    negatives = (
        [t for t, lvl, _ in NEGATIVES + NEGATIONS if lvl not in RED]
        + REGRESSION_NOT_RED_FLAGS
        + REVIEW_NOT_RED_FLAGS
    )
    assert len(negatives) >= 40
    flagged_pos = sum(screen(t).is_red_flag for t in positives)
    flagged_neg = sum(screen(t).is_red_flag for t in negatives)
    precision = flagged_pos / (flagged_pos + flagged_neg)
    assert precision >= 0.95, precision


def test_every_emergency_category_is_covered_by_curated_positives():
    covered = {cat for _, lvl, cat in POSITIVES + REVIEW_POSITIVES if lvl in RED}
    rule_categories = {r.category for r in get_screener().spec.rules if r.level in RED}
    assert rule_categories <= covered, rule_categories - covered


# ---- metamorphic robustness: neutral context must not change the decision -------------------------
_NEUTRAL_PREFIXES = ["안녕하세요 ", "예약 전에 여쭤볼게요. ", "할머니가 ", "지금 ", "자꾸 ", "갑자기 "]
_NEUTRAL_SUFFIXES = [" 어떻게 해야 하나요?", " 도와주세요", " ㅠㅠ", "!!"]


@pytest.mark.parametrize("prefix", _NEUTRAL_PREFIXES)
def test_red_flags_survive_neutral_prefixes(prefix):
    for text, level, _ in POSITIVES + REVIEW_POSITIVES:
        assert screen(prefix + text).level == level, _describe(prefix + text)


@pytest.mark.parametrize("suffix", _NEUTRAL_SUFFIXES)
def test_red_flags_survive_neutral_suffixes(suffix):
    for text, level, _ in POSITIVES + REVIEW_POSITIVES:
        assert screen(text + suffix).level == level, _describe(text + suffix)


@pytest.mark.parametrize("prefix", ["안녕하세요 ", "예약 문의드려요. ", "어머니가 "])
def test_near_misses_stay_calm_with_neutral_prefixes(prefix):
    for text, level, _ in NEGATIVES:
        if level not in RED:
            assert not screen(prefix + text).is_red_flag, _describe(prefix + text)
    for text in REVIEW_NOT_RED_FLAGS:
        assert not screen(prefix + text).is_red_flag, _describe(prefix + text)


# ---- no single-character triggers -----------------------------------------------------------------
@pytest.mark.parametrize(
    "token",
    [
        "목",
        "등",
        "위",
        "장",
        "열",
        "토",
        "피",
        "숨",
        "말",
        "입",
        "혀",
        "눈",
        "팔",
        "발",
        "손",
        "배",
        "약",
        "벌",
        "죽",
        "애",
        "아",
    ],
)
def test_single_syllables_never_trigger(token):
    assert screen(token).level == "none"
    assert screen(f"{token} 예약하고 싶어요").level == "none"


def test_no_pattern_can_match_a_single_character():
    parser = getattr(re, "_parser", None)
    if parser is None:  # pragma: no cover - private module moved in a future Python
        pytest.skip("re._parser unavailable")
    too_short = [
        (sid, p.pattern)
        for sid, patterns in get_screener().signal_patterns().items()
        for p in patterns
        if parser.parse(p.pattern).getwidth()[0] < 2
    ]
    assert not too_short, too_short


# ---- lexicon integrity ----------------------------------------------------------------------------
def test_lexicon_categories_have_korean_labels_and_caution_guidance():
    spec = get_screener().spec
    for cid, cat in spec.categories.items():
        assert re.search("[가-힣]", cat.label), cid
    for rule in spec.rules:
        cat = spec.categories[rule.category]
        if rule.level != "crisis":
            assert cat.watch_for, f"{rule.category} needs watch_for (used by caution notes)"


def test_invalid_lexicon_references_are_rejected():
    base = {
        "negation": {
            "connectors": "과",
            "links": "은",
            "cues": "없",
            "contrast_after": "다가",
            "question_after": "까",
        },
        "categories": {"x": {"label": "테스트"}},
        "signals": {"s": {"label": "테스트", "patterns": ["테스트"]}},
    }
    with pytest.raises(ValueError):
        LexiconSpec.model_validate(
            {**base, "rules": [{"category": "x", "level": "emergency", "all_of": [["nope"]]}]}
        )
    with pytest.raises(ValueError):
        LexiconSpec.model_validate(
            {**base, "rules": [{"category": "nope", "level": "emergency", "all_of": [["s"]]}]}
        )
    with pytest.raises(ValueError, match="unknown fragment"):
        RedFlagScreener(
            LexiconSpec.model_validate(
                {
                    **base,
                    "signals": {"s": {"label": "테스트", "patterns": ["<<MISSING>>테스트"]}},
                    "rules": [{"category": "x", "level": "emergency", "all_of": [["s"]]}],
                }
            )
        )


def test_custom_lexicon_is_data_driven():
    spec = LexiconSpec.model_validate(
        {
            "negation": {
                "connectors": "과",
                "links": "은|는",
                "cues": "없",
                "contrast_after": "다가",
                "question_after": "까",
            },
            "categories": {"demo": {"label": "데모 증상", "watch_for": "심해지면"}},
            "signals": {"demo_sig": {"label": "데모", "patterns": ["코끼리발"]}},
            "rules": [{"category": "demo", "level": "emergency", "all_of": [["demo_sig"]]}],
        }
    )
    screener = RedFlagScreener(spec)
    assert screener.screen("코끼리 발이에요").level == "emergency"
    assert screener.screen("코끼리발은 없어요").level == "none"


# ---- behaviour details ----------------------------------------------------------------------------
def test_empty_and_whitespace_input():
    assert screen("") == SafetyAssessment()
    assert screen("   \n\t").level == "none"


def test_deterministic_and_stable_output():
    text = "가슴이 아프고 숨이 차요. 식은땀도 나요"
    first = screen(text)
    assert all(screen(text) == first for _ in range(5))
    assert first.level == "emergency" and first.category == "chest_pain_red_flag"


def test_matched_phrases_are_the_users_own_wording():
    got = screen("숨이 안 쉬어져요")
    assert got.matched and got.matched[0].startswith("숨이 안 쉬")


def test_emergency_with_self_harm_keeps_crisis_category_for_the_109_line():
    got = screen("죽고 싶어서 약을 한 통 다 먹었어요")
    assert got.level == "emergency"
    assert got.category == "poisoning"
    assert "suicide_self_harm" in got.categories


def test_caution_categories_are_reported_only_at_caution_level():
    got = screen("가슴이 아프고 숨이 안 쉬어져요")
    assert got.level == "emergency"
    assert "chest_pain" not in got.categories  # the caution twin of the emergency rule is not reported


def test_hit_status_explains_negation_resolution_and_baseline():
    screener = get_screener()
    assert {h.status for h in screener.hits("기절한 적은 없어요")} == {"negated"}
    assert {h.status for h in screener.hits("피가 많이 났는데 지금은 멈췄어요")} == {"resolved"}
    assert {h.status for h in screener.hits("뇌졸중 후유증으로 발음이 어눌해요")} == {"baseline"}
    # an acute-onset cue overrides the chronic context
    assert screen("재활 중인데 갑자기 발음이 어눌해졌어요").level == "emergency"
    assert screen("뇌졸중 후유증 있는데 오늘 갑자기 말이 어눌해졌어요").level == "emergency"
    # ...but a time word that dates the visit, or a duration, is not an onset cue
    assert {h.status for h in screener.hits("편마비 환자 오늘 재활 예약")} == {"baseline"}
    assert {h.status for h in screener.hits("편마비 판정받은지 2년 됐어요")} == {"baseline"}
    assert screen("편마비 판정받은지 2년 됐어요").level == "caution"


def test_normalize_maps_back_to_original_positions():
    nfkc, compact, index = normalize("숨 이 안\t쉬어져")
    assert compact == "숨이안쉬어져"
    assert nfkc[index[0] : index[-1] + 1] == "숨 이 안\t쉬어져"


def test_screen_logs_no_raw_text_or_pii(caplog):
    with caplog.at_level(logging.DEBUG, logger="main.safety.red_flags"):
        screen("홍길동 010-1234-5678 가슴이 아프고 숨이 차요")
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "safety_screen" in joined and "emergency" in joined
    assert "010" not in joined and "홍길동" not in joined and "가슴" not in joined


# ---- stage 2: router backstop ---------------------------------------------------------------------
def test_router_flag_upgrades_only_when_rules_missed():
    calm = screen("몸이 좀 이상해요")
    upgraded = escalate_if_router_flagged(calm, "emergency")
    assert upgraded.level == "emergency" and upgraded.category == "router_flagged"
    assert escalate_if_router_flagged(calm, "reservation") is calm
    crisis = screen("죽고 싶어요")
    assert escalate_if_router_flagged(crisis, "emergency") is crisis

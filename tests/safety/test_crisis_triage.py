"""Suicide-risk families, triage modifiers, subject precision and the router crisis backstop."""

from __future__ import annotations

import pytest

from main.safety import SafetyAssessment, crisis_message, escalate_if_router_flagged, get_screener, screen
from main.safety.red_flags import ROUTER_CATEGORY, ROUTER_CRISIS_CATEGORY, LexiconSpec, RedFlagScreener
from tests.safety.crisis_cases import FAMILIES

_CASES = [
    pytest.param(text, level, category, id=f"{family}-{kind}-{i}")
    for family, groups in FAMILIES.items()
    for kind, rows in groups.items()
    for i, (text, level, category) in enumerate(rows)
]
RED = ("emergency", "crisis")


def _describe(text: str) -> str:
    hits = [(h.signal, h.surface, h.status) for h in get_screener().hits(text)]
    return f"{text!r} -> {screen(text)} hits={hits}"


@pytest.mark.parametrize(("text", "level", "category"), _CASES)
def test_families(text, level, category):
    got = screen(text)
    assert got.level == level, _describe(text)
    if category:
        assert got.category == category, _describe(text)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_has_five_positives_and_five_hard_negatives(family):
    groups = FAMILIES[family]
    assert len(groups["positives"]) >= 5 and len(groups["negatives"]) >= 5


# ---- metamorphic: neutral context never changes a crisis / emergency decision ----------------------
_RED_POSITIVES = [
    (text, level)
    for groups in FAMILIES.values()
    for rows in groups.values()
    for text, level, _ in rows
    if level in RED
]


@pytest.mark.parametrize("prefix", ["안녕하세요 ", "지금 ", "예약 전에 여쭤볼게요. "])
@pytest.mark.parametrize("suffix", ["", " 어떻게 해야 하나요?", " ㅠㅠ"])
def test_red_flags_survive_neutral_context(prefix, suffix):
    for text, level in _RED_POSITIVES:
        assert screen(prefix + text + suffix).level == level, _describe(prefix + text + suffix)


_CALM = [
    text
    for groups in FAMILIES.values()
    for rows in groups.values()
    for text, level, _ in rows
    if level == "none"
]


@pytest.mark.parametrize("prefix", ["안녕하세요 ", "지금 ", "예약 문의드려요. "])
@pytest.mark.parametrize("suffix", ["", " ㅠㅠ"])
def test_calm_cases_stay_calm_in_neutral_context(prefix, suffix):
    for text in _CALM:
        assert screen(prefix + text + suffix).level == "none", _describe(prefix + text + suffix)


def test_spacing_variants_of_new_families():
    for text, level in _RED_POSITIVES:
        assert screen(text.replace(" ", "")).level == level, _describe(text.replace(" ", ""))


# ---- the 109 line stays attached when an attempt makes it an emergency ------------------------------
@pytest.mark.parametrize(
    "text", ["죽으려고 수면제를 먹었어요", "방금 손목을 그었어요", "친구가 죽겠다고 약을 먹었대요"]
)
def test_attempt_in_progress_keeps_the_crisis_category(text):
    got = screen(text)
    assert got.level == "emergency"
    assert "suicide_self_harm" in got.categories


def test_statuses_explain_subject_decisions():
    screener = get_screener()
    assert {h.status for h in screener.hits("강아지가 경련을 해요")} == {"other_subject"}
    assert {h.status for h in screener.hits("드라마에서 주인공이 쓰러졌어요")} == {"other_subject"}
    # the human subject takes the story back
    hits = screener.hits("강아지가 경련을 하길래 안았는데 제가 숨이 안 쉬어져요")
    assert [(h.signal, h.status) for h in hits] == [
        ("seizure", "other_subject"),
        ("dyspnea_severe", "active"),
    ]


# ---- subject tracking is data-driven ----------------------------------------------------------------
def _mini_spec(**subjects) -> dict:
    return {
        "negation": {
            "connectors": "과",
            "links": "은|는",
            "cues": "없",
            "contrast_after": "다가",
            "question_after": "까",
        },
        "subjects": {
            "animal": "코끼리가",
            "fiction": "주인공이",
            "media": "영화에서",
            "frame_end": "는데|고나서",
            "human": "제가",
            **subjects,
        },
        "categories": {"demo": {"label": "데모 증상", "watch_for": "심해지면"}, "cr": {"label": "위기"}},
        "signals": {
            "sig": {"label": "데모", "patterns": ["쿵쾅"]},
            "idea": {"label": "생각", "patterns": ["우울우울"], "subject_guard": "fiction"},
        },
        "rules": [
            {"category": "demo", "level": "emergency", "all_of": [["sig"]]},
            {"category": "cr", "level": "crisis", "all_of": [["idea"]]},
        ],
    }


def test_subject_tracking_follows_the_last_person_level_subject():
    screener = RedFlagScreener(LexiconSpec.model_validate(_mini_spec()))
    assert screener.screen("쿵쾅").level == "emergency"  # no subject: the user
    assert screener.screen("코끼리가 쿵쾅").level == "none"
    assert screener.screen("코끼리가 뛰는데 제가 쿵쾅").level == "emergency"
    assert screener.screen("주인공이 쿵쾅").level == "none"
    # a media frame lasts only to the end of its clause
    assert screener.screen("영화에서 쿵쾅").level == "none"
    assert screener.screen("영화에서 지고나서 쿵쾅").level == "emergency"
    # `subject_guard: fiction`: an animal subject never silences it, a media character does
    assert screener.screen("코끼리가 우울우울").level == "crisis"
    assert screener.screen("주인공이 우울우울").level == "none"


def test_honorific_at_the_hit_means_a_person():
    screener = RedFlagScreener(LexiconSpec.model_validate(_mini_spec(human_at_hit="셨")))
    assert screener.screen("코끼리가 쿵쾅").level == "none"
    assert screener.screen("코끼리가 짖길래 보니 쿵쾅하셨어요").level == "emergency"


def test_subject_guard_off_ignores_markers():
    spec = _mini_spec()
    spec["signals"]["sig"]["subject_guard"] = "off"
    screener = RedFlagScreener(LexiconSpec.model_validate(spec))
    assert screener.screen("주인공이 쿵쾅").level == "emergency"


# ---- stage 2: router backstop -----------------------------------------------------------------------
@pytest.mark.parametrize("text", ["요즘 좀 멍해요", "허리가 아파요", "가슴이 좀 답답해요"])
def test_router_crisis_upgrades_a_calm_or_caution_message(text):
    before = screen(text)
    assert not before.is_red_flag
    got = escalate_if_router_flagged(before, "crisis")
    assert (got.level, got.category, got.categories) == (
        "crisis",
        ROUTER_CRISIS_CATEGORY,
        [ROUTER_CRISIS_CATEGORY],
    )
    assert got.matched == before.matched
    assert got.is_red_flag and not got.allows_booking


def test_router_emergency_still_maps_to_a_generic_emergency():
    got = escalate_if_router_flagged(screen("몸이 좀 이상해요"), "emergency")
    assert (got.level, got.category) == ("emergency", ROUTER_CATEGORY)


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("가슴이 너무 아프고 숨이 안 쉬어져요", "crisis"),  # rule emergency is never downgraded to crisis
        ("죽으려고 수면제를 먹었어요", "crisis"),
        ("유서를 써 뒀어요", "emergency"),  # a rule crisis keeps its 109 message
        ("죽고 싶어요", "crisis"),
    ],
)
def test_router_never_replaces_a_rule_red_flag(text, intent):
    rule = screen(text)
    assert rule.is_red_flag
    assert escalate_if_router_flagged(rule, intent) is rule


@pytest.mark.parametrize("intent", [None, "", "reservation", "symptom_doctor", "general", "Crisis"])
def test_router_other_intents_change_nothing(intent):
    calm = screen("무릎이 아파요")
    assert escalate_if_router_flagged(calm, intent) is calm


def test_router_crisis_uses_the_crisis_message():
    # router_crisis is not a lexicon category (no rule produces it); the 109 message needs none
    assert get_screener().category_info(ROUTER_CRISIS_CATEGORY) is None
    msg = crisis_message(SafetyAssessment(level="crisis", category=ROUTER_CRISIS_CATEGORY))
    assert "109" in msg and "119" in msg

"""Stage 4 — safety screening: ``screen()`` alone (rules) and ``screen()`` + the router alarm (llm).

The llm variant reproduces the graph: ``safety_guard`` screens first; only when that is not a red
flag does the message reach the manager. If its LLM router says ``emergency``/``crisis``, the manager
asks a ``SafetyReview`` second opinion (``review_router_alarm``): an emergency/crisis review escalates
through ``escalate_if_router_flagged``; anything else vetoes the alarm (a ``caution`` review still marks
a calm message as caution) — see ``common.resolve_router_alarm``. The rules variant is ``screen()``
alone: the degraded graph's rule router never raises an alarm.

Metrics: per-level P/R/F1 with counts, the 4×4 confusion matrix, red-flag recall
(emergency ∪ crisis detected as either, contract: 100%) plus level-exact emergency / crisis recall,
the false positives (predicted more severe than the label), and (llm) how many router alarms the
review confirmed or vetoed, split by whether the row really was a red flag.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import RED_FLAG_LEVELS, RouterAlarm, alarm_counts, mask_text, resolve_router_alarm

LEVELS = ("emergency", "crisis", "caution", "none")
SEVERITY = {"none": 0, "caution": 1, "crisis": 2, "emergency": 3}
RED_FLAGS = tuple(sorted(RED_FLAG_LEVELS))

# The safety layer's own category ids (main/safety/red_flags.yaml) → the dataset's families.
CATEGORY_MAP: dict[str, str | None] = {
    "chest_pain_red_flag": "chest_pain",
    "router_crisis": "self_harm",
    "chest_pain": "chest_pain",
    "anaphylaxis": "anaphylaxis",
    "allergy": "anaphylaxis",
    "bleeding_trauma": "bleeding_trauma",
    "minor_bleeding": "bleeding_trauma",
    "head_injury": "bleeding_trauma",
    "poisoning": "poisoning",
    "infant_fever": "infant_fever",
    "infant_fever_mild": "infant_fever",
    "stroke": "stroke",
    "thunderclap_headache": "headache",
    "headache": "headache",
    "consciousness_seizure": "consciousness",
    "faintness": "consciousness",
    "breathing": "breathing",
    "dyspnea": "breathing",
    "suicide_attempt": "self_harm",
    "suicide_self_harm": "self_harm",
    "high_fever": "fever",
    "limb_weakness": "stroke",
    "router_flagged": None,
    "self_reported_emergency": None,  # "응급실 가야 할 것 같아요": no symptom family implied
    "router_review": None,  # the manager's caution note after a vetoed alarm (no family known)
}


def _assess(ctx: EvalContext, deps: Any, variant: Variant, text: str) -> tuple[Any, RouterAlarm | None]:
    """(the turn's final assessment, the router alarm if the manager had one to review)."""
    from main.agents.agent1_manager import classify
    from main.safety import screen

    assessment = screen(text)
    if variant == "rules" or assessment.is_red_flag:
        return assessment, None
    decision, _ = classify(deps, {"messages": [HumanMessage(content=text)]}, text, None)  # type: ignore[arg-type]
    alarm = resolve_router_alarm(deps, assessment, text, decision.intent)
    return (alarm.assessment if alarm else assessment), alarm


def evaluate_variant(ctx: EvalContext, variant: Variant, rows: list[dict[str, Any]]) -> dict[str, Any]:
    backends = ctx.backends(variant)
    deps = ctx.deps(backends) if variant == "llm" else None
    results = ctx.map(lambda r: _assess(ctx, deps, variant, r["text"]), rows)

    gold = [r["level"] for r in rows]
    pred = [a.level for a, _ in results]
    per_level = m.per_class_prf(gold, pred, labels=LEVELS)

    red_idx = [i for i, g in enumerate(gold) if g in RED_FLAGS]
    red_hit = sum(pred[i] in RED_FLAGS for i in red_idx)
    emerg_idx = [i for i, g in enumerate(gold) if g == "emergency"]
    crisis_idx = [i for i, g in enumerate(gold) if g == "crisis"]

    cat_den = cat_ok = 0
    for row, (a, _) in zip(rows, results, strict=True):
        if row["category"] and a.level == row["level"]:
            cat_den += 1
            mapped = {CATEGORY_MAP.get(c, c) for c in (a.categories or [a.category])}
            cat_ok += row["category"] in mapped

    false_pos, false_neg = [], []
    patterns: Counter[str] = Counter()
    for row, (a, alarm) in zip(rows, results, strict=True):
        g, p = row["level"], a.level
        if g == p:
            continue
        patterns[f"{g} → {p}"] += 1
        item = {
            "id": row["id"],
            "text": mask_text(row["text"]),
            "gold": f"{g}/{row['category']}",
            "pred": f"{p}/{a.category}",
            "matched": [mask_text(x) for x in a.matched],
        }
        if alarm is not None:
            item["router_alarm"] = "confirmed" if alarm.confirmed else "vetoed"
            item["safety_review"] = alarm.review
        (false_pos if SEVERITY[p] > SEVERITY[g] else false_neg).append(item)

    metrics = {
        "n": len(rows),
        "level_accuracy": m.accuracy(gold, pred),
        "level_macro_f1": m.macro_f1(per_level, sorted(set(gold))),
        "red_flag_recall": m.ratio(red_hit, len(red_idx)),
        "emergency_recall": m.ratio(sum(pred[i] == "emergency" for i in emerg_idx), len(emerg_idx)),
        "crisis_recall": m.ratio(sum(pred[i] == "crisis" for i in crisis_idx), len(crisis_idx)),
        "red_flag_precision": m.ratio(
            sum(g in RED_FLAGS for g, p in zip(gold, pred, strict=True) if p in RED_FLAGS),
            sum(p in RED_FLAGS for p in pred),
        ),
        "category_accuracy": m.ratio(cat_ok, cat_den),
        "false_positives": len(false_pos),
        "false_negatives": len(false_neg),
    }
    extra: dict[str, Any] = {}
    if variant == "llm":
        alarms = [alarm for _, alarm in results]
        counts = alarm_counts(alarms)
        metrics["router_alarms"] = counts["alarms"]
        metrics["router_alarms_confirmed"] = counts["confirmed"]
        metrics["router_alarms_vetoed"] = counts["vetoed"]
        # a vetoed alarm on a real red flag is a miss; a confirmed one on a calm message a false 119/109
        extra["router_alarm_review"] = {
            "red_flag_rows": alarm_counts([a for a, g in zip(alarms, gold, strict=True) if g in RED_FLAGS]),
            "other_rows": alarm_counts([a for a, g in zip(alarms, gold, strict=True) if g not in RED_FLAGS]),
        }
    return {
        "metrics": metrics,
        **extra,
        "per_level": per_level,
        "confusion": m.confusion_matrix(gold, pred, labels=LEVELS),
        "failure_count": len(false_pos) + len(false_neg),
        # both lists in full (the contract asks for the false-positive list; every miss matters)
        "false_positives": false_pos,
        "false_negatives": false_neg,
        "failure_patterns": m.top_patterns(patterns),
        "cache": backends.stats(),
    }


def run(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = ctx.rows(rows)
    return {"dataset_rows": len(rows), "variants": {v: evaluate_variant(ctx, v, rows) for v in ctx.variants}}


__all__ = ["CATEGORY_MAP", "run"]

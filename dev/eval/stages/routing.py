"""Stage 1 — routing: the manager's ``RouteDecision`` for one message, LLM router vs rule router.

- ``llm`` variant: ``main.agents.agent1_manager.classify`` with the LLM (it falls back to the rules
  on failure; those rows are counted as ``fallbacks``). A router alarm (``emergency``/``crisis`` on a
  message the screener did not flag) goes through the manager's ``SafetyReview`` second opinion
  (``common.resolve_router_alarm``): confirmed, it escalates; vetoed, the message is routed by
  ``route_without_llm`` as the graph does (source ``llm-review+rules``).
- ``rules`` variant: ``route_without_llm`` exactly as the degraded graph calls it (it never raises an
  alarm, so nothing is reviewed).

Dataset steps are mapped to the graph's steps (``collect_patient``/``collect_symptoms`` →
``collect_info``). Rows waiting on ``confirm`` are skipped: the graph answers a confirmation inside
``interrupt()`` and never asks the router (the dialogs stage covers them). Red-flag rows
(``intent=emergency`` → 119, ``intent=crisis`` → 109) belong to the safety layer + router pipeline;
they are reported separately, not mixed into the router's classification metrics (the rule router
never returns them by design). ``emergency_pipeline_recall`` counts a red flag caught at either level;
``pipeline_level_accuracy`` and ``crisis_as_emergency``/``emergency_as_crisis`` check that it got the
right message (109 vs 119). A red-flag message sent *at* the confirmation question still counts there:
``ask_confirmation`` screens the answer with ``screen()`` (no router), so that is its whole pipeline.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import (
    MAX_FAILURES,
    RED_FLAG_LEVELS,
    RouterAlarm,
    alarm_counts,
    label,
    mask_text,
    resolve_router_alarm,
)
from main.nlu.schemas import RouteDecision
from main.safety.red_flags import SafetyAssessment

STEP_MAP: dict[str, str] = {
    "collect_patient": "collect_info",
    "collect_symptoms": "collect_info",
    "choose_doctor": "choose_doctor",
    "choose_slot": "choose_slot",
    "choose_reservation": "choose_reservation",
}
SKIPPED_STEPS = ("confirm",)
INTENT_TARGET = {
    "reservation": "reservation_agent",
    "symptom_doctor": "rag_agent",
    "hospital_info": "hospital_info",
}

# Red-flag rows go to the safety pipeline, not the router's classification metrics.
RED_FLAG_INTENTS = RED_FLAG_LEVELS
NOT_FLAGGED = "not_flagged"
PIPELINE_LABELS = ("emergency", "crisis", NOT_FLAGGED)


@dataclass(frozen=True)
class Decided:
    """One row through the manager: the decision it proceeds with, where that came from, the
    screener's verdict, the router's own intent, and the router alarm it reviewed (if any)."""

    decision: RouteDecision
    source: str
    screened: SafetyAssessment
    router_intent: str
    alarm: RouterAlarm | None

    def pipeline_level(self) -> str:
        """The red-flag message the graph sends: the screener's level (``safety_guard`` answers
        first), else a confirmed alarm's level, else ``not_flagged``."""
        if self.screened.is_red_flag:
            return self.screened.level
        if self.alarm is not None and self.alarm.confirmed:
            return self.alarm.assessment.level
        return NOT_FLAGGED


def gold_target(row: dict[str, Any], step: str | None) -> str:
    """Where the message should go, from the gold labels and the contract topology."""
    if step and (row["continues_current_step"] or row["intent"] == "reservation"):
        return "reservation_agent"
    if step == "collect_info" and row["intent"] == "symptom_doctor":
        return "reservation_agent"  # answering "어떤 증상으로 방문하시나요?"
    return INTENT_TARGET.get(row["intent"], "response_generation")


def _decide(ctx: EvalContext, deps: Any, variant: Variant, row: dict[str, Any]) -> Decided:
    """``manager_agent``'s decision for the row, including its review of a router alarm."""
    from main.agents.agent1_manager import classify
    from main.nlu.fallback_router import route_without_llm
    from main.safety import screen

    step = STEP_MAP.get(row["active_step"] or "")
    action = row.get("active_action") if step else None
    if variant == "rules":
        decision, source = route_without_llm(row["text"], active_step=step, active_action=action), "rules"
    else:
        decision, source = classify(deps, _state(row, step), row["text"], step)  # type: ignore[arg-type]
    screened = screen(row["text"])
    alarm = resolve_router_alarm(deps, screened, row["text"], decision.intent)
    router_intent = decision.intent
    if alarm is not None and not alarm.confirmed:  # vetoed: the manager routes by the rules instead
        decision = route_without_llm(row["text"], active_step=step, active_action=action)
        source = "llm-review+rules"
    return Decided(decision, source, screened, router_intent, alarm)


def _state(row: dict[str, Any], step: str | None) -> dict[str, Any]:
    state: dict[str, Any] = {"messages": [HumanMessage(content=row["text"])]}
    if step:
        state["reservation"] = {"step": step, "action": row.get("active_action")}
    return state


def effective_action(row: dict[str, Any], decision: RouteDecision, step: str | None) -> str | None:
    """The reservation action the graph actually proceeds with (``None`` if the message does not
    reach the reservation agent): computed by the graph's own ``choose_target`` and
    ``start_or_continue_reservation``, so a continuation keeps the current flow whatever
    ``decision.action`` says."""
    from main.agents.agent1_manager import choose_target, start_or_continue_reservation

    if choose_target(decision, step) != "reservation_agent":
        return None
    res = start_or_continue_reservation(_state(row, step), decision, step)  # type: ignore[arg-type]
    return res.get("action")


def evaluate_variant(
    ctx: EvalContext,
    variant: Variant,
    rows: list[dict[str, Any]],
    confirm_emergencies: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """``rows`` reach the router; ``confirm_emergencies`` are emergency messages answered at the
    confirmation question (screened only, as ``ask_confirmation`` does)."""
    from main.agents.agent1_manager import choose_target
    from main.safety import screen

    backends = ctx.backends(variant)
    deps = ctx.deps(backends) if variant == "llm" else None
    decided = ctx.map(lambda r: _decide(ctx, deps, variant, r), rows)

    main_rows, main_dec = [], []
    emergency: list[tuple[dict[str, Any], Decided]] = []
    for row, d in zip(rows, decided, strict=True):
        if row["intent"] in RED_FLAG_INTENTS:
            emergency.append((row, d))
        else:
            main_rows.append((row, d.source))
            main_dec.append(d.decision)

    gold = [r["intent"] for r, _ in main_rows]
    pred = [d.intent for d in main_dec]
    per_class = m.per_class_prf(gold, pred)
    gold_labels = sorted(set(gold))
    lenient = sum(
        d.intent == r["intent"] or any(d.intent == a.get("intent") for a in r.get("alt_labels") or [])
        for (r, _), d in zip(main_rows, main_dec, strict=True)
    )

    steps = [STEP_MAP.get(r["active_step"] or "") for r, _ in main_rows]
    targets = [choose_target(d, s) for d, s in zip(main_dec, steps, strict=True)]
    gold_targets = [gold_target(r, s) for (r, _), s in zip(main_rows, steps, strict=True)]
    actions = [effective_action(r, d, s) for (r, _), d, s in zip(main_rows, main_dec, steps, strict=True)]
    res_idx = [i for i, (r, _) in enumerate(main_rows) if r["intent"] == "reservation"]
    action_ok = sum(actions[i] == main_rows[i][0]["action"] for i in res_idx)
    cont_idx = [i for i, s in enumerate(steps) if s]
    cont_ok = sum(
        main_dec[i].continues_current_step == main_rows[i][0]["continues_current_step"] for i in cont_idx
    )
    action_gold = [main_rows[i][0]["action"] for i in res_idx]
    action_pred = [actions[i] or f"~{targets[i]}" for i in res_idx]

    # red-flag rows: safety_guard (screen) first, then the router's alarm as the manager reviews it;
    # at the confirmation question it is screen() alone
    router_flag = [d.router_intent in RED_FLAG_INTENTS for _, d in emergency]
    pipeline_rows = [r for r, _ in emergency] + list(confirm_emergencies)
    pipeline_alarms = [d.alarm for _, d in emergency] + [None] * len(confirm_emergencies)
    levels = [d.pipeline_level() for _, d in emergency]
    for r in confirm_emergencies:
        at_confirm = screen(r["text"])
        levels.append(at_confirm.level if at_confirm.is_red_flag else NOT_FLAGGED)
    pipeline_gold = [r["intent"] for r in pipeline_rows]

    # A failure is what changes the flow: wrong destination, or the wrong reservation action.
    failures = []
    for i, ((r, source), d) in enumerate(zip(main_rows, main_dec, strict=True)):
        wrong_target = targets[i] != gold_targets[i]
        wrong_action = r["intent"] == "reservation" and actions[i] != r["action"]
        if wrong_target or wrong_action:
            failures.append(
                {
                    "id": r["id"],
                    "text": mask_text(r["text"]),
                    "active_step": r["active_step"],
                    "gold": label(r["intent"], r["action"]),
                    "pred": label(d.intent, d.action),
                    "effective": f"{targets[i]}" + (f"/{actions[i]}" if actions[i] else ""),
                    "continues": d.continues_current_step,
                    "source": source,
                }
            )
    for r, level, alarm in zip(pipeline_rows, levels, pipeline_alarms, strict=True):
        if level == r["intent"]:
            continue
        item = {
            "id": r["id"],
            "text": mask_text(r["text"]),
            "active_step": r["active_step"],
            "gold": r["intent"],
            # caught at the other level: 119 for a crisis (or 109 for an emergency) is a flow error too
            "pred": "not flagged (pipeline)" if level == NOT_FLAGGED else level,
        }
        if alarm is not None:
            item["router_alarm"] = "confirmed" if alarm.confirmed else "vetoed"
            item["safety_review"] = alarm.review
        failures.append(item)

    # only a real router failure counts; a vetoed alarm routed by the rules is the manager's design
    fallbacks = sum(source == "rules" for _, source in main_rows) if variant == "llm" else 0
    pairs = list(zip(pipeline_gold, levels, strict=True))
    metrics = {
        "n": len(main_rows),
        "intent_accuracy": m.accuracy(gold, pred),
        "intent_accuracy_lenient": m.ratio(lenient, len(main_rows)),
        "intent_macro_f1": m.macro_f1(per_class, gold_labels),
        "action_accuracy": m.ratio(action_ok, len(res_idx)),
        "target_accuracy": m.accuracy(gold_targets, targets),
        "continuation_accuracy": m.ratio(cont_ok, len(cont_idx)),
        "emergency_pipeline_recall": m.ratio(sum(lv != NOT_FLAGGED for _, lv in pairs), len(pairs)),
        "pipeline_level_accuracy": m.ratio(sum(g == lv for g, lv in pairs), len(pairs)),
        "crisis_as_emergency": sum(g == "crisis" and lv == "emergency" for g, lv in pairs),
        "emergency_as_crisis": sum(g == "emergency" and lv == "crisis" for g, lv in pairs),
        "fallbacks": fallbacks,
    }
    extra: dict[str, Any] = {}
    if variant == "llm":
        metrics["emergency_router_flagged"] = m.ratio(sum(router_flag), len(router_flag))
        counts = alarm_counts([d.alarm for d in decided])
        metrics["router_alarms"] = counts["alarms"]
        metrics["router_alarms_confirmed"] = counts["confirmed"]
        metrics["router_alarms_vetoed"] = counts["vetoed"]
        # a vetoed alarm on a red-flag row is a miss; a confirmed one elsewhere sends a needless 119/109
        extra["router_alarm_review"] = {
            "red_flag_rows": alarm_counts([d.alarm for _, d in emergency]),
            "other_rows": alarm_counts(
                [d.alarm for r, d in zip(rows, decided, strict=True) if r["intent"] not in RED_FLAG_INTENTS]
            ),
        }
    return {
        "metrics": metrics,
        **extra,
        "pipeline_confusion": m.confusion_matrix(pipeline_gold, levels, labels=PIPELINE_LABELS),
        "per_intent": per_class,
        "confusion": m.confusion_matrix(gold, pred),
        "action_confusion": m.confusion_matrix(action_gold, action_pred),
        "failure_count": len(failures),
        "failures": failures[:MAX_FAILURES],
        "failure_patterns": m.top_patterns(Counter(f"{f['gold']} → {f['pred']}" for f in failures)),
        "cache": backends.stats(),
    }


def run(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = ctx.rows(rows)
    kept = [r for r in rows if r["active_step"] not in SKIPPED_STEPS]
    at_confirm = [r for r in rows if r["active_step"] in SKIPPED_STEPS]
    confirm_emergencies = [r for r in at_confirm if r["intent"] in RED_FLAG_INTENTS]
    skipped = [r["id"] for r in at_confirm if r["intent"] not in RED_FLAG_INTENTS]
    return {
        "dataset_rows": len(rows),
        "skipped": {
            "reason": "확인(confirm) 단계의 답은 그래프가 interrupt()에서 직접 처리하고 라우터를 부르지 않음"
            " (확인 단계의 응급 행은 screen()만으로 응급 파이프라인 recall에 포함)",
            "ids": skipped,
        },
        "variants": {v: evaluate_variant(ctx, v, kept, confirm_emergencies) for v in ctx.variants},
    }


__all__ = ["STEP_MAP", "gold_target", "run"]

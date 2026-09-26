"""Stage 1 — routing: the manager's ``RouteDecision`` for one message, LLM router vs rule router.

- ``llm`` variant: ``main.agents.agent1_manager.classify`` with the LLM (it falls back to the rules
  on failure; those rows are counted as ``fallbacks``).
- ``rules`` variant: ``route_without_llm`` exactly as the degraded graph calls it.

Dataset steps are mapped to the graph's steps (``collect_patient``/``collect_symptoms`` →
``collect_info``). Rows waiting on ``confirm`` are skipped: the graph answers a confirmation inside
``interrupt()`` and never asks the router (the dialogs stage covers them). ``intent=emergency`` rows
belong to the safety layer + router pipeline; they are reported separately, not mixed into the
router's classification metrics (the rule router never returns ``emergency`` by design). An
emergency message sent *at* the confirmation question still counts there: ``ask_confirmation``
screens the answer with ``screen()`` (no router), so that is its whole pipeline.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import MAX_FAILURES, label, mask_text
from main.nlu.schemas import RouteDecision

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
RED_FLAG_INTENTS = frozenset({"emergency", "crisis"})


def gold_target(row: dict[str, Any], step: str | None) -> str:
    """Where the message should go, from the gold labels and the contract topology."""
    if step and (row["continues_current_step"] or row["intent"] == "reservation"):
        return "reservation_agent"
    if step == "collect_info" and row["intent"] == "symptom_doctor":
        return "reservation_agent"  # answering "어떤 증상으로 방문하시나요?"
    return INTENT_TARGET.get(row["intent"], "response_generation")


def _decide(ctx: EvalContext, deps: Any, variant: Variant, row: dict[str, Any]) -> tuple[RouteDecision, str]:
    from main.agents.agent1_manager import classify
    from main.nlu.fallback_router import route_without_llm

    step = STEP_MAP.get(row["active_step"] or "")
    if variant == "rules":
        action = row.get("active_action") if step else None
        return route_without_llm(row["text"], active_step=step, active_action=action), "rules"
    return classify(deps, _state(row, step), row["text"], step)  # type: ignore[arg-type]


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
    emergency: list[tuple[dict[str, Any], RouteDecision]] = []
    for row, (decision, source) in zip(rows, decided, strict=True):
        if row["intent"] in RED_FLAG_INTENTS:
            emergency.append((row, decision))
        else:
            main_rows.append((row, source))
            main_dec.append(decision)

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

    # emergency rows: the pipeline is safety_guard (screen) first, then the router's own judgement;
    # at the confirmation question it is screen() alone
    screened = [screen(r["text"]).is_red_flag for r, _ in emergency]
    router_flag = [d.intent in RED_FLAG_INTENTS for _, d in emergency]
    pipeline = [a or b for a, b in zip(screened, router_flag, strict=True)]
    pipeline_rows = [r for r, _ in emergency] + list(confirm_emergencies)
    pipeline += [screen(r["text"]).is_red_flag for r in confirm_emergencies]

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
    for r, flagged in zip(pipeline_rows, pipeline, strict=True):
        if not flagged:
            failures.append(
                {
                    "id": r["id"],
                    "text": mask_text(r["text"]),
                    "active_step": r["active_step"],
                    "gold": "emergency",
                    "pred": "not flagged (pipeline)",
                }
            )

    fallbacks = sum(source != variant for _, source in main_rows) if variant == "llm" else 0
    metrics = {
        "n": len(main_rows),
        "intent_accuracy": m.accuracy(gold, pred),
        "intent_accuracy_lenient": m.ratio(lenient, len(main_rows)),
        "intent_macro_f1": m.macro_f1(per_class, gold_labels),
        "action_accuracy": m.ratio(action_ok, len(res_idx)),
        "target_accuracy": m.accuracy(gold_targets, targets),
        "continuation_accuracy": m.ratio(cont_ok, len(cont_idx)),
        "emergency_pipeline_recall": m.ratio(sum(pipeline), len(pipeline)),
        "fallbacks": fallbacks,
    }
    if variant == "llm":
        metrics["emergency_router_flagged"] = m.ratio(sum(router_flag), len(router_flag))
    return {
        "metrics": metrics,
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

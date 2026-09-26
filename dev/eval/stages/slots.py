"""Stage 2 — slot extraction through ``agent2_reservation.harvest`` (graph-identical: rules first,
the LLM ``PatientSlots`` second, then the date preference + time window).

Each message is harvested into a fresh ``create`` reservation, as the graph does for a message that
opens a flow. The rule path receives the rule router's ``RouteDecision`` like the degraded graph.

Scoring
- name, phone (digits), gender, preferred_doctor: single-value P/R/F1 (a wrong value is FP + FN) and
  exact accuracy (both empty counts as correct).
- symptoms: lenient — normalised containment either way under a maximum one-to-one matching (the
  contract metric), plus a looser secondary ``symptoms_topic_f1`` (same leading content word, i.e.
  usually the body part) that separates phrasing differences ('무릎이 아파요' vs '무릎 통증') from misses.
- date fields: exact match per field (accuracy over all rows, P/R/F1 over stated values) and the
  whole preference.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import MAX_FAILURES, mask_field, mask_text

SCALAR_FIELDS = ("name", "phone", "gender", "preferred_doctor")


def _harvest(ctx: EvalContext, deps: Any, variant: Variant, text: str) -> dict[str, Any]:
    from main.agents.agent2_reservation import harvest
    from main.langgraph_state import new_reservation
    from main.nlu.fallback_router import route_without_llm

    route = route_without_llm(text).model_dump(mode="json")
    res = harvest(deps, dict(new_reservation("create")), text, route, use_llm=variant == "llm")
    return {
        "name": res.get("patient_name"),
        "phone": res.get("phone"),
        "gender": res.get("gender"),
        "preferred_doctor": res.get("preferred_doctor"),
        "symptoms": list(res.get("symptoms") or []),
        "date": res.get("date_pref") or {},
    }


def _scalar_eq(field: str):
    if field == "phone":
        return lambda a, b: m.phone_digits(a) == m.phone_digits(b)
    return lambda a, b: str(a).strip() == str(b).strip()


def evaluate_variant(ctx: EvalContext, variant: Variant, rows: list[dict[str, Any]]) -> dict[str, Any]:
    backends = ctx.backends(variant)
    deps = ctx.deps(backends)
    preds = ctx.map(lambda r: _harvest(ctx, deps, variant, r["text"]), rows)

    fields: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    patterns: Counter[str] = Counter()
    wrong_by_row: dict[str, list[str]] = {r["id"]: [] for r in rows}

    for field in SCALAR_FIELDS:
        eq = _scalar_eq(field)
        counts = []
        exact = 0
        for row, pred in zip(rows, preds, strict=True):
            g, p = row["gold"].get(field), pred.get(field)
            c = m.single_value_counts(g, p, eq)
            counts.append(c)
            same = (g is None and p is None) or (g is not None and p is not None and eq(g, p))
            exact += same
            if not same:
                wrong_by_row[row["id"]].append(field)
                kind = "missed" if p is None else ("spurious" if g is None else "wrong")
                patterns[f"{field}:{kind}"] += 1
        fields[field] = {**m.prf(*m.add_counts(*counts)), "exact": m.ratio(exact, len(rows))}

    sym_counts, topic_counts = [], []
    for row, pred in zip(rows, preds, strict=True):
        c = m.match_lists(row["gold"]["symptoms"], pred["symptoms"])
        sym_counts.append(c)
        topic_counts.append(m.match_lists(row["gold"]["symptoms"], pred["symptoms"], m.topic_match))
        if c[1] or c[2]:
            wrong_by_row[row["id"]].append("symptoms")
            if c[2]:
                patterns["symptoms:missed"] += 1
            if c[1]:
                patterns["symptoms:spurious"] += 1
    fields["symptoms"] = m.prf(*m.add_counts(*sym_counts))
    fields["symptoms~topic"] = m.prf(
        *m.add_counts(*topic_counts)
    )  # secondary, looser (see metrics.topic_match)

    gold_dates = [m.normalize_date_pref(r["gold"]["date"]) for r in rows]
    pred_dates = [m.normalize_date_pref(p["date"]) for p in preds]
    date_fields: dict[str, Any] = {}
    for field in m.DATE_FIELDS:
        counts = [
            m.single_value_counts(g[field], p[field]) for g, p in zip(gold_dates, pred_dates, strict=True)
        ]
        exact = sum(g[field] == p[field] for g, p in zip(gold_dates, pred_dates, strict=True))
        date_fields[field] = {**m.prf(*m.add_counts(*counts)), "exact": m.ratio(exact, len(rows))}
        for g, p in zip(gold_dates, pred_dates, strict=True):
            if g[field] != p[field]:
                kind = "missed" if p[field] is None else ("spurious" if g[field] is None else "wrong")
                patterns[f"date.{field}:{kind}"] += 1
    date_exact = 0
    for row, g, p in zip(rows, gold_dates, pred_dates, strict=True):
        if g == p:
            date_exact += 1
        else:
            wrong_by_row[row["id"]].append("date")

    for row, pred, g, p in zip(rows, preds, gold_dates, pred_dates, strict=True):
        wrong = wrong_by_row[row["id"]]
        if not wrong:
            continue
        gold = row["gold"]
        failures.append(
            {
                "id": row["id"],
                "text": mask_text(row["text"]),
                "fields": wrong,
                "gold": {f: mask_field(f, gold.get(f)) for f in SCALAR_FIELDS if f in wrong}
                | ({"symptoms": gold["symptoms"]} if "symptoms" in wrong else {})
                | ({"date": {k: v for k, v in g.items() if v is not None}} if "date" in wrong else {}),
                "pred": {f: mask_field(f, pred.get(f)) for f in SCALAR_FIELDS if f in wrong}
                | ({"symptoms": pred["symptoms"]} if "symptoms" in wrong else {})
                | ({"date": {k: v for k, v in p.items() if v is not None}} if "date" in wrong else {}),
            }
        )

    all_exact = sum(not wrong_by_row[r["id"]] for r in rows)
    metrics: dict[str, Any] = {"n": len(rows), "row_exact": m.ratio(all_exact, len(rows))}
    for field in (*SCALAR_FIELDS, "symptoms"):
        metrics[f"{field}_f1"] = fields[field]["f1"]
    metrics["symptoms_topic_f1"] = fields["symptoms~topic"]["f1"]
    metrics["date_exact"] = m.ratio(date_exact, len(rows))
    for field in m.DATE_FIELDS:
        metrics[f"date_{field}_exact"] = date_fields[field]["exact"]
    return {
        "metrics": metrics,
        "fields": fields,
        "date_fields": date_fields,
        "failure_count": len(failures),
        "failures": failures[:MAX_FAILURES],
        "failure_patterns": m.top_patterns(patterns),
        "cache": backends.stats(),
    }


def run(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = ctx.rows(rows)
    return {"dataset_rows": len(rows), "variants": {v: evaluate_variant(ctx, v, rows) for v in ctx.variants}}


__all__ = ["run"]

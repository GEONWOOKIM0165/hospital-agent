"""Stage 3 — doctor recommendation: ``DoctorRecommender`` with LLM + embedder vs rules only.

Inputs are passed exactly as the dataset names them (``symptoms``, ``text``, ``preferred_doctor``,
``department``, ``exclude_doc_ids``). Groundedness and availability are checked against the
repository's own records, independently of what the recommender says about itself:

- groundedness: every suggested ``doc_id`` exists, with the same name and department, and is
  available (contract: 100%).
- availability violations: suggestions of unavailable doctors (contract: 0).
- constraint violations: an excluded doctor suggested again, or a suggestion outside the requested
  ``department`` ("다른 의사" must stay inside the department).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import MAX_FAILURES, mask_text


def _recommend(recommender: Any, row: dict[str, Any]) -> dict[str, Any]:
    rec = recommender.recommend(
        list(row.get("symptoms") or []),
        text=row.get("text") or "",
        preferred_doctor=row.get("preferred_doctor"),
        department=row.get("department"),
        exclude_doc_ids=list(row.get("exclude_doc_ids") or []),
    )
    return rec.model_dump(mode="json")


def evaluate_variant(ctx: EvalContext, variant: Variant, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from main.services.recommender import DoctorRecommender

    backends = ctx.backends(variant)
    repo = ctx.repository()
    directory = {d.doc_id: d for d in repo.find_doctors()}
    recommender = DoctorRecommender(repo, llm=backends.llm, embedder=backends.embedder, top_k=3)
    recs = ctx.map(lambda r: _recommend(recommender, r), rows)

    top1 = any_dept = doc_hit = doc_top1 = doc_den = 0
    suggestions = grounded = unavailable = excluded = outside = empty = 0
    methods: Counter[str] = Counter()
    fallback_reasons: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    patterns: Counter[str] = Counter()

    for row, rec in zip(rows, recs, strict=True):
        doctors = rec.get("doctors") or []
        methods[rec.get("method") or "?"] += 1
        if rec.get("fallback_reason"):
            fallback_reasons[rec["fallback_reason"]] += 1
        acceptable = set(row["acceptable_departments"])
        depts = [d["department"] for d in doctors]
        ids = [d["doc_id"] for d in doctors]
        problems: list[str] = []

        if not doctors:
            empty += 1
            problems.append("no_doctors")
        if depts and depts[0] in acceptable:
            top1 += 1
        elif doctors:
            problems.append("top1_department")
        if any(d in acceptable for d in depts):
            any_dept += 1
        if row["acceptable_doc_ids"]:
            doc_den += 1
            good = set(row["acceptable_doc_ids"])
            if any(i in good for i in ids[:3]):
                doc_hit += 1
            elif doctors:
                problems.append("doctor_hit@3")
            if ids and ids[0] in good:
                doc_top1 += 1

        for d in doctors:
            suggestions += 1
            real = directory.get(d["doc_id"])
            if real is not None and not real.available:
                unavailable += 1
                problems.append("unavailable_doctor")
            if (
                real is not None
                and real.available
                and real.name == d["name"]
                and real.department == d["department"]
            ):
                grounded += 1
            elif real is None or real.name != d["name"] or real.department != d["department"]:
                problems.append("ungrounded")
            if d["doc_id"] in (row.get("exclude_doc_ids") or []):
                excluded += 1
                problems.append("excluded_suggested")
            if row.get("department") and d["department"] != row["department"]:
                outside += 1
                problems.append("outside_department")

        for p in dict.fromkeys(problems):
            patterns[p] += 1
        if problems:
            failures.append(
                {
                    "id": row["id"],
                    "symptoms": row.get("symptoms"),
                    "text": mask_text(row.get("text")),
                    "problems": list(dict.fromkeys(problems)),
                    "acceptable_departments": row["acceptable_departments"],
                    "acceptable_doc_ids": row["acceptable_doc_ids"],
                    "pred": [f"{d['doc_id']} {d['name']} ({d['department']})" for d in doctors],
                    "method": rec.get("method"),
                }
            )

    n = len(rows)
    metrics = {
        "n": n,
        "top1_department_accuracy": m.ratio(top1, n),
        "topk_department_hit": m.ratio(any_dept, n),
        "doctor_hit_at_3": m.ratio(doc_hit, doc_den),
        "doctor_top1_hit": m.ratio(doc_top1, doc_den),
        "groundedness": m.ratio(grounded, suggestions),
        "availability_violations": unavailable,
        "exclusion_violations": excluded,
        "department_constraint_violations": outside,
        "empty_recommendations": empty,
    }
    return {
        "metrics": metrics,
        "methods": m.counter_to_sorted(methods),
        "fallback_reasons": m.counter_to_sorted(fallback_reasons),
        "failure_count": len(failures),
        "failures": failures[:MAX_FAILURES],
        "failure_patterns": m.top_patterns(patterns),
        "cache": backends.stats(),
    }


def run(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = ctx.rows(rows)
    return {"dataset_rows": len(rows), "variants": {v: evaluate_variant(ctx, v, rows) for v in ctx.variants}}


__all__ = ["run"]

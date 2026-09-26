"""Markdown/JSON rendering of evaluation results (``dev/eval/reports/latest.md`` + ``.json``).

The JSON is canonical (sorted keys, no timestamps) so two replay runs produce byte-identical files.
All examples were masked when they were recorded (phones, patient names); this module only formats.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dev.eval.splits import SPLITS

STAGE_TITLES = {
    "routing": "1. 라우팅 — 매니저의 RouteDecision",
    "slots": "2. 슬롯 추출 — harvest (그래프와 동일)",
    "recommendation": "3. 의료진 추천 — DoctorRecommender",
    "safety": "4. 안전 선별 — screen() (+ LLM 라우터 경보 · 2차 검토)",
    "dialogs": "5. 다중 턴 대화 — ConversationService",
}
HEADLINE = {
    "routing": ("intent_accuracy", "intent_macro_f1", "action_accuracy", "target_accuracy"),
    "slots": ("row_exact", "name_f1", "phone_f1", "symptoms_f1", "date_exact"),
    "recommendation": (
        "top1_department_accuracy",
        "doctor_hit_at_3",
        "groundedness",
        "availability_violations",
    ),
    "safety": ("red_flag_recall", "level_accuracy", "false_positives", "false_negatives"),
    "dialogs": ("success_rate", "write_before_confirmation", "turns_to_book_mean"),
}
VARIANT_TITLES = {"rules": "규칙(rules)", "llm": "LLM"}
SPLIT_TITLES = {"main": "main 평가셋(개발용)"}  # every other split is blind (see ``split_title``)
GAP_FLAG = 0.10  # a main−blind gap above 10 percentage points is flagged in the generalisation table


def split_title(split: str) -> str:
    return SPLIT_TITLES.get(split, f"{split} 평가셋(블라인드)")


def _split_order(split: str) -> tuple[int, str]:
    return (SPLITS.index(split) if split in SPLITS else len(SPLITS), split)


def fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, dict) and "value" in value:
        v = value["value"]
        return f"{v:.3f} ({value['num']}/{value['den']})" if v is not None else f"– (0/{value['den']})"
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ⏎ ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def _variant_columns(body: dict[str, Any]) -> list[str]:
    return [v for v in ("rules", "llm") if v in (body.get("variants") or {})]


def _metrics_table(body: dict[str, Any], names: tuple[str, ...] | None = None) -> list[str]:
    variants = _variant_columns(body)
    keys: list[str] = []
    for v in variants:
        for k in body["variants"][v]["metrics"]:
            if k not in keys and (names is None or k in names):
                keys.append(k)
    rows = [[k, *(fmt(body["variants"][v]["metrics"].get(k)) for v in variants)] for k in keys]
    return _table(["지표", *(VARIANT_TITLES[v] for v in variants)], rows)


def _prf_table(per: dict[str, Any], first: str = "label") -> list[str]:
    rows = [
        [name, fmt(c["precision"]), fmt(c["recall"]), fmt(c["f1"]), c["tp"], c["fp"], c["fn"]]
        for name, c in per.items()
    ]
    return _table([first, "P", "R", "F1", "TP", "FP", "FN"], rows)


def _confusion(cm: dict[str, Any]) -> list[str]:
    labels = cm["labels"]
    rows = [[f"**{g}**", *cm["matrix"][i]] for i, g in enumerate(labels)]
    return _table(["정답 \\ 예측", *labels], rows)


def _example_cell(value: Any) -> Any:
    if value is None:
        return "–"  # like fmt(): never a Python "None" in the report
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _examples(items: list[dict[str, Any]], keys: tuple[str, ...]) -> list[str]:
    if not items:
        return ["(없음)"]
    rows = [[_example_cell(item.get(k)) for k in keys] for item in items]
    return _table(list(keys), rows)


def _alarm_review(vres: dict[str, Any]) -> list[str]:
    """One line on the router alarms (the LLM router said emergency/crisis, the screener did not) and
    what the manager's SafetyReview second opinion did with them."""
    review = vres.get("router_alarm_review")
    if not review:
        return []
    red, other = review["red_flag_rows"], review["other_rows"]
    return [
        f"라우터 경보(LLM 라우터만 응급·위기로 본 메시지) {red['alarms'] + other['alarms']}건 → 2차 검토: "
        f"실제 위험 행 확인 {red['confirmed']} · 기각 {red['vetoed']}(놓침), "
        f"그 외 행 확인 {other['confirmed']}(과잉 안내) · 기각 {other['vetoed']}",
        "",
    ]


def _patterns(body: dict[str, Any], variant: str) -> str:
    pats = body["variants"][variant].get("failure_patterns") or []
    if not pats:
        return "실패 패턴: 없음"
    return "실패 패턴: " + ", ".join(f"`{k}` ×{v}" for k, v in pats[:10])


def _rate(body: dict[str, Any] | None, variant: str, key: str) -> tuple[float | None, str]:
    """(comparable rate, cell text) of one headline metric. Ratios and scores (F1) compare as they
    are; integer counts (false positives, violations) as a share of the stage's rows, because the two
    splits have different sizes; means (``*_mean``, a turn count) are shown but not compared."""
    if body is None or variant not in (body.get("variants") or {}):
        return None, "–"
    metrics = body["variants"][variant]["metrics"]
    value = metrics.get(key)
    if isinstance(value, dict) and "value" in value:
        return value["value"], fmt(value)
    if isinstance(value, float) and not key.endswith("_mean"):
        return value, fmt(value)
    n = metrics.get("n")
    if isinstance(value, int) and not isinstance(value, bool) and isinstance(n, int) and n:
        return value / n, f"{value} ({value / n:.1%})"
    return None, fmt(value)


def _gap(main: float | None, holdout: float | None) -> str:
    if main is None or holdout is None:
        return "–"
    gap = round((main - holdout) * 100, 6)
    text = f"{gap:+.1f}pp"
    return f"⚠️ {text}" if abs(gap) > GAP_FLAG * 100 else text


def _source(results: dict[str, Any]) -> str:
    meta = results["meta"]
    limit = f" · --limit {meta['limit']}" if meta.get("limit") else ""
    return f"`{meta['mode']}`{limit} ({sum(meta.get('datasets', {}).values())}행)"


def generalization_section(
    results: dict[str, Any], compare: dict[str, Any] | Sequence[dict[str, Any]]
) -> list[str]:
    """Headline metrics of the main split next to every blind split's (``compare``: one results dict or
    several), per variant, each with its gap in percentage points (main − blind; ⚠️ above
    ``GAP_FLAG``). Blind splits appear in split order, so every report shows the same table."""
    by_split: dict[str, dict[str, Any]] = {}
    for r in (results, *([compare] if isinstance(compare, dict) else compare)):
        by_split.setdefault(r["meta"].get("split", "main"), r)
    main = by_split.get("main")
    blind = sorted((s for s in by_split if s != "main"), key=_split_order)
    if main is None or not blind:
        return []
    header = ["단계", "지표"]
    for v in ("rules", "llm"):
        header.append(f"main {VARIANT_TITLES[v]}")
        for s in blind:
            header += [f"{s} {VARIANT_TITLES[v]}", "격차" if len(blind) == 1 else f"격차({s})"]
    rows: list[list[Any]] = []
    flagged = 0
    for name, keys in HEADLINE.items():
        mb = main["stages"].get(name)
        bodies = [by_split[s]["stages"].get(name) for s in blind]
        if mb is None and all(b is None for b in bodies):
            continue
        for key in keys:
            row: list[Any] = [name, key]
            for v in ("rules", "llm"):
                mr, mt = _rate(mb, v, key)
                row.append(mt)
                for body in bodies:
                    hr, ht = _rate(body, v, key)
                    gap = _gap(mr, hr)
                    flagged += gap.startswith("⚠️")
                    row += [ht, gap]
            rows.append(row)
    sources = " · ".join(f"{s} {_source(by_split[s])}" for s in ("main", *blind))
    return [
        f"## 일반화 — main(개발용) vs {' · '.join(blind)}(블라인드)",
        "",
        f"{sources}. 격차 = main − {'/'.join(blind)}(%p), "
        f"건수 지표는 행 수 대비 비율로 비교해요. ⚠️ = 10%p 초과 {flagged}건.",
        "",
        *_table(header, rows),
        "",
    ]


def _stage_section(name: str, body: dict[str, Any]) -> list[str]:
    out = [f"## {STAGE_TITLES[name]}", ""]
    if body.get("skipped", {}).get("ids"):
        out += [f"제외 {len(body['skipped']['ids'])}행: {body['skipped']['reason']}.", ""]
    out += _metrics_table(body) + [""]
    for variant in _variant_columns(body):
        vres = body["variants"][variant]
        title = VARIANT_TITLES[variant]
        out += [f"### {title}", "", _patterns(body, variant), ""]
        if name == "routing":
            out += ["의도별 P/R/F1", ""] + _prf_table(vres["per_intent"], "intent") + [""]
            out += ["혼동 행렬(의도)", ""] + _confusion(vres["confusion"]) + [""]
            if "pipeline_confusion" in vres:
                out += ["응급(119)·위기(109) 파이프라인 — 어떤 안내가 나갔나", ""]
                out += _confusion(vres["pipeline_confusion"]) + [""]
            out += _alarm_review(vres)
            out += [f"주요 실패(흐름이 바뀌는 오류, 총 {vres['failure_count']}건)", ""]
            cols = ("id", "text", "active_step", "gold", "pred", "effective")
            out += _examples(vres["failures"], cols + (("router_alarm",) if variant == "llm" else ())) + [""]
        elif name == "slots":
            per = {**vres["fields"], **{f"date.{k}": v for k, v in vres["date_fields"].items()}}
            out += ["필드별 P/R/F1", ""] + _prf_table(per, "field") + [""]
            out += [f"주요 실패(총 {vres['failure_count']}건)", ""]
            out += _examples(vres["failures"], ("id", "text", "fields", "gold", "pred")) + [""]
        elif name == "recommendation":
            out += [f"방식: {vres['methods']} · fallback: {vres['fallback_reasons'] or '없음'}", ""]
            out += [f"주요 실패(총 {vres['failure_count']}건)", ""]
            out += _examples(
                vres["failures"],
                ("id", "symptoms", "problems", "acceptable_departments", "acceptable_doc_ids", "pred"),
            ) + [""]
        elif name == "safety":
            out += ["등급별 P/R/F1", ""] + _prf_table(vres["per_level"], "level") + [""]
            out += ["혼동 행렬(등급)", ""] + _confusion(vres["confusion"]) + [""]
            out += _alarm_review(vres)
            cols = ("id", "text", "gold", "pred") + (
                ("router_alarm", "safety_review") if variant == "llm" else ()
            )
            out += ["놓친 위험(정답보다 낮게 판정)", ""] + _examples(vres["false_negatives"], cols) + [""]
            out += ["과잉 판정(정답보다 높게 판정)", ""] + _examples(vres["false_positives"], cols) + [""]
        elif name == "dialogs":
            rows = [
                [
                    d["id"],
                    d["scenario"],
                    fmt(d["success"]),
                    d["turns_to_book"] or "–",
                    "; ".join(d["failed_checks"]) or "",
                ]
                for d in vres["dialogs"]
            ]
            out += _table(["id", "scenario", "성공", "예약 턴", "실패한 검사"], rows) + [""]
            out += ["검사별 통과율: " + ", ".join(f"`{k}` {fmt(v)}" for k, v in vres["checks"].items()), ""]
            for fail in vres["failures"][:6]:
                out += [f"<details><summary>{fail['id']} ({fail['scenario']}) 대화 기록</summary>", ""]
                out += _examples(
                    fail["trace"], ("turn", "text", "step", "kind", "pending", "writes", "response")
                )
                out += ["", "</details>", ""]
    return out


def render_markdown(
    results: dict[str, Any], compare: dict[str, Any] | Sequence[dict[str, Any]] | None = None
) -> str:
    """``compare``: the other splits' results (adds the generalisation table at the top)."""
    meta = results["meta"]
    split = meta.get("split", "main")
    lines = [
        "# 평가 리포트 — hospital-agent v2" + (f" · {split_title(split)}" if split != "main" else ""),
        "",
        f"- 모드: `{meta['mode']}` · 평가셋: `{split}` · 기준 시각 `{meta['reference_now']}` (FrozenClock) · "
        "저장소: 메모리(샘플 병원)",
    ]
    if split != "main":
        lines.append(
            "- ⚠️ **블라인드 평가셋** — 일반화 측정용이에요. 여기 실패 사례로 시스템을 고치지 말고, "
            "고칠 때는 main 평가셋에 새 문장을 추가하세요."
        )
    if meta.get("models"):
        mm = meta["models"]
        source = "실제 API 호출 + JSONL 캐시 기록" if meta["mode"] == "live" else "JSONL 캐시 재생"
        lines.append(
            f"- 모델: chat `{mm['chat']}`, router `{mm['router']}`, embedding `{mm['embed']}` ({source})"
        )
    lines.append("- 데이터셋 행 수: " + ", ".join(f"{k} {v}" for k, v in meta["datasets"].items()))
    if meta.get("cache"):
        c = meta["cache"]
        lines.append(
            f"- API 캐시: LLM hit {c['llm_hits']} / miss {c['llm_misses']}, 임베딩 hit {c['embed_hits']} / miss {c['embed_misses']}, API 오류 {c['api_errors']}"
        )
    if (
        meta["mode"] == "replay"
        and meta.get("cache")
        and (meta["cache"]["llm_misses"] or meta["cache"]["embed_misses"])
    ):
        lines.append(
            "- ⚠️ **replay 캐시 miss** — 해당 호출은 규칙 대체 경로로 계산됐어요. "
            "`python -m dev.eval --mode live`로 다시 기록하세요."
        )
    if meta.get("limit"):
        lines.append(f"- ⚠️ `--limit {meta['limit']}` 부분 실행")
    split_flag = f" --split {split}" if split != "main" else ""
    lines += [
        f"- 재현: `python -m dev.eval --mode replay --stage all{split_flag}` (오프라인·결정적), 회귀 검사: `--check`",
        "",
    ]
    if compare is not None:
        lines += generalization_section(results, compare)
    lines += ["## 요약", ""]
    rows = []
    for name, body in results["stages"].items():
        for key in HEADLINE[name]:
            vals = [
                fmt(body["variants"][v]["metrics"].get(key)) if v in body["variants"] else "–"
                for v in ("rules", "llm")
            ]
            rows.append([name, key, *vals])
    lines += _table(["단계", "지표", VARIANT_TITLES["rules"], VARIANT_TITLES["llm"]], rows) + [""]
    for name, body in results["stages"].items():
        lines += _stage_section(name, body)
    return "\n".join(lines).rstrip() + "\n"


def dumps_json(results: dict[str, Any]) -> str:
    return json.dumps(results, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n"


def load_results(path: Path) -> dict[str, Any] | None:
    """A results JSON written by ``write_reports`` (``None`` if absent or not a results file)."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and "meta" in data and "stages" in data else None


def write_reports(
    results: dict[str, Any],
    md_path: Path,
    compare: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """``compare``: the other splits' results, for the generalisation table (see ``render_markdown``)."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = md_path.with_suffix(".json")
    with md_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_markdown(results, compare))
    with json_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_json(results))
    return md_path, json_path


__all__ = [
    "GAP_FLAG",
    "dumps_json",
    "fmt",
    "generalization_section",
    "load_results",
    "render_markdown",
    "split_title",
    "write_reports",
]

"""Markdown/JSON rendering of evaluation results (``dev/eval/reports/latest.md`` + ``.json``).

The JSON is canonical (sorted keys, no timestamps) so two replay runs produce byte-identical files.
All examples were masked when they were recorded (phones, patient names); this module only formats.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STAGE_TITLES = {
    "routing": "1. 라우팅 — 매니저의 RouteDecision",
    "slots": "2. 슬롯 추출 — harvest (그래프와 동일)",
    "recommendation": "3. 의료진 추천 — DoctorRecommender",
    "safety": "4. 안전 선별 — screen() (+ LLM 라우터 승격)",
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


def _patterns(body: dict[str, Any], variant: str) -> str:
    pats = body["variants"][variant].get("failure_patterns") or []
    if not pats:
        return "실패 패턴: 없음"
    return "실패 패턴: " + ", ".join(f"`{k}` ×{v}" for k, v in pats[:10])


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
            out += [f"주요 실패(흐름이 바뀌는 오류, 총 {vres['failure_count']}건)", ""]
            out += _examples(vres["failures"], ("id", "text", "active_step", "gold", "pred", "effective")) + [
                ""
            ]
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
            out += (
                ["놓친 위험(정답보다 낮게 판정)", ""]
                + _examples(vres["false_negatives"], ("id", "text", "gold", "pred"))
                + [""]
            )
            out += (
                ["과잉 판정(정답보다 높게 판정)", ""]
                + _examples(vres["false_positives"], ("id", "text", "gold", "pred"))
                + [""]
            )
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


def render_markdown(results: dict[str, Any]) -> str:
    meta = results["meta"]
    lines = [
        "# 평가 리포트 — hospital-agent v2",
        "",
        f"- 모드: `{meta['mode']}` · 기준 시각 `{meta['reference_now']}` (FrozenClock) · 저장소: 메모리(샘플 병원)",
    ]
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
    lines += [
        "- 재현: `python -m dev.eval --mode replay --stage all` (오프라인·결정적), 회귀 검사: `--check`",
        "",
        "## 요약",
        "",
    ]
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


def write_reports(results: dict[str, Any], md_path: Path) -> tuple[Path, Path]:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = md_path.with_suffix(".json")
    with md_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_markdown(results))
    with json_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_json(results))
    return md_path, json_path


__all__ = ["dumps_json", "fmt", "render_markdown", "write_reports"]

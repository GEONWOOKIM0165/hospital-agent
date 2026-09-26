"""Dataset splits: the blind holdout loads from its own folder, records into its own cache, never updates
the baseline (``--check`` applies the gates only), and the two reports carry a generalisation table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dev.eval import splits
from dev.eval.datasets import DATASET_DIR, DATASETS, HOLDOUT_DIR, dataset_path, load, split_dir
from dev.eval.harness import CACHE_DIR, build_context, cache_dir_for
from dev.eval.report import GAP_FLAG, generalization_section
from dev.eval.runner import main
from dev.eval.stages.common import patient_names
from dev.eval.store import JsonlCacheStore


def test_splits_resolve_to_their_own_folders():
    assert split_dir("main") == DATASET_DIR and split_dir("holdout") == HOLDOUT_DIR
    for name in DATASETS:
        assert dataset_path(name, "holdout").parent == HOLDOUT_DIR
        assert dataset_path(name).parent == DATASET_DIR
    with pytest.raises(ValueError, match="unknown split"):
        split_dir("train")


def test_holdout_rows_are_the_blind_ones():
    for name in DATASETS:
        ids = [row["id"] for row in load(name, "holdout")]
        assert ids and all(i.startswith("ho-") for i in ids)
        assert not set(ids) & {row["id"] for row in load(name)}


def test_each_split_records_into_its_own_cache_directory(tmp_path):
    assert cache_dir_for("main") == CACHE_DIR
    assert cache_dir_for("holdout") == CACHE_DIR / "holdout"
    assert build_context("replay", split="holdout").store.directory == CACHE_DIR / "holdout"  # type: ignore[union-attr]
    # the main store never sees (so can never prune) the entries of a split kept in a subfolder
    JsonlCacheStore(tmp_path / "holdout").put("llm", "k-holdout", {"a": 1})
    JsonlCacheStore(tmp_path).put("llm", "k-main", {"a": 2})
    main_store = JsonlCacheStore(tmp_path)
    assert main_store.get("llm", "k-holdout") is None and main_store.get("llm", "k-main") == {"a": 2}
    assert main_store.prune_unused() == {}
    main_store.flush()
    assert JsonlCacheStore(tmp_path / "holdout").get("llm", "k-holdout") == {"a": 1}


def test_holdout_names_are_masked_in_reports():
    names = set(patient_names())
    holdout_names = {row["gold"]["name"] for row in load("slots", "holdout") if row["gold"].get("name")}
    assert holdout_names and {n for n in holdout_names if len(n) >= 2} <= names


def test_holdout_never_updates_the_baseline(tmp_path):
    baseline = tmp_path / "baseline.json"
    args = ["--mode", "rules", "--split", "holdout", "--stage", "recommendation", "--no-report"]
    assert main([*args, "--baseline", str(baseline), "--update-baseline"]) == 3
    assert not baseline.exists()


def _baseline(tmp_path: Path, metrics: dict[str, Any], gates: dict[str, Any]) -> Path:
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"tolerance": 0.0, "gates": gates, "metrics": metrics}), encoding="utf-8")
    return path


def test_holdout_check_applies_the_gates_but_not_the_main_values(tmp_path, capsys):
    unreachable = {"recommendation.rules.top1_department_accuracy": {"value": 1.01, "direction": "higher"}}
    base = ["--mode", "rules", "--stage", "recommendation", "--no-report", "--check", "--baseline"]
    lenient = _baseline(tmp_path, unreachable, {"recommendation.*.groundedness": {"min": 0.0}})
    assert main([*base, str(lenient)]) == 1  # main split: compared with the recorded value
    assert main([*base, str(lenient), "--split", "holdout"]) == 0  # holdout: gates only
    strict = _baseline(tmp_path, {}, {"recommendation.*.top1_department_accuracy": {"min": 1.01}})
    capsys.readouterr()
    assert main([*base, str(strict), "--split", "holdout"]) == 1
    assert "(gate)" in capsys.readouterr().err


def test_holdout_report_is_marked_blind_and_reports_carry_the_generalisation_table(tmp_path):
    common = ["--mode", "rules", "--stage", "recommendation"]
    assert main([*common, "--split", "holdout", "--report", str(tmp_path / "holdout.md")]) == 0
    holdout_md = (tmp_path / "holdout.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "holdout.json").read_text(encoding="utf-8"))
    assert data["meta"]["split"] == "holdout" and "블라인드" in holdout_md
    assert "## 일반화" not in holdout_md  # no main results next to it yet

    assert main([*common, "--report", str(tmp_path / "latest.md")]) == 0
    latest_md = (tmp_path / "latest.md").read_text(encoding="utf-8")
    assert "## 일반화" in latest_md and latest_md.index("## 일반화") < latest_md.index("## 요약")
    assert "블라인드 평가셋" not in latest_md  # the banner belongs to the holdout report only
    # a custom report folder without a counterpart gets no table
    assert main([*common, "--report", str(tmp_path / "other" / "latest.md")]) == 0
    assert "## 일반화" not in (tmp_path / "other" / "latest.md").read_text(encoding="utf-8")


def _results(split: str, metrics: dict[str, Any], n: int = 100) -> dict[str, Any]:
    return {
        "meta": {"mode": "replay", "split": split, "reference_now": "x", "datasets": {"safety": n}},
        "stages": {
            "safety": {"dataset_rows": n, "variants": {"rules": {"metrics": {"n": n, **metrics}}}},
        },
    }


def _row(lines: list[str], metric: str) -> list[str]:
    row = next(line for line in lines if line.startswith(f"| safety | {metric} |"))
    return [c.strip() for c in row.strip("|").split("|")]


def test_generalisation_gaps_are_percentage_points_and_flag_above_ten():
    recall = lambda num, den: {"value": num / den, "num": num, "den": den}  # noqa: E731
    main_res = _results("main", {"red_flag_recall": recall(50, 50), "level_accuracy": recall(90, 100)})
    hold_res = _results(
        "holdout",
        {"red_flag_recall": recall(44, 50), "level_accuracy": recall(81, 100), "false_negatives": 12},
        n=120,
    )
    main_res["stages"]["safety"]["variants"]["rules"]["metrics"]["false_negatives"] = 0
    lines = generalization_section(main_res, hold_res)
    assert lines == generalization_section(hold_res, main_res)  # same table in both reports
    assert _row(lines, "red_flag_recall")[4] == "⚠️ +12.0pp"  # 100% vs 88%
    assert _row(lines, "level_accuracy")[4] == "+9.0pp"  # not above 10pp
    assert _row(lines, "false_negatives")[2:5] == ["0 (0.0%)", "12 (10.0%)", "-10.0pp"]  # share of rows, = 10
    assert _row(lines, "red_flag_recall")[5:] == ["–", "–", "–"]  # no llm variant in either run
    assert GAP_FLAG == 0.10


def test_generalisation_compares_scores_but_not_means():
    main_res = _results("main", {"level_macro_f1": 0.9})
    hold_res = _results("holdout", {"level_macro_f1": 0.7})
    main_res["stages"]["dialogs"] = {
        "dataset_rows": 3,
        "variants": {"rules": {"metrics": {"n": 3, "turns_to_book_mean": 6.0, "success_rate": 1.0}}},
    }
    hold_res["stages"]["dialogs"] = {
        "dataset_rows": 3,
        "variants": {"rules": {"metrics": {"n": 3, "turns_to_book_mean": 4.0, "success_rate": 0.5}}},
    }
    lines = generalization_section(main_res, hold_res)
    turns = next(line for line in lines if "turns_to_book_mean" in line)
    assert turns.split("|")[5].strip() == "–"
    success = next(line for line in lines if "success_rate" in line)
    assert "⚠️ +50.0pp" in success


def test_two_runs_of_one_split_have_nothing_to_compare():
    assert generalization_section(_results("main", {}), _results("main", {})) == []


# --------------------------------------------------------------------------------------------------
# every blind split (holdout, holdout2, …) behaves like the holdout: own folder, cache, report; gates only
# --------------------------------------------------------------------------------------------------
def test_holdout2_is_a_blind_split_with_its_own_folder_cache_and_report():
    from dev.eval.runner import REPORT_DIR, default_report, parse_args

    assert splits.BLIND_SPLITS == ("holdout", "holdout2") and splits.SPLITS[0] == "main"
    assert splits.split_dir("main") == DATASET_DIR and splits.split_dir("holdout") == HOLDOUT_DIR
    assert splits.split_dir("holdout2") == DATASET_DIR / "holdout2"
    for name in DATASETS:
        assert splits.dataset_path(name, "holdout2") == DATASET_DIR / "holdout2" / f"{name}.jsonl"
    assert cache_dir_for("holdout2") == CACHE_DIR / "holdout2"
    assert build_context("replay", split="holdout2").store.directory == CACHE_DIR / "holdout2"  # type: ignore[union-attr]
    assert default_report("main") == REPORT_DIR / "latest.md"
    assert default_report("holdout2") == REPORT_DIR / "holdout2.md"
    assert parse_args(["--split", "holdout2"]).split == "holdout2"
    with pytest.raises(SystemExit) as exc:
        parse_args(["--split", "holdout3"])
    assert exc.value.code == 3
    with pytest.raises(ValueError, match="unknown split"):
        splits.split_dir("holdout3")


@pytest.mark.parametrize("split", ["main", "holdout"])
def test_split_registry_parses_like_the_dataset_loader(split):
    for name in DATASETS:
        assert splits.load(name, split) == load(name, split)


def test_split_rows_are_disjoint_across_splits():
    for name in DATASETS:
        ids = {split: [row["id"] for row in splits.load(name, split)] for split in splits.SPLITS}
        for split, own in ids.items():
            assert own and len(own) == len(set(own)), (name, split)
            others = {i for s, rows in ids.items() if s != split for i in rows}
            assert not set(own) & others, (name, split)


@pytest.mark.parametrize("split", splits.BLIND_SPLITS)
def test_blind_split_names_are_masked_in_reports(split):
    blind = {row["gold"]["name"] for row in splits.load("slots", split) if row["gold"].get("name")}
    assert blind and {n for n in blind if len(n) >= 2} <= set(patient_names())


@pytest.mark.parametrize("split", splits.BLIND_SPLITS)
def test_blind_splits_never_update_the_baseline(tmp_path, split):
    baseline = tmp_path / "baseline.json"
    args = ["--mode", "rules", "--split", split, "--stage", "recommendation", "--no-report"]
    assert main([*args, "--baseline", str(baseline), "--update-baseline"]) == 3
    assert not baseline.exists()


@pytest.mark.parametrize("split", splits.BLIND_SPLITS)
def test_blind_check_applies_the_gates_but_not_the_main_values(tmp_path, split, capsys):
    unreachable = {"recommendation.rules.top1_department_accuracy": {"value": 1.01, "direction": "higher"}}
    base = ["--mode", "rules", "--stage", "recommendation", "--no-report", "--check", "--baseline"]
    lenient = _baseline(tmp_path, unreachable, {"recommendation.*.groundedness": {"min": 0.0}})
    assert main([*base, str(lenient), "--split", split]) == 0
    strict = _baseline(tmp_path, {}, {"recommendation.*.top1_department_accuracy": {"min": 1.01}})
    capsys.readouterr()
    assert main([*base, str(strict), "--split", split]) == 1
    assert "(gate)" in capsys.readouterr().err


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip("|").split("|")]


def test_holdout2_report_carries_the_three_way_generalisation_table(tmp_path):
    from dev.eval.runner import counterpart_results

    common = ["--mode", "rules", "--stage", "recommendation"]
    for split, stem in (("main", "latest"), ("holdout", "holdout"), ("holdout2", "holdout2")):
        assert main([*common, "--split", split, "--report", str(tmp_path / f"{stem}.md")]) == 0
    md = (tmp_path / "holdout2.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "holdout2.json").read_text(encoding="utf-8"))
    assert data["meta"]["split"] == "holdout2" and "holdout2 평가셋(블라인드)" in md
    assert "블라인드 평가셋" in md  # the do-not-tune banner
    assert "## 일반화 — main(개발용) vs holdout · holdout2(블라인드)" in md
    assert md.index("## 일반화") < md.index("## 요약")
    header = _cells(next(line for line in md.splitlines() if line.startswith("| 단계 | 지표 |")))
    assert header[2:7] == [
        "main 규칙(rules)",
        "holdout 규칙(rules)",
        "격차(holdout)",
        "holdout2 규칙(rules)",
        "격차(holdout2)",
    ]
    order = [r["meta"]["split"] for r in counterpart_results("holdout2", tmp_path / "holdout2.md")]
    assert order == ["main", "holdout"]
    assert counterpart_results("holdout2", tmp_path / "elsewhere" / "holdout2.md") == []


def test_three_way_generalisation_gaps_are_each_against_main():
    recall = lambda num, den: {"value": num / den, "num": num, "den": den}  # noqa: E731
    m = _results("main", {"red_flag_recall": recall(50, 50)})
    h = _results("holdout", {"red_flag_recall": recall(48, 50)})
    h2 = _results("holdout2", {"red_flag_recall": recall(40, 50)})
    lines = generalization_section(h2, [m, h])
    assert lines == generalization_section(m, [h2, h]) == generalization_section(h, [h2, m])
    assert _row(lines, "red_flag_recall")[2:7] == [
        "1.000 (50/50)",
        "0.960 (48/50)",
        "+4.0pp",
        "0.800 (40/50)",
        "⚠️ +20.0pp",
    ]
    assert "⚠️ = 10%p 초과 1건" in "\n".join(lines)
    assert generalization_section(h, [h2]) == []  # no main split: nothing to measure a gap against

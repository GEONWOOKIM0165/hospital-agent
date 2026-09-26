"""Regression check: directions, tolerance, gates, stages that did not run, baseline regeneration."""

from __future__ import annotations

from dev.eval import baseline as bl
from dev.eval.metrics import ratio


def _results(**stage_metrics):
    stages = {}
    for key, metrics in stage_metrics.items():
        stage, variant = key.split("__")
        stages.setdefault(stage, {"variants": {}})["variants"][variant] = {"metrics": metrics}
    return {"meta": {"reference_now": "2025-09-30T10:00:00+09:00"}, "stages": stages}


def test_flatten_skips_informational_and_undefined():
    r = _results(
        routing__llm={
            "n": 10,
            "intent_accuracy": ratio(9, 10),
            "action_accuracy": ratio(0, 0),
            "fallbacks": 2,
        }
    )
    assert bl.flatten(r) == {"routing.llm.intent_accuracy": 0.9, "routing.llm.fallbacks": 2.0}


def test_direction():
    assert bl.direction("safety.rules.false_positives") == "lower"
    assert bl.direction("dialogs.llm.write_before_confirmation") == "lower"
    assert bl.direction("routing.rules.intent_accuracy") == "higher"


def test_check_flags_regressions_in_both_directions_only():
    base = bl.build_baseline(_results(safety__rules={"level_accuracy": ratio(8, 10), "false_positives": 2}))
    same = _results(safety__rules={"level_accuracy": ratio(8, 10), "false_positives": 2})
    better = _results(safety__rules={"level_accuracy": ratio(9, 10), "false_positives": 1})
    worse = _results(safety__rules={"level_accuracy": ratio(7, 10), "false_positives": 3})
    assert bl.check(same, {**base, "gates": {}}) == []
    assert bl.check(better, {**base, "gates": {}}) == []
    problems = bl.check(worse, {**base, "gates": {}})
    assert len(problems) == 2 and all("regression" in p for p in problems)


def test_tolerance():
    base = {**bl.build_baseline(_results(routing__rules={"intent_accuracy": ratio(90, 100)})), "gates": {}}
    slightly = _results(routing__rules={"intent_accuracy": ratio(89, 100)})
    assert bl.check(slightly, base)
    assert bl.check(slightly, {**base, "tolerance": 0.02}) == []


def test_gates_fail_even_when_the_baseline_was_equally_bad():
    r = _results(
        safety__rules={"red_flag_recall": ratio(61, 67)},
        recommendation__llm={"groundedness": ratio(10, 10), "availability_violations": 1},
    )
    base = bl.build_baseline(r)  # records the bad values as the reference
    problems = bl.check(r, base)
    assert any("safety.rules.red_flag_recall" in p and "gate" in p for p in problems)
    assert any("availability_violations" in p and "gate" in p for p in problems)
    assert not any("groundedness" in p for p in problems)


def test_an_explicit_empty_gates_section_means_no_gates_and_survives_regeneration():
    r = _results(safety__rules={"red_flag_recall": ratio(61, 67)})
    assert bl.build_baseline(r)["gates"] == bl.DEFAULT_GATES  # no previous baseline: defaults
    kept = bl.build_baseline(r, {"gates": {}, "metrics": {}})
    assert kept["gates"] == {}
    assert bl.check(r, kept) == []  # not silently replaced by DEFAULT_GATES


def test_a_gate_that_matches_nothing_in_a_stage_that_ran_fails():
    """A renamed metric, or groundedness with no suggestion to measure, must not pass silently."""
    gates = {"recommendation.*.groundedness": {"min": 1.0}, "dialogs.*.write_before_confirmation": {"max": 0}}
    no_suggestions = _results(recommendation__rules={"groundedness": ratio(0, 0), "empty_recommendations": 5})
    problems = bl.check(no_suggestions, {"metrics": {}, "gates": gates})
    assert problems == ["recommendation.*.groundedness: gate matched no metric of a stage that ran (gate)"]
    measured = _results(recommendation__rules={"groundedness": ratio(3, 3)})
    assert bl.check(measured, {"metrics": {}, "gates": gates}) == []  # dialogs did not run: skipped


def test_stages_that_did_not_run_are_skipped_but_missing_metrics_are_not():
    base = {
        **bl.build_baseline(
            _results(
                routing__rules={"intent_accuracy": ratio(9, 10)},
                routing__llm={"intent_accuracy": ratio(9, 10)},
                slots__rules={"row_exact": ratio(1, 2)},
            )
        ),
        "gates": {},
    }
    only_routing_rules = _results(routing__rules={"intent_accuracy": ratio(9, 10)})
    assert bl.check(only_routing_rules, base) == []  # llm variant and slots stage did not run
    renamed = _results(routing__rules={"intent_acc": ratio(9, 10)})
    assert any("missing" in p for p in bl.check(renamed, base))


def test_build_baseline_keeps_gates_tolerance_and_other_stages(tmp_path):
    previous = {
        "tolerance": 0.01,
        "gates": {"x.*.y": {"min": 1}},
        "metrics": {"slots.rules.row_exact": {"value": 0.5, "direction": "higher"}},
    }
    new = bl.build_baseline(_results(routing__rules={"intent_accuracy": ratio(1, 2)}), previous)
    assert new["tolerance"] == 0.01 and new["gates"] == {"x.*.y": {"min": 1}}
    assert set(new["metrics"]) == {"slots.rules.row_exact", "routing.rules.intent_accuracy"}
    path = tmp_path / "baseline.json"
    bl.write_baseline(path, new)
    assert bl.load_baseline(path) == new
    assert bl.load_baseline(tmp_path / "missing.json") is None

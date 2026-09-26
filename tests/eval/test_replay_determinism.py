"""Record a tiny cache with deterministic fakes, then replay it twice: identical JSON, zero misses,
and the replays never reach the inner client. A replay against an empty cache reports its misses."""

from __future__ import annotations

import copy
from typing import Any

from dev.eval.harness import build_context
from dev.eval.report import dumps_json
from dev.eval.runner import main, run_evaluation

ALL_STAGES = ("routing", "slots", "recommendation", "safety", "dialogs")


def _run(mode: str, cache_dir, llm, embedder, limit: int = 4, workers: int = 1) -> dict[str, Any]:
    ctx = build_context(
        mode, cache_dir=cache_dir, limit=limit, workers=workers, inner_llm=llm, inner_embedder=embedder
    )
    results = run_evaluation(ctx, ALL_STAGES)
    if mode == "live":
        ctx.store.flush()  # type: ignore[union-attr]
    return results


def _without_cache_counters(results: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(results)
    out["meta"].pop("cache", None)
    out["meta"]["mode"] = "*"
    for body in out["stages"].values():
        for vres in body["variants"].values():
            vres.pop("cache", None)
    return out


def test_record_then_replay_twice_is_identical_and_offline(tmp_path, fake_inner_llm, fake_inner_embedder):
    recorded = _run("live", tmp_path, fake_inner_llm, fake_inner_embedder)
    assert recorded["meta"]["cache"]["llm_misses"] > 0 and recorded["meta"]["cache"]["embed_misses"] > 0
    assert (tmp_path / "llm.jsonl").is_file() and (tmp_path / "embed.jsonl").is_file()
    calls = fake_inner_llm.calls

    first = _run("replay", tmp_path, fake_inner_llm, fake_inner_embedder)
    second = _run("replay", tmp_path, fake_inner_llm, fake_inner_embedder)

    assert fake_inner_llm.calls == calls  # replay never called the inner client
    assert first["meta"]["cache"]["llm_misses"] == 0
    assert first["meta"]["cache"]["embed_misses"] == 0
    assert dumps_json(first) == dumps_json(second)
    # the recording run computed exactly what the replays compute
    assert _without_cache_counters(recorded) == _without_cache_counters(first)
    assert set(first["stages"]) == set(ALL_STAGES)
    assert all(set(b["variants"]) == {"rules", "llm"} for b in first["stages"].values())


def test_parallel_recording_and_replay_match_the_sequential_ones(
    tmp_path, fake_inner_llm, fake_inner_embedder
):
    """Workers only change the speed: a parallel live run (shared single-flight locks, one repository
    per dialog) computes what sequential replays compute, and a parallel replay changes nothing."""
    recorded = _run("live", tmp_path, fake_inner_llm, fake_inner_embedder, limit=6, workers=4)
    sequential = _run("replay", tmp_path, fake_inner_llm, fake_inner_embedder, limit=6, workers=1)
    parallel = _run("replay", tmp_path, fake_inner_llm, fake_inner_embedder, limit=6, workers=4)
    assert sequential["meta"]["cache"]["llm_misses"] == 0
    assert dumps_json(sequential) == dumps_json(parallel)
    assert _without_cache_counters(recorded) == _without_cache_counters(sequential)


def test_recording_twice_does_not_churn_the_cache_files(tmp_path, fake_inner_llm, fake_inner_embedder):
    _run("live", tmp_path, fake_inner_llm, fake_inner_embedder, limit=2)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl")}
    _run("live", tmp_path, fake_inner_llm, fake_inner_embedder, limit=2)
    after = {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl")}
    assert before == after


def test_replay_on_empty_cache_reports_misses_and_exits_2(tmp_path, capsys):
    # routing: the LLM variant asks the manager's router for every row, so a miss does not depend on
    # which rows the rule layers happen to settle without the LLM (safety rows can all be settled).
    code = main(
        [
            "--mode",
            "replay",
            "--stage",
            "routing",
            "--limit",
            "2",
            "--cache-dir",
            str(tmp_path),
            "--no-report",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "replay cache miss" in captured.err
    assert not list(tmp_path.glob("*.jsonl"))  # replay never writes

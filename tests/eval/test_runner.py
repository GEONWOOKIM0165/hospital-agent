"""CLI end to end in rules mode: reports are deterministic and PII-free; --update-baseline / --check."""

from __future__ import annotations

import json
import os
import socket

import pytest

from dev.eval.runner import TRACING_ENV, main, no_network


def test_rules_reports_are_deterministic_and_masked(tmp_path, capsys):
    first, second = tmp_path / "a" / "latest.md", tmp_path / "b" / "latest.md"
    assert main(["--mode", "rules", "--limit", "6", "--report", str(first)]) == 0
    assert main(["--mode", "rules", "--limit", "6", "--report", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".json").read_bytes() == second.with_suffix(".json").read_bytes()
    text = first.read_text(encoding="utf-8") + first.with_suffix(".json").read_text(encoding="utf-8")
    assert "010-2345-6789" not in text and "010-1234-5678" not in text  # phones from the datasets
    assert "## 요약" in text and "혼동 행렬" in text
    data = json.loads(first.with_suffix(".json").read_text(encoding="utf-8"))
    assert list(data["stages"]) == ["dialogs", "recommendation", "routing", "safety", "slots"]  # sorted keys
    assert data["meta"]["mode"] == "rules" and "cache" not in data["meta"]
    assert "rules=" in capsys.readouterr().out


def test_update_baseline_then_check_passes_and_detects_regression(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    args = [
        "--mode",
        "rules",
        "--stage",
        "routing",
        "--no-report",
        "--baseline",
        str(baseline),
    ]
    assert main([*args, "--update-baseline"]) == 0
    data = json.loads(baseline.read_text(encoding="utf-8"))
    assert "routing.rules.intent_accuracy" in data["metrics"] and data["gates"]
    assert main([*args, "--check"]) == 0
    data["metrics"]["routing.rules.intent_accuracy"]["value"] = 1.01  # pretend it used to be better
    baseline.write_text(json.dumps(data), encoding="utf-8")
    assert main([*args, "--check"]) == 1
    assert "regression" in capsys.readouterr().err


def test_update_baseline_refuses_partial_runs(tmp_path):
    baseline = tmp_path / "baseline.json"
    args = [
        "--mode",
        "rules",
        "--stage",
        "safety",
        "--limit",
        "3",
        "--no-report",
        "--baseline",
        str(baseline),
    ]
    assert main([*args, "--update-baseline"]) == 3
    assert not baseline.exists()


def test_check_without_baseline_is_a_setup_error(tmp_path):
    assert (
        main(
            [
                "--mode",
                "rules",
                "--stage",
                "safety",
                "--limit",
                "2",
                "--no-report",
                "--check",
                "--baseline",
                str(tmp_path / "none.json"),
            ]
        )
        == 3
    )


def test_prune_requires_a_complete_run():
    assert main(["--mode", "replay", "--stage", "routing", "--prune", "--no-report"]) == 3


def test_limit_and_workers_must_be_positive():
    for bad in (["--limit", "-3"], ["--limit", "0"], ["--workers", "0"], ["--stage", "nope"], ["--bogus"]):
        with pytest.raises(SystemExit) as exc:
            main(["--mode", "rules", "--no-report", *bad])
        assert exc.value.code == 3  # usage error (2 is reserved for replay cache misses)


def test_offline_guard_blocks_sockets_and_tracing_then_restores(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    original = socket.socket.connect
    with no_network(True):
        assert all(os.environ[name] == "false" for name in TRACING_ENV)
        with socket.socket() as sock, pytest.raises(RuntimeError, match="network access is disabled"):
            sock.connect(("127.0.0.1", 9))
    assert socket.socket.connect is original
    assert os.environ["LANGSMITH_TRACING"] == "true" and "LANGCHAIN_TRACING_V2" not in os.environ
    with no_network(False):  # live: untouched
        assert os.environ["LANGSMITH_TRACING"] == "true"

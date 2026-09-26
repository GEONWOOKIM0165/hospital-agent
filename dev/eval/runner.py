"""CLI: ``python -m dev.eval [--stage ...] [--mode replay|live|rules] [--split main|holdout|holdout2] [--check]``.

``--split <blind>`` (``holdout``, ``holdout2``; see ``dev.eval.splits``) evaluates a blind set with its own
cache (``cache/<split>/``) and report (``reports/<split>.md``); the baseline is the main split's regression
reference, so a blind run can only be checked against the gates and never updates it.

Exit codes: 0 ok · 1 regression against ``baseline.json`` (``--check``) · 2 replay cache miss(es)
(the cache does not cover the current prompts: re-record with ``--mode live``) · 3 usage/setup error.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, NoReturn

from dev.eval import baseline as bl
from dev.eval.datasets import REFERENCE_NOW
from dev.eval.harness import EVAL_DIR, MODES, EvalContext, build_context, cache_dir_for
from dev.eval.report import load_results, write_reports
from dev.eval.splits import SPLITS, load
from dev.eval.stages import STAGES
from main.config import REPO_ROOT
from main.llm.port import LLMUnavailable

logger = logging.getLogger("dev.eval")

REPORT_DIR = EVAL_DIR / "reports"
REPORT_NAMES = {s: "latest" if s == "main" else s for s in SPLITS}  # report file stem per split
DEFAULT_REPORT = REPORT_DIR / "latest.md"
DEFAULT_BASELINE = EVAL_DIR / "baseline.json"


def default_report(split: str) -> Path:
    return REPORT_DIR / f"{REPORT_NAMES[split]}.md"


def counterpart_results(split: str, report: Path) -> list[dict[str, Any]]:
    """The other splits' results saved next to ``report`` (``latest.json``, ``holdout.json``,
    ``holdout2.json``…), in split order, for the generalisation table; empty when there are none (e.g. a
    custom report directory)."""
    found = (load_results(report.parent / f"{REPORT_NAMES[s]}.json") for s in SPLITS if s != split)
    return [r for r in found if r is not None]


# LangSmith/LangChain tracing switches: an offline run must not even try to upload traces (with a
# developer's tracing env on, every run would otherwise end in "Failed to batch ingest runs" noise).
TRACING_ENV = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")


@contextmanager
def no_network(enabled: bool) -> Iterator[None]:
    """rules/replay must be fully offline: any socket connect raises (same guard as the test suite)
    and tracing is switched off for the duration."""
    if not enabled:
        yield
        return
    original = socket.socket.connect
    saved_env = {name: os.environ.get(name) for name in TRACING_ENV}

    def _blocked(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("network access is disabled in rules/replay evaluation")

    socket.socket.connect = _blocked  # type: ignore[method-assign]
    os.environ.update(dict.fromkeys(TRACING_ENV, "false"))
    try:
        yield
    finally:
        socket.socket.connect = original  # type: ignore[method-assign]
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _cache_totals(stages: dict[str, Any]) -> dict[str, int]:
    totals = {"llm_hits": 0, "llm_misses": 0, "embed_hits": 0, "embed_misses": 0, "api_errors": 0}
    for body in stages.values():
        for vres in body["variants"].values():
            cache = vres.get("cache") or {}
            for kind in ("llm", "embed"):
                totals[f"{kind}_hits"] += (cache.get(kind) or {}).get("hits", 0)
                totals[f"{kind}_misses"] += (cache.get(kind) or {}).get("misses", 0)
            totals["api_errors"] += cache.get("api_errors", 0)
    return totals


def run_evaluation(ctx: EvalContext, stages: Sequence[str]) -> dict[str, Any]:
    """Run the stages in pipeline order; deterministic result (no timestamps, no timings)."""
    results: dict[str, Any] = {}
    sizes: dict[str, int] = {}
    for name in STAGES:
        if name not in stages:
            continue
        rows = load(name, ctx.split)  # each stage reads the dataset of the same name
        started = time.perf_counter()
        results[name] = STAGES[name](ctx, rows)
        sizes[name] = results[name]["dataset_rows"]
        logger.info("stage=%s rows=%d seconds=%.1f", name, sizes[name], time.perf_counter() - started)
    meta: dict[str, Any] = {
        "mode": ctx.mode,
        "split": ctx.split,
        "stages": list(results),
        "reference_now": REFERENCE_NOW,
        "datasets": sizes,
        "limit": ctx.limit,
    }
    if ctx.mode != "rules":
        s = ctx.settings
        meta["models"] = {"chat": s.chat_model, "router": s.router_model, "embed": s.embed_model}
        meta["cache"] = _cache_totals(results)
    return {"meta": meta, "stages": results}


def _summary(results: dict[str, Any]) -> str:
    from dev.eval.report import HEADLINE, fmt

    lines = []
    for name, body in results["stages"].items():
        for key in HEADLINE[name]:
            cells = [f"{v}={fmt(body['variants'][v]['metrics'].get(key))}" for v in body["variants"]]
            lines.append(f"  {name:<15} {key:<28} " + "  ".join(cells))
    return "\n".join(lines)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:  # "--limit -3" would silently drop the *last* rows (rows[:-3])
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text!r}")
    return value


class _ArgumentParser(argparse.ArgumentParser):
    """argparse exits 2 on a usage error, but 2 means "replay cache miss" here (re-record)."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(3, f"{self.prog}: error: {message}\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _ArgumentParser(prog="python -m dev.eval", description="hospital-agent 단계별 평가")
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--mode", choices=MODES, default="replay")
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="main",
        help="dataset split: main (development) or a blind one (holdout, holdout2: own cache and report)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare with baseline.json (blind splits: gates only); exit 1 on regression",
    )
    parser.add_argument(
        "--report", default=None, help="markdown path (+ .json); default reports/latest.md|<split>.md"
    )
    parser.add_argument("--no-report", action="store_true", help="do not write report files")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE.relative_to(REPO_ROOT)))
    parser.add_argument(
        "--update-baseline", action="store_true", help="write the current values to --baseline"
    )
    parser.add_argument("--cache-dir", default=None, help="default cache/ (main) or cache/<split>/")
    parser.add_argument(
        "--limit", type=_positive_int, default=None, help="first N rows per stage (smoke runs)"
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="after a complete live/replay run (all stages, no --limit), drop cache entries nothing used",
    )
    parser.add_argument(
        "--workers", type=_positive_int, default=None, help="parallel workers (default: 8 live, 1 otherwise)"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def cli(argv: Sequence[str] | None = None) -> int:
    """Process entry point: console/logging setup lives here so ``main()`` has no global side effects."""
    verbose = "-v" in (argv or sys.argv[1:]) or "--verbose" in (argv or sys.argv[1:])
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    if not verbose:
        logging.getLogger("dev.eval").setLevel(logging.INFO)
        logging.getLogger("main.deps").setLevel(logging.ERROR)  # "degraded mode" once per stage is noise here
    # Korean text and '—' on Windows: a redirected stream otherwise uses the ANSI code page (cp949
    # cannot encode '—'), and the error messages go to stderr.
    for stream in (sys.stdout, sys.stderr):
        with suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    return main(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if args.prune and (args.mode == "rules" or args.stage != "all" or args.limit):
        print("error: --prune needs --mode live|replay, --stage all and no --limit", file=sys.stderr)
        return 3
    if args.update_baseline and args.split != "main":
        print(
            "error: --update-baseline records the main split only (a blind split is never a tuning target)",
            file=sys.stderr,
        )
        return 3
    cache_dir = _resolve(args.cache_dir) if args.cache_dir else cache_dir_for(args.split)
    report = _resolve(args.report) if args.report else default_report(args.split)
    try:
        ctx = build_context(
            args.mode, cache_dir=cache_dir, workers=args.workers, limit=args.limit, split=args.split
        )
    except LLMUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    with no_network(args.mode != "live"):
        results = run_evaluation(ctx, stages)
    cache = results["meta"].get("cache") or {}
    misses = cache.get("llm_misses", 0) + cache.get("embed_misses", 0)
    store = ctx.store
    if args.prune and store is not None and not (args.mode == "replay" and misses):
        dropped = store.prune_unused()  # type: ignore[attr-defined]
        print(f"pruned unused cache entries: {dropped or 'none'}")
    if store is not None and (args.mode == "live" or args.prune):
        store.flush()  # type: ignore[attr-defined]

    if not args.no_report:
        md, js = write_reports(results, report, compare=counterpart_results(args.split, report))
        print(f"report: {md.relative_to(REPO_ROOT) if md.is_relative_to(REPO_ROOT) else md} (+ {js.name})")
    print(f"mode={args.mode} split={args.split} stages={','.join(stages)}")
    print(_summary(results))

    code = 0
    if args.mode == "replay" and misses:
        print(
            f"error: {misses} replay cache miss(es) — results above used the rule fallback for those calls; "
            "re-record with `python -m dev.eval --mode live`",
            file=sys.stderr,
        )
        code = 2
    if args.mode == "live" and cache.get("api_errors"):
        print(
            f"warning: {cache['api_errors']} API error(s) during the live run (not cached)", file=sys.stderr
        )

    baseline_path = _resolve(args.baseline)
    if args.update_baseline:
        if code or args.limit or cache.get("api_errors"):
            print(
                "error: refusing to update the baseline from a partial run (cache misses, API errors or --limit)",
                file=sys.stderr,
            )
            code = code or 3
        else:
            bl.write_baseline(baseline_path, bl.build_baseline(results, bl.load_baseline(baseline_path)))
            print(f"baseline updated: {baseline_path.name}")
    if args.check:
        reference = bl.load_baseline(baseline_path)
        if reference is None:
            print(f"error: no baseline at {baseline_path}", file=sys.stderr)
            return code or 3
        problems = bl.check(results, reference, compare_metrics=args.split == "main")
        if problems:
            print("check: FAILED", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            code = code or 1
        else:
            print("check: ok")
    return code


__all__ = ["cli", "counterpart_results", "default_report", "main", "run_evaluation"]

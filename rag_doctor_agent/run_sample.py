#!/usr/bin/env python3
"""Run the RAG doctor agent on one sample JSON and print the result (patient identifiers omitted).

    python -m rag_doctor_agent.run_sample rag_doctor_agent/tests/sample_knee_pain.json --rules-only
"""

from __future__ import annotations

if __package__ in (None, ""):  # executed as a file path: make the project root importable
    import sys
    from pathlib import Path

    _here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]  # avoid shadowing `main`
    sys.path.insert(0, str(_here.parent))

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from rag_doctor_agent.main.agent.graph import build_and_run_agent, build_default_agent  # noqa: E402
from rag_doctor_agent.main.agent.output_enforcer import public_dump  # noqa: E402

DEFAULT_SAMPLE = Path(__file__).resolve().parent / "tests" / "sample_back_pain.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 의료진 추천 에이전트 샘플 실행")
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_SAMPLE, help="입력 JSON 경로")
    parser.add_argument("--out", type=Path, default=None, help="결과 JSON 저장 경로 (선택)")
    parser.add_argument("--rules-only", action="store_true", help="LLM·임베딩 없이 규칙 + BM25 로만 실행")
    args = parser.parse_args(argv)

    with open(args.input, encoding="utf-8") as f:
        payload = json.load(f)
    agent = build_default_agent(use_llm=not args.rules_only, use_embeddings=not args.rules_only)
    result = build_and_run_agent(payload, agent=agent)
    patient = payload.get("patient_name") if isinstance(payload, dict) else None
    text = json.dumps(public_dump(result, patient_name=patient), ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=True)  # .env wins over the shell, as in the main application
    raise SystemExit(main())

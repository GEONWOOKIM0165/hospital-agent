#!/usr/bin/env python3
"""Edit the recommendation rules with a Korean sentence.

    python -m rag_doctor_agent.manager_cli "홍길동 선생님 예약 중단"
    python -m rag_doctor_agent.manager_cli "센터장 다음 교수 다음 전문의 순으로"
    python -m rag_doctor_agent.manager_cli "설정 초기화" --yes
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

from rag_doctor_agent.main.agent.llm import default_llm_from_env  # noqa: E402
from rag_doctor_agent.main.agent.rules import DEFAULT_RULES_PATH, AdminRules  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 의료진 추천 규칙 관리 (자연어 명령)")
    parser.add_argument("command", nargs="+", help="예: '홍길동 선생님 예약 중단'")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH, help="규칙 파일 경로")
    parser.add_argument("--yes", action="store_true", help="초기화처럼 확인이 필요한 명령을 실행")
    parser.add_argument("--llm", action="store_true", help="규칙으로 해석되지 않으면 LLM 으로 해석 (OPENAI_API_KEY 필요)")
    args = parser.parse_args(argv)

    llm = None
    if args.llm:
        llm = default_llm_from_env()
    rules = AdminRules(args.rules, llm=llm)
    result = rules.apply_admin_command(" ".join(args.command), confirm=args.yes)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.get("updated") else 1


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=True)
    raise SystemExit(main())

#!/usr/bin/env python3
"""Start LangGraph Studio (``langgraph dev``) for the ``medical_reservation`` graph.

    python run.py                 # http://127.0.0.1:8123, Studio opens in the browser
    python run.py --port 9000 --no-browser

The graph comes from ``langgraph.json`` → ``graph.py:graph``. ``.env`` is optional: without
``OPENAI_API_KEY`` the graph runs in the rule-based degraded mode. Extra arguments are passed
through to ``langgraph dev``.

No ``--allow-blocking``: importing ``graph.py`` only reads small local files once, while the
server loads graphs, and every node is a synchronous function that the LangGraph server runs
in a worker thread — nothing blocks its event loop.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
DEFAULT_PORT = 8123
# Exactly the lock (it includes the studio extra, langgraph-cli[inmem]==0.4.2), then the project
# without re-resolving. A bare `pip install -e ".[studio]"` would pull post-cutoff releases.
# One command per line: Windows PowerShell 5.1 has no `&&`.
INSTALL_COMMANDS = (
    "uv pip install -r requirements.lock.txt",
    "uv pip install -e . --no-deps",
)
INSTALL_HINT = "\n".join(f"   {command}" for command in INSTALL_COMMANDS)


def find_langgraph_cli() -> str | None:
    """The ``langgraph`` executable next to this interpreter (active venv) first, then PATH."""
    scripts = Path(sys.executable).parent
    for name in ("langgraph.exe", "langgraph"):
        candidate = scripts / name
        if candidate.is_file():
            return str(candidate)
    return shutil.which("langgraph")


def build_env(root: Path = ROOT) -> dict[str, str]:
    """Process environment plus ``.env`` (which wins, as in ``main.config.get_settings``)."""
    env = dict(os.environ)
    env_file = root / ".env"
    if env_file.is_file():
        env.update({k: v for k, v in dotenv_values(env_file).items() if k and v is not None})
    return env


def build_command(cli: str, port: int, extra: list[str]) -> list[str]:
    return [cli, "dev", "--port", str(port), *extra]


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="LangGraph Studio 실행 (langgraph dev)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"포트 (기본 {DEFAULT_PORT})")
    return parser.parse_known_args(argv)


def _tolerant_stdout() -> None:
    """Korean status lines must not crash on a console/pipe whose code page lacks Hangul (e.g. cp1252)."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(argv)
    _tolerant_stdout()
    print("Medical Reservation Agent - LangGraph Studio")
    print("=" * 60)
    print(f"작업 디렉터리: {ROOT}")
    print("Config: langgraph.json  |  Graph: medical_reservation (graph.py:graph)")
    if not (ROOT / ".env").is_file():
        print(".env 파일이 없어요. OPENAI_API_KEY 없이 규칙 기반(degraded) 모드로 실행됩니다.")
        print("   LLM 모드를 쓰려면 .env.example 을 복사해 .env 를 만들고 키를 채워 주세요.")
    print("=" * 60)

    cli = find_langgraph_cli()
    if cli is None:
        print("langgraph CLI를 찾을 수 없어요. 다음 명령으로 설치해 주세요:")
        print(INSTALL_HINT)
        return 1

    command = build_command(cli, args.port, extra)
    print(f"LangGraph Studio 시작: http://127.0.0.1:{args.port}  (종료: Ctrl+C)")
    try:
        subprocess.run(command, check=True, env=build_env(), cwd=ROOT)
    except FileNotFoundError:
        print("langgraph CLI를 실행할 수 없어요. 다음 명령으로 설치해 주세요:")
        print(INSTALL_HINT)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"LangGraph Studio가 오류로 종료됐어요 (exit code {exc.returncode}).")
        print("   .env 설정을 확인하고, 의존성은 다음 명령으로 다시 설치해 주세요:")
        print(INSTALL_HINT)
        return exc.returncode or 1
    except KeyboardInterrupt:
        print("\nLangGraph Studio를 중지했어요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""바른마디병원 AI 예약 어시스턴트 — terminal chat.

Uses the same ``ConversationService`` as the API server, so a conversation behaves exactly
like it does over HTTP (confirmation via interrupt/resume included).

    python chat_interface.py                      # interactive
    python chat_interface.py --offline            # no API keys / network: rules + sample hospital
    python chat_interface.py --once "예약하고 싶어요"   # one message, print the answer, exit
    python chat_interface.py --session my-demo    # continue a session (with CHECKPOINTER=sqlite:...)

Slash commands: /help /status /history /clear /save [path] /load <path> /quit /exit.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import sys
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from main.config import Settings, get_settings
from main.infra.logging import setup_logging
from main.infra.privacy import redact
from main.nlu.normalizers import name_candidates
from main.safety.messages import DISCLAIMER
from main.server.schemas import SESSION_ID_PATTERN
from main.services.conversation import ChatTurn, ConversationService

logger = logging.getLogger("chat_interface")

BANNER_TITLE = "🏥 바른마디병원 AI 예약 어시스턴트"
USER_PROMPT = "사용자: "
BOT_LABEL = "어시스턴트:"
GOODBYE = "바른마디병원 AI 어시스턴트를 이용해 주셔서 감사합니다."
RULE = "=" * 72

TRANSCRIPT_FORMAT: Final = "hospital-agent/transcript"
MAX_TRANSCRIPT_BYTES = 5 * 1024 * 1024
_SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)
# "/word args" is a command (a bare "/" too); anything else starting with "/" ("/2번") is a message.
_COMMAND_RE = re.compile(r"^/([A-Za-z]+)(?:\s+(.*))?$", re.DOTALL)
# C0/C1 control characters except tab and newline: a loaded file must not drive the terminal.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# LangSmith reads TRACING_V2 before TRACING, under both the LANGSMITH_ and LANGCHAIN_ prefixes.
_TRACING_ENV_VARS = ("LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING")

HELP_TEXT = """\
[사용 방법]
  그냥 문장으로 말씀하시면 돼요. 예)
    - 예약하고 싶어요
    - 홍길동 010-1234-5678, 무릎이 아파요
    - 목요일 오후 3시 이후로요 / 2번 / 예
    - 허리가 아프고 다리가 저려요. 어느 과로 가야 하나요?
    - 예약 확인해 주세요 / 예약 취소해 주세요
    - 진료시간 알려주세요 / 월요일에 쉬나요?

[명령어]
  /help           이 도움말
  /status         현재 세션 상태 (개인정보는 가려서 표시)
  /history        대화 기록 보기
  /clear          대화를 지우고 새 세션 시작
  /save [경로]    대화 기록을 JSON으로 저장 (전화번호·이름은 가려서 저장)
  /load <경로>    저장한 대화 기록을 화면에 표시 (현재 대화에는 영향 없음)
  /quit, /exit    종료"""


# --------------------------------------------------------------------------------------
# Saved transcript format
# --------------------------------------------------------------------------------------
class TranscriptMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class Transcript(BaseModel):
    """What ``/save`` writes and ``/load`` accepts (validated strictly; only ever displayed)."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["hospital-agent/transcript"] = TRANSCRIPT_FORMAT
    version: Literal[1] = 1
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    saved_at: str
    mode: Literal["llm", "degraded"]
    redacted: bool = True
    messages: list[TranscriptMessage]
    reservation: dict[str, Any] = Field(default_factory=dict)  # masked progress snapshot


def new_session_id() -> str:
    return uuid.uuid4().hex


def parse_command(text: str) -> tuple[str, str] | None:
    """``("save", "out.json")`` for ``/save out.json``; ``None`` when the text is a normal message."""
    if text == "/":
        return "", ""
    match = _COMMAND_RE.match(text)
    if match is None:
        return None
    return match.group(1).lower(), (match.group(2) or "").strip()


def _clean_path_arg(arg: str) -> str:
    # Paths are taken verbatim (Windows backslashes must survive); only surrounding quotes go.
    return arg.strip().strip('"').strip("'")


def _printable(text: str) -> str:
    """Drop terminal control characters (ESC sequences …) from file content before displaying it."""
    return _CONTROL_CHARS_RE.sub("", text)


# --------------------------------------------------------------------------------------
# The REPL
# --------------------------------------------------------------------------------------
class ChatCLI:
    def __init__(
        self,
        service: ConversationService,
        *,
        session_id: str | None = None,
        out: TextIO | None = None,
        read_line: Callable[[str], str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.service = service
        self.session_id = session_id or new_session_id()
        self.out = out or sys.stdout
        self._read_line = read_line or input
        self.cwd = cwd or Path.cwd()
        self.running = True
        self.commands: dict[str, Callable[[str], None]] = {
            "help": self.cmd_help,
            "status": self.cmd_status,
            "history": self.cmd_history,
            "clear": self.cmd_clear,
            "save": self.cmd_save,
            "load": self.cmd_load,
            "quit": self.cmd_quit,
            "exit": self.cmd_quit,
        }

    # ---- output -------------------------------------------------------------------------
    def say(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    @property
    def mode(self) -> Literal["llm", "degraded"]:
        return "degraded" if self.service.deps.degraded else "llm"

    def _mode_label(self) -> str:
        if self.mode == "llm":
            return f"llm ({self.service.deps.settings.chat_model})"
        return "degraded (LLM 없이 규칙 기반으로 동작 중)"

    def print_banner(self) -> None:
        self.say(RULE)
        self.say(BANNER_TITLE)
        self.say(RULE)
        self.say(f"세션 ID  : {self.session_id}")
        self.say(f"실행 모드: {self._mode_label()}")
        self.say(f"데이터   : {self.service.deps.settings.resolved_data_backend}")
        self.say(f"시작 시간: {self.service.deps.clock.now():%Y-%m-%d %H:%M}")
        self.say(RULE)
        self.say(DISCLAIMER)
        self.say("도움말은 /help, 종료는 /quit 또는 /exit 를 입력하세요.")
        self.say(RULE)
        self.say()

    def print_turn(self, turn: ChatTurn) -> None:
        self.say(f"{BOT_LABEL} {turn.response}")
        if turn.pending_confirmation and turn.options:
            self.say(f"  (선택: {' / '.join(turn.options)})")

    # ---- loop ---------------------------------------------------------------------------
    def run(self) -> int:
        self.print_banner()
        while self.running:
            try:
                line = self._read_line(USER_PROMPT)
                self.handle(line)
            except (EOFError, KeyboardInterrupt):
                self.say()
                self.say(GOODBYE)
                break
        return 0

    def run_once(self, message: str) -> int:
        text = message.strip()
        if not text:
            self.say("보낼 메시지가 비어 있어요.")
            return 2
        return 0 if self.send(text).error is None else 1

    def handle(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        command = parse_command(text)
        if command is None:
            self.send(text)
            return
        name, arg = command
        handler = self.commands.get(name)
        if handler is None:
            self.say(f"알 수 없는 명령어예요: {text.split()[0]}  (/help 로 명령어를 확인하세요)")
            return
        handler(arg)

    def send(self, text: str) -> ChatTurn:
        turn = self.service.send(self.session_id, text)
        self.print_turn(turn)
        self.say()
        return turn

    # ---- privacy helpers ----------------------------------------------------------------
    def _patient_names_seen(self) -> set[str]:
        """Every patient name the conversation state has held, not only the current one.

        A bare reply such as "송민아" to "성함을 알려주세요" is recognisable only through the state,
        and the state's ``patient_name`` can later change (another patient, a correction): the
        checkpoint history still remembers the earlier name.
        """
        config = {"configurable": {"thread_id": self.session_id}}
        names: set[str] = set()
        for snapshot in self.service.graph.get_state_history(config):
            patient = ((snapshot.values or {}).get("reservation") or {}).get("patient_name")
            if patient:
                names.add(str(patient))
        return names

    def _names_to_mask(self, history: Iterable[dict[str, str]]) -> tuple[str, ...]:
        """Patient names seen in this session (names cannot be found by patterns alone).

        Every name the graph ever stored as the patient's is masked; names spotted in the user's
        own messages are masked too, except doctors' names (public, and needed to read the
        transcript).
        """
        doctors = {d.name for d in self.service.deps.repository.find_doctors()}
        spotted = {n for m in history if m["role"] == "user" for n in name_candidates(m["content"])}
        return tuple(sorted((spotted - doctors) | self._patient_names_seen()))

    def _redacted_history(self) -> list[dict[str, str]]:
        history = self.service.history(self.session_id)
        pending = self.service.pending_interrupt(self.session_id)
        if pending and pending.get("message"):
            # A confirmation question joins the graph's history only once answered; the user saw it.
            history = [*history, {"role": "assistant", "content": str(pending["message"])}]
        names = self._names_to_mask(history)
        return [{"role": m["role"], "content": redact(m["content"], names=names)} for m in history]

    # ---- commands -----------------------------------------------------------------------
    def cmd_help(self, _arg: str = "") -> None:
        self.say(HELP_TEXT)
        self.say()

    def cmd_status(self, _arg: str = "") -> None:
        snap = self.service.snapshot(self.session_id)  # already masked
        self.say("[세션 상태]")
        self.say(f"  세션 ID  : {self.session_id}")
        self.say(f"  실행 모드: {self._mode_label()}")
        self.say(f"  데이터   : {self.service.deps.settings.resolved_data_backend}")
        self.say(f"  메시지 수: {snap['message_count']}")
        self.say(f"  확인 대기: {'예' if snap['pending_confirmation'] else '아니오'}")
        if snap.get("reservation"):
            body = json.dumps(snap["reservation"], ensure_ascii=False, indent=2)
            self.say("  예약 진행:")
            for line in body.splitlines():
                self.say(f"    {line}")
        self.say()

    def cmd_history(self, _arg: str = "") -> None:
        history = self._redacted_history()
        if not history:
            self.say("아직 대화 기록이 없어요.")
            return
        self.say(f"[대화 기록] {len(history)}개 메시지 (개인정보는 가려서 표시)")
        for i, message in enumerate(history, 1):
            label = "사용자" if message["role"] == "user" else "어시스턴트"
            self.say(f"{i:2d}. {label}: {message['content']}")
        self.say()

    def cmd_clear(self, _arg: str = "") -> None:
        self.service.reset(self.session_id)
        self.session_id = new_session_id()
        self.say(f"대화 기록을 지우고 새 대화를 시작합니다. (새 세션 ID: {self.session_id})")

    def build_transcript(self) -> Transcript:
        return Transcript(
            session_id=self.session_id,
            saved_at=self.service.deps.clock.now().isoformat(timespec="seconds"),
            mode=self.mode,
            redacted=True,
            messages=[TranscriptMessage.model_validate(m) for m in self._redacted_history()],
            reservation=self.service.snapshot(self.session_id).get("reservation") or {},
        )

    def _resolve(self, arg: str) -> Path:
        path = Path(_clean_path_arg(arg))
        return path if path.is_absolute() else self.cwd / path

    def cmd_save(self, arg: str = "") -> None:
        path = self._resolve(arg) if arg else self.cwd / f"chat_session_{self.session_id[:8]}.json"
        transcript = self.build_transcript()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:
            self.say(f"저장하지 못했어요: {exc.strerror or type(exc).__name__}")
            return
        self.say(
            f"대화 기록 {len(transcript.messages)}개를 '{path}'에 저장했어요. (전화번호·이름은 가려서 저장)"
        )

    def cmd_load(self, arg: str = "") -> None:
        if not arg:
            self.say("사용법: /load <파일 경로>")
            return
        path = self._resolve(arg)
        try:
            if path.stat().st_size > MAX_TRANSCRIPT_BYTES:
                self.say("파일이 너무 커요. 대화 기록 파일이 맞는지 확인해 주세요.")
                return
            transcript = Transcript.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            self.say(f"파일을 찾을 수 없어요: {path}")
            return
        except ValidationError as exc:
            where = ".".join(str(p) for p in exc.errors()[0].get("loc", ())) or "파일 전체"
            self.say(f"대화 기록 파일 형식이 올바르지 않아요 (문제 위치: {where}).")
            return
        except OSError as exc:
            self.say(f"파일을 읽지 못했어요: {exc.strerror or type(exc).__name__}")
            return
        self.say(
            f"[불러온 대화 기록] 세션 {transcript.session_id} · 저장 {_printable(transcript.saved_at)}"
            f" · 모드 {transcript.mode}"
        )
        for i, message in enumerate(transcript.messages, 1):
            label = "사용자" if message.role == "user" else "어시스턴트"
            self.say(f"{i:2d}. {label}: {_printable(redact(message.content))}")
        self.say(f"※ 화면에 표시만 했어요. 현재 대화(세션 {self.session_id})는 바뀌지 않았어요.")
        self.say()

    def cmd_quit(self, _arg: str = "") -> None:
        self.say(GOODBYE)
        self.say("대화 기록을 남기려면 종료 전에 /save 를 사용하세요.")
        self.running = False


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def _session_id_arg(value: str) -> str:
    if not _SESSION_ID_RE.fullmatch(value):  # re's "$" would accept a trailing newline
        raise argparse.ArgumentTypeError("세션 ID는 영문/숫자/_/- 로 1~64자여야 해요.")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="chat_interface.py", description="바른마디병원 AI 예약 어시스턴트 (터미널 채팅)"
    )
    parser.add_argument(
        "--session", type=_session_id_arg, help="이어서 사용할 세션 ID (영문/숫자/_/-, 최대 64자)"
    )
    parser.add_argument("--once", metavar="MESSAGE", help="메시지 하나만 보내고 응답을 출력한 뒤 종료")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="API 키·네트워크 없이 실행 (규칙 기반 모드 + 샘플 병원 데이터, 캐시·추적 끔)",
    )
    parser.add_argument("--verbose", action="store_true", help="로그를 함께 표시")
    return parser.parse_args(argv)


def offline_settings(settings: Settings) -> Settings:
    """Same settings, but nothing leaves the machine: no LLM, no web search, sample hospital."""
    return settings.model_copy(
        update={
            "openai_api_key": None,
            "tavily_api_key": None,
            "data_backend": "memory",
            "llm_cache_mode": "off",
        }
    )


def build_service(args: argparse.Namespace) -> ConversationService:
    settings = get_settings()
    if args.offline:
        settings = offline_settings(settings)
        # LangSmith reads these at the first traced call; .env may have switched tracing on
        # under any of the four names, and a traced run would upload the conversation.
        for name in _TRACING_ENV_VARS:
            os.environ[name] = "false"
    setup_logging(settings.log_level if args.verbose else "ERROR")
    return ConversationService.from_settings(settings)


def ensure_utf8_stdio() -> None:
    """Korean text on Windows consoles and pipes (cp949 by default) without crashing."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(ValueError, OSError):  # already read from / not reconfigurable
            reconfigure(encoding="utf-8", errors="replace")


def _stream_reader(stream: TextIO, out: TextIO) -> Callable[[str], str]:
    def read(prompt: str) -> str:
        out.write(prompt)
        out.flush()
        line = stream.readline()
        if not line:
            raise EOFError
        return line.rstrip("\r\n")

    return read


def main(
    argv: list[str] | None = None,
    *,
    service: ConversationService | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    if stdout is None:
        ensure_utf8_stdio()
    args = parse_args(argv)
    out = stdout or sys.stdout
    if service is None:
        try:
            service = build_service(args)
        except Exception as exc:
            logger.debug("service start failed", exc_info=True)
            print(
                f"어시스턴트를 시작하지 못했어요 ({type(exc).__name__}). "
                ".env 설정을 확인하거나 --offline 으로 실행해 보세요.",
                file=out,
            )
            return 1
    read_line = _stream_reader(stdin, out) if stdin is not None else None
    cli = ChatCLI(service, session_id=args.session, out=out, read_line=read_line)
    if args.once is not None:
        return cli.run_once(args.once)
    return cli.run()


if __name__ == "__main__":
    sys.exit(main())

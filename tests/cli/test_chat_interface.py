"""Terminal chat (``chat_interface.py``): scripted sessions through the real conversation service."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest
from pydantic import SecretStr

import chat_interface
from chat_interface import GOODBYE, ChatCLI, Transcript, parse_args, parse_command
from main.config import REPO_ROOT

NAME, PHONE = "송민아", "010-2468-1357"
RAW_PII = (NAME, PHONE, "01024681357", "2468-1357")
BOOKING = ["예약하고 싶어요", f"{NAME} {PHONE} 무릎이 아파요", "1번", "2번"]


def assert_no_raw_pii(text: str) -> None:
    for token in RAW_PII:
        assert token not in text, f"raw PII {token!r} in: {text[:400]}"


def make_cli(service, tmp_path, **kwargs) -> tuple[ChatCLI, io.StringIO]:
    out = io.StringIO()
    return ChatCLI(service, out=out, cwd=tmp_path, **kwargs), out


# --------------------------------------------------------------------------------------
# Interactive loop
# --------------------------------------------------------------------------------------
def test_scripted_session_books_after_confirmation_and_never_prints_raw_pii(run_cli, repo):
    code, out = run_cli([*BOOKING, "/status", "예", "/history", "/quit"])
    assert code == 0
    assert "바른마디병원 AI 예약 어시스턴트" in out
    assert "(선택: 예 / 아니오)" in out
    assert "완료" in out
    status = out.split("[세션 상태]", 1)[1]
    assert "degraded" in status and "memory" in status
    assert "확인 대기: 예" in status and "010-****-1357" in status
    assert "[대화 기록]" in out and GOODBYE in out
    assert_no_raw_pii(out)
    patient = repo.find_patient(NAME, PHONE)
    assert patient is not None and len(repo.list_reservations(patient.patient_id)) == 1


def test_eof_ends_the_session_gracefully(run_cli):
    code, out = run_cli(["안녕하세요"])  # no /quit: stdin just ends
    assert code == 0
    assert out.rstrip().endswith(GOODBYE)


def test_ctrl_c_ends_the_session_gracefully(service, tmp_path):
    def interrupted(_prompt):
        raise KeyboardInterrupt

    cli, out = make_cli(service, tmp_path, read_line=interrupted)
    assert cli.run() == 0
    assert GOODBYE in out.getvalue()


def test_ctrl_c_during_a_turn_also_exits_cleanly(service, tmp_path):
    lines = iter(["안녕하세요"])

    def slow_send(session_id, text):
        raise KeyboardInterrupt

    service.send = slow_send
    cli, out = make_cli(service, tmp_path, read_line=lambda _p: next(lines))
    assert cli.run() == 0
    assert GOODBYE in out.getvalue()


def test_banner_shows_session_mode_backend_and_disclaimer(service, tmp_path):
    cli, out = make_cli(service, tmp_path, session_id="demo-1")
    cli.print_banner()
    text = out.getvalue()
    assert "세션 ID  : demo-1" in text
    assert "degraded" in text and "memory" in text
    assert "의학적 진단이 아닌" in text
    assert "2025-09-30 10:00" in text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/help", ("help", "")),
        ("/SAVE out.json", ("save", "out.json")),
        ("/save C:\\Users\\me\\my chat.json", ("save", "C:\\Users\\me\\my chat.json")),
        ("/", ("", "")),
        ("/2번", None),
        ("/ 무릎이 아파요", None),
        ("2/3 오후", None),
        ("안녕하세요", None),
    ],
)
def test_command_parsing(text, expected):
    assert parse_command(text) == expected


def test_unknown_commands_are_reported_and_slash_messages_go_to_the_assistant(service, tmp_path):
    sent = []
    real_send = service.send

    def spy(session_id, text):
        sent.append(text)
        return real_send(session_id, text)

    service.send = spy
    cli, out = make_cli(service, tmp_path)
    for line in ("/nope", "/", "/2번", "   "):
        cli.handle(line)
    text = out.getvalue()
    assert "알 수 없는 명령어예요: /nope" in text
    assert "알 수 없는 명령어예요: /" in text
    assert sent == ["/2번"]


def test_help_lists_every_command(service, tmp_path):
    cli, out = make_cli(service, tmp_path)
    cli.handle("/help")
    for command in ("/help", "/status", "/history", "/clear", "/save", "/load", "/quit", "/exit"):
        assert command in out.getvalue()


def test_clear_starts_a_new_session_and_resets_the_old_one(service, tmp_path):
    cli, out = make_cli(service, tmp_path)
    for line in BOOKING[:2]:
        cli.handle(line)
    old = cli.session_id
    cli.handle("/clear")
    assert cli.session_id != old
    assert not service.exists(old)
    assert f"새 세션 ID: {cli.session_id}" in out.getvalue()
    cli.handle("/status")
    assert "메시지 수: 0" in out.getvalue()


# --------------------------------------------------------------------------------------
# /save and /load
# --------------------------------------------------------------------------------------
def test_save_writes_a_masked_transcript(service, tmp_path):
    cli, out = make_cli(service, tmp_path, session_id="save-me")
    for line in BOOKING:
        cli.handle(line)
    cli.handle("/save")
    path = tmp_path / "chat_session_save-me.json"
    raw = path.read_text(encoding="utf-8")
    assert_no_raw_pii(raw)
    transcript = Transcript.model_validate_json(raw)
    assert transcript.redacted is True and transcript.session_id == "save-me"
    assert transcript.mode == "degraded"
    assert [m.role for m in transcript.messages][:2] == ["user", "assistant"]
    assert any("송*아" in m.content and "010-****-1357" in m.content for m in transcript.messages)
    assert transcript.reservation["phone"] == "010-****-1357"
    # doctors' names are public and stay readable
    doctor = transcript.reservation["doctor"]["name"]
    assert doctor in raw
    assert "저장했어요" in out.getvalue()


def test_save_masks_a_bare_name_reply_via_the_conversation_state(service, tmp_path):
    cli, _ = make_cli(service, tmp_path)
    for line in ("예약하고 싶어요", f"{PHONE} 무릎이 아파요"):
        cli.handle(line)
    config = {"configurable": {"thread_id": cli.session_id}}
    assert service.graph.get_state(config).values["reservation"]["patient_name"] is None
    cli.handle(NAME)  # bare answer to "성함을 알려주세요": no pattern can tell it is a name
    assert service.graph.get_state(config).values["reservation"]["patient_name"] == NAME
    cli.handle(f"/save {tmp_path / 'sub dir' / 'chat.json'}")
    raw = (tmp_path / "sub dir" / "chat.json").read_text(encoding="utf-8")
    assert_no_raw_pii(raw)
    assert "송*아" in raw


def test_save_masks_every_patient_name_the_session_ever_held(service, tmp_path):
    # The first patient answers the name question with a bare name (only the state knows it is a
    # name); a later booking in the same session switches the state to another patient.
    other_name, other_phone = "박서준", "010-1357-2468"
    cli, out = make_cli(service, tmp_path)
    script = [
        "예약하고 싶어요",
        f"{PHONE} 무릎이 아파요",
        NAME,
        "1번",
        "2번",
        "예",
        "예약하고 싶어요",
        f"제 이름은 {other_name}입니다",
        f"{other_phone} 허리가 아파요",
    ]
    for line in script:
        cli.handle(line)
    config = {"configurable": {"thread_id": cli.session_id}}
    assert service.graph.get_state(config).values["reservation"]["patient_name"] == other_name
    cli.handle("/history")
    cli.handle("/save both.json")
    raw = (tmp_path / "both.json").read_text(encoding="utf-8")
    for text in (raw, out.getvalue()):
        assert_no_raw_pii(text)
        assert other_name not in text and other_phone not in text
    assert "송*아" in raw and "박*준" in raw


def test_save_reports_unwritable_paths(service, tmp_path):
    (tmp_path / "taken").mkdir()
    cli, out = make_cli(service, tmp_path)
    cli.handle("안녕하세요")
    cli.handle("/save taken")  # a directory, not a file
    assert "저장하지 못했어요" in out.getvalue()


def test_load_only_displays_and_never_changes_the_current_session(service, tmp_path):
    first, _ = make_cli(service, tmp_path, session_id="old")
    for line in BOOKING:
        first.handle(line)
    first.handle("/save saved.json")

    cli, out = make_cli(service, tmp_path, session_id="current")
    cli.handle("안녕하세요")
    before = (service.snapshot("current"), service.history("current"))
    cli.handle('/load "saved.json"')
    text = out.getvalue()
    assert "[불러온 대화 기록] 세션 old" in text
    assert "확정할까요" in text
    assert "바뀌지 않았어요" in text
    assert (service.snapshot("current"), service.history("current")) == before
    assert cli.session_id == "current"
    assert_no_raw_pii(text)


def test_load_masks_pii_even_in_a_hand_written_file(service, tmp_path):
    data = {
        "format": "hospital-agent/transcript",
        "version": 1,
        "session_id": "x",
        "saved_at": "2025-09-30T10:00:00+09:00",
        "mode": "degraded",
        "redacted": False,
        "messages": [{"role": "user", "content": f"제 번호는 {PHONE}"}],
    }
    (tmp_path / "raw.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    cli, out = make_cli(service, tmp_path)
    cli.handle("/load raw.json")
    assert "010-****-1357" in out.getvalue() and PHONE not in out.getvalue()


def test_load_strips_terminal_control_sequences(service, tmp_path):
    data = {
        "format": "hospital-agent/transcript",
        "version": 1,
        "session_id": "x",
        "saved_at": "2025-09-30\x1b[2J",
        "mode": "degraded",
        "messages": [{"role": "assistant", "content": "안녕\x1b]0;owned\x07하세요\x9b31m\n두 번째 줄"}],
    }
    (tmp_path / "esc.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    cli, out = make_cli(service, tmp_path)
    cli.handle("/load esc.json")
    text = out.getvalue()
    assert "\x1b" not in text and "\x07" not in text and "\x9b" not in text
    assert "안녕]0;owned하세요31m\n두 번째 줄" in text  # printable text and newlines survive


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "형식이 올바르지 않아요"),
        ('{"format": "other", "version": 1}', "형식이 올바르지 않아요"),
        (
            '{"format": "hospital-agent/transcript", "version": 1, "session_id": "x", "saved_at": "t", '
            '"mode": "degraded", "messages": [], "context": {"inject": true}}',
            "형식이 올바르지 않아요",
        ),
        (
            '{"format": "hospital-agent/transcript", "version": 1, "session_id": "../x", "saved_at": "t", '
            '"mode": "degraded", "messages": []}',
            "문제 위치: session_id",
        ),
    ],
)
def test_load_rejects_invalid_files(service, tmp_path, content, message):
    (tmp_path / "bad.json").write_text(content, encoding="utf-8")
    cli, out = make_cli(service, tmp_path)
    cli.handle("/load bad.json")
    assert message in out.getvalue()


def test_load_usage_missing_and_oversized_files(service, tmp_path, monkeypatch):
    cli, out = make_cli(service, tmp_path)
    cli.handle("/load")
    cli.handle("/load nowhere.json")
    monkeypatch.setattr(chat_interface, "MAX_TRANSCRIPT_BYTES", 10)
    (tmp_path / "big.json").write_text("{" + " " * 100 + "}", encoding="utf-8")
    cli.handle("/load big.json")
    text = out.getvalue()
    assert "사용법: /load" in text
    assert "파일을 찾을 수 없어요" in text
    assert "파일이 너무 커요" in text


# --------------------------------------------------------------------------------------
# Options: --once, --session, --offline
# --------------------------------------------------------------------------------------
def test_once_prints_one_answer_and_exits(run_cli):
    code, out = run_cli([], argv=["--once", "월요일에 쉬나요?"])
    assert code == 0
    assert "월요일" in out
    assert "바른마디병원 AI 예약 어시스턴트" not in out  # no banner in one-shot mode


def test_once_can_continue_a_session(run_cli, service):
    for message in BOOKING:
        run_cli([], argv=["--session", "demo", "--once", message])
    code, out = run_cli([], argv=["--session", "demo", "--once", "예"])
    assert code == 0 and "완료" in out
    assert service.snapshot("demo")["reservation"]["status"] == "completed"


def test_once_exit_codes(run_cli, service):
    assert run_cli([], argv=["--once", "   "])[0] == 2

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    service.graph.invoke = broken
    code, out = run_cli([], argv=["--once", "안녕하세요"])
    assert code == 1 and "문제가 생겼어요" in out


@pytest.mark.parametrize("bad", ["has space", "a" * 65, "세션", "../x", "demo\n", ""])
def test_session_option_is_validated(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--session", bad])
    assert exc.value.code == 2


def test_offline_mode_disables_every_external_service(settings, monkeypatch):
    online = settings.model_copy(
        update={
            "openai_api_key": SecretStr("sk-test"),
            "tavily_api_key": SecretStr("tvly-test"),
            "data_backend": "auto",
            "supabase_url": "https://example.supabase.co",
            "supabase_anon_key": SecretStr("anon"),
            "llm_cache_mode": "rw",
        }
    )
    assert online.llm_enabled and online.resolved_data_backend == "supabase"
    monkeypatch.setattr(chat_interface, "get_settings", lambda: online)
    monkeypatch.setattr(chat_interface, "setup_logging", lambda level: None)
    # Any of these switches tracing on (TRACING_V2 is read first); all must end up off.
    tracing = ("LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING")
    for name in tracing:
        monkeypatch.setenv(name, "true")
    service = chat_interface.build_service(parse_args(["--offline"]))
    assert service.deps.degraded and service.deps.embedder is None
    assert service.deps.settings.resolved_data_backend == "memory"
    assert service.deps.settings.llm_cache_mode == "off"
    assert {name: os.environ[name] for name in tracing} == dict.fromkeys(tracing, "false")


def test_startup_failure_is_reported_in_korean(monkeypatch):
    def fail(_args):
        raise RuntimeError("bad config")

    monkeypatch.setattr(chat_interface, "build_service", fail)
    out = io.StringIO()
    assert chat_interface.main(["--once", "안녕"], stdout=out) == 1
    assert "시작하지 못했어요" in out.getvalue() and "--offline" in out.getvalue()


# --------------------------------------------------------------------------------------
# Real process (UTF-8 on Windows pipes, argparse, entry point)
# --------------------------------------------------------------------------------------
def _run_script(args: list[str], stdin: str = "") -> subprocess.CompletedProcess[bytes]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "chat_interface.py"), "--offline", *args],
        input=stdin.encode("utf-8"),
        capture_output=True,
        cwd=REPO_ROOT,
        env=env,
        timeout=120,
    )


def test_script_once_in_a_real_process_prints_utf8_korean():
    proc = _run_script(["--once", "진료시간 알려주세요"])
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    out = proc.stdout.decode("utf-8")
    assert "어시스턴트:" in out


def test_script_interactive_session_over_a_pipe():
    proc = _run_script([], stdin="예약하고 싶어요\n/status\n/quit\n")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    out = proc.stdout.decode("utf-8")
    assert "바른마디병원 AI 예약 어시스턴트" in out
    assert "[세션 상태]" in out and "degraded" in out
    assert GOODBYE in out

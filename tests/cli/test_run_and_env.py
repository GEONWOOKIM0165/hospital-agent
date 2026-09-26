"""``run.py`` (LangGraph Studio launcher) and ``.env.example`` (the documented configuration surface)."""

from __future__ import annotations

import io
import re
import subprocess

import pytest
from dotenv import dotenv_values

import run
from main.config import REPO_ROOT, Settings

ENV_EXAMPLE = REPO_ROOT / ".env.example"
SECRET_KEYS = (
    "OPENAI_API_KEY",
    "TAVILY_API_KEY",
    "SUPABASE_ANON_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "ADMIN_TOKEN",
    "LANGSMITH_API_KEY",
)


# --------------------------------------------------------------------------------------
# run.py
# --------------------------------------------------------------------------------------
def test_langgraph_cli_next_to_the_interpreter_wins(tmp_path, monkeypatch):
    (tmp_path / "python.exe").write_text("", encoding="utf-8")
    (tmp_path / "langgraph.exe").write_text("", encoding="utf-8")
    monkeypatch.setattr(run.sys, "executable", str(tmp_path / "python.exe"))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/elsewhere/langgraph")
    assert run.find_langgraph_cli() == str(tmp_path / "langgraph.exe")


def test_langgraph_cli_falls_back_to_path_or_none(tmp_path, monkeypatch):
    monkeypatch.setattr(run.sys, "executable", str(tmp_path / "python.exe"))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/langgraph")
    assert run.find_langgraph_cli() == "/usr/bin/langgraph"
    monkeypatch.setattr(run.shutil, "which", lambda name: None)
    assert run.find_langgraph_cli() is None


def test_command_has_port_and_passthrough_args_but_no_allow_blocking():
    cmd = run.build_command("langgraph", 9000, ["--no-browser"])
    assert cmd == ["langgraph", "dev", "--port", "9000", "--no-browser"]
    assert "--allow-blocking" not in cmd


def test_dotenv_is_optional_and_wins_over_the_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "from-shell")
    assert run.build_env(tmp_path)["CHAT_MODEL"] == "from-shell"  # no .env: fine
    (tmp_path / ".env").write_text("CHAT_MODEL=from-dotenv\nEMPTY_ONE\n", encoding="utf-8")
    env = run.build_env(tmp_path)
    assert env["CHAT_MODEL"] == "from-dotenv"
    assert "EMPTY_ONE" not in env


def test_missing_cli_prints_install_hint(monkeypatch, capsys):
    monkeypatch.setattr(run, "find_langgraph_cli", lambda: None)
    assert run.main([]) == 1
    assert "pip install" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("exc", "code", "message"),
    [
        (FileNotFoundError("langgraph"), 1, "pip install"),
        (subprocess.CalledProcessError(3, ["langgraph"]), 3, "exit code 3"),
        (KeyboardInterrupt(), 0, "중지했어요"),
    ],
)
def test_subprocess_failures_are_friendly(monkeypatch, capsys, exc, code, message):
    monkeypatch.setattr(run, "find_langgraph_cli", lambda: "langgraph")

    def fake_run(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    assert run.main([]) == code
    assert message in capsys.readouterr().out


LOCKED_INSTALL = ("uv pip install -r requirements.lock.txt", "uv pip install -e . --no-deps")


@pytest.mark.parametrize(
    "failure",
    [None, FileNotFoundError("langgraph"), subprocess.CalledProcessError(2, ["langgraph"])],
    ids=["cli-missing", "cli-not-runnable", "studio-failed"],
)
def test_every_install_hint_installs_exactly_the_lock(monkeypatch, capsys, failure):
    # A bare `pip install -e ".[studio]"` re-resolves everything and pulls post-cutoff releases.
    monkeypatch.setattr(run, "find_langgraph_cli", lambda: None if failure is None else "langgraph")

    def fake_run(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    assert run.main([]) != 0
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines()]
    assert all(cmd in lines for cmd in LOCKED_INSTALL), out  # one command per line (PowerShell 5.1: no &&)
    assert lines.index(LOCKED_INSTALL[0]) < lines.index(LOCKED_INSTALL[1])
    assert ".[studio]" not in out


def test_the_lock_the_hint_installs_contains_the_studio_cli():
    lock = (REPO_ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    assert re.search(r"^langgraph-cli==0\.4\.2$", lock, re.MULTILINE)
    assert "--extra studio" in lock.splitlines()[1]


def test_korean_output_does_not_crash_on_a_code_page_without_hangul(monkeypatch):
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")  # e.g. a Western-European Windows pipe
    monkeypatch.setattr(run.sys, "stdout", stream)
    monkeypatch.setattr(run, "find_langgraph_cli", lambda: None)
    assert run.main([]) == 1
    stream.flush()
    assert b"pip install" in buffer.getvalue()


def test_main_launches_langgraph_dev_in_the_repo(monkeypatch, capsys):
    monkeypatch.setattr(run, "find_langgraph_cli", lambda: "langgraph")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(cmd=cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    assert run.main(["--port", "8200", "--no-browser"]) == 0
    assert seen["cmd"] == ["langgraph", "dev", "--port", "8200", "--no-browser"]
    assert seen["cwd"] == run.ROOT and seen["check"] is True
    assert "http://127.0.0.1:8200" in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# .env.example
# --------------------------------------------------------------------------------------
def _documented_keys() -> set[str]:
    keys = set()
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^#?\s*([A-Z][A-Z0-9_]*)=", line)
        if match:
            keys.add(match.group(1))
    return keys


def test_every_setting_is_documented():
    missing = {name.upper() for name in Settings.model_fields} - _documented_keys()
    assert not missing, f"add to .env.example: {sorted(missing)}"


# The application: what `python -m main.server.main`, the CLI and Studio run (not dev/ tooling, not the
# standalone rag_doctor_agent tools).
APP_SOURCES = ("main", "graph.py", "run.py", "chat_interface.py")
UNUSED_NOTE = "현재 미사용"


def _app_code() -> str:
    texts = []
    for name in APP_SOURCES:
        path = REPO_ROOT / name
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        texts += [f.read_text(encoding="utf-8") for f in files if f.name != "config.py"]
    return "\n".join(texts)


def _settings_read_by_the_app() -> set[str]:
    """Settings fields some app code reads (``x.field``) or that a Settings property/method uses."""
    app = _app_code()
    config = (REPO_ROOT / "main" / "config.py").read_text(encoding="utf-8")
    return {
        name
        for name in Settings.model_fields
        if re.search(rf"\.{name}\b", app) or re.search(rf"\bself\.{name}\b", config)
    }


def _example_entries() -> dict[str, tuple[bool, list[str]]]:
    """``{KEY: (active, comment lines directly above it)}`` for every KEY= line, set or commented out."""
    entries: dict[str, tuple[bool, list[str]]] = {}
    comments: list[str] = []
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(#?)\s*([A-Z][A-Z0-9_]*)=", line)
        if match:
            entries[match.group(2)] = (not match.group(1), comments)
            comments = []
        elif line.startswith("#"):
            comments.append(line)
        else:
            comments = []
    return entries


def test_settings_the_app_never_reads_are_not_offered_as_live_options():
    # TOP_K / APP_ENV looked like knobs but changed nothing (build_deps fixes top_k=3; app_env is read by
    # no code path). Such settings stay documented (v1 .env files still parse) but commented out and
    # marked, so nobody tunes a dead value.
    read = {name.upper() for name in _settings_read_by_the_app()}
    unused = {name.upper() for name in Settings.model_fields} - read
    assert {"TOP_K", "APP_ENV"} <= unused  # the measured state at the time of writing
    entries = _example_entries()
    for key in sorted(unused):
        active, comments = entries[key]
        assert not active, f"{key} has no effect on the app but is set in .env.example"
        assert any(UNUSED_NOTE in line for line in comments), f"{key}: say '{UNUSED_NOTE}' right above it"


def test_every_active_example_setting_is_read_by_the_app():
    import main.server.main as server

    read = {name.upper() for name in _settings_read_by_the_app()}
    external = {key for key in _documented_keys() if key.startswith("LANGSMITH_")}  # read by langsmith
    server_env = {server.SESSION_MAX_ENTRIES_ENV, server.SESSION_IDLE_TTL_ENV}  # os.environ in the server
    active = {key for key, (is_active, _) in _example_entries().items() if is_active}
    assert active <= read | external | server_env, sorted(active - read - external - server_env)


def test_v1_hybrid_alpha_is_explained_not_offered():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert "HYBRID_ALPHA" not in _documented_keys()  # not a setting any more
    assert re.search(r"^#.*HYBRID_ALPHA.*RRF", text, re.MULTILINE)  # but old .env files get an answer
    assert "HYBRID_ALPHA" not in _app_code()


def test_server_session_limits_are_documented_with_their_defaults():
    import main.server.main as server

    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    values = {}
    for line in lines:
        match = re.match(r"^#?\s*(SESSION_[A-Z_]+)=(.*)$", line)
        if match:
            values[match.group(1)] = match.group(2)
    assert values == {
        server.SESSION_MAX_ENTRIES_ENV: str(server.DEFAULT_SESSION_MAX_ENTRIES),
        server.SESSION_IDLE_TTL_ENV: str(server.DEFAULT_SESSION_IDLE_TTL_S),
    }


def test_required_groups_and_no_password():
    keys = _documented_keys()
    for key in (
        "OPENAI_API_KEY",
        "LLM_CACHE_MODE",
        "DATA_BACKEND",
        "SUPABASE_URL",
        "SUPABASE_ANON_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
        "TAVILY_API_KEY",
        "CHECKPOINTER",
        "ADMIN_TOKEN",
        "CORS_ORIGINS",
        "API_HOST",
        "API_PORT",
        "API_RELOAD",
        "LOG_LEVEL",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
    ):
        assert key in keys
    assert "SUPABASE_PASSWORD" not in ENV_EXAMPLE.read_text(encoding="utf-8")


def test_no_secret_values_and_no_inline_comments():
    values = dotenv_values(ENV_EXAMPLE)
    for key in SECRET_KEYS:
        assert values.get(key) == "", f"{key} must be empty in the example"
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            assert re.match(r"^[A-Z][A-Z0-9_]*=", line), line
            assert not re.search(r"\s#", line), f"inline comment breaks docker --env-file: {line}"


def test_the_example_as_is_gives_a_safe_offline_configuration(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    for key, value in dotenv_values(ENV_EXAMPLE).items():
        if value is not None:
            monkeypatch.setenv(key, value)
    settings = Settings()
    assert settings.llm_enabled is False and settings.search_enabled is False
    assert settings.resolved_data_backend == "memory"
    assert settings.cors_origins == ["http://localhost:3000", "http://127.0.0.1:3000"]
    assert not settings.admin_token  # empty token: admin routes disabled (503)
    assert settings.checkpointer == "memory" and settings.api_reload is False
    assert (settings.chat_model, settings.embed_model) == ("gpt-4.1-mini", "text-embedding-3-small")

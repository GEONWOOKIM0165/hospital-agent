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

"""Static checks of the Dockerfile, plus executing its embedded Python snippets against fakes.

The daemon is not part of the offline suite (CI's ``docker`` job builds and runs the image for real);
here we pin the contract: multi-stage slim 3.11, lock-pinned install, non-root, prod defaults,
a curl-free HEALTHCHECK that really parses the health payload, and the API as the command.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import re
import tomllib
import urllib.error
import urllib.request

import pytest

from main.config import REPO_ROOT, Settings
from tests.devops.dockertools import (
    duration_seconds,
    env_of,
    healthcheck_code,
    load_dockerfile,
    options_of,
    python_c_code,
    split_stages,
    strip_options,
)

INSTRUCTIONS = load_dockerfile()
STAGES = split_stages(INSTRUCTIONS)
FINAL = STAGES[-1]


def _one(stage, keyword):
    found = [ins for ins in stage if ins.keyword == keyword]
    assert len(found) == 1, f"expected exactly one {keyword}, got {len(found)}"
    return found[0]


def _runs(stage) -> list[str]:
    return [ins.args for ins in stage if ins.keyword == "RUN"]


# --- structure -----------------------------------------------------------------------------------
def test_multi_stage_on_python_311_slim():
    assert len(STAGES) >= 2
    arg = next(ins for ins in INSTRUCTIONS if ins.keyword == "ARG" and ins.args.startswith("PYTHON_VERSION="))
    assert re.fullmatch(r"PYTHON_VERSION=3\.11\.\d+", arg.args)
    for stage in STAGES:
        assert re.match(r"python:\$\{PYTHON_VERSION\}-slim\S*( AS \w+)?$", stage[0].args), stage[0].args
    assert FINAL[0].args.endswith("AS runtime")


def test_dependencies_come_from_the_lock_and_the_app_is_installed_without_deps():
    builder_runs = " ".join(_runs(STAGES[0]))
    assert "-c requirements.lock.txt" in builder_runs
    assert "--only-binary=:all:" in builder_runs  # the slim image has no compiler
    assert re.search(r"pip install --no-deps (--no-build-isolation )?\.", builder_runs)
    assert "pip check" in builder_runs
    # dev tooling never reaches the runtime stage: it only copies the venv and data
    assert not any("pip install" in r for r in _runs(FINAL))


def test_runtime_requirements_snippet_prints_exactly_the_pyproject_dependencies(monkeypatch):
    run = next(r for r in _runs(STAGES[0]) if "tomllib" in r)
    code = python_c_code(run.split(">", 1)[0])
    monkeypatch.chdir(REPO_ROOT)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<dockerfile>", "exec"), {})
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        expected = tomllib.load(f)["project"]["dependencies"]
    assert buf.getvalue().splitlines() == expected


def _linux_pins() -> dict[str, str]:
    run = next(r for r in _runs(STAGES[0]) if "linux-constraints.txt" in r)
    return dict(re.findall(r'echo "([A-Za-z0-9_.-]+)==([^"\s]+)" > /tmp/linux-constraints\.txt', run))


def test_linux_only_pins_do_not_contradict_the_lock():
    pins = _linux_pins()
    assert pins, "expected the Linux-only constraint file to be written in the builder stage"
    lock: dict[str, set[str]] = {}
    for line in (REPO_ROOT / "requirements.lock.txt").read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].split(";", 1)[0].strip().rstrip("\\").strip()
        name, sep, version = requirement.partition("==")
        if sep:
            lock.setdefault(name.strip().lower(), set()).add(version.strip())
    for name, version in pins.items():
        assert version in lock.get(name.lower(), {version}), (name, version, lock.get(name.lower()))


class _FakeDist:
    def __init__(self, name: str, version: str):
        self.metadata = {"Name": name}
        self.version = version


def _run_lock_guard(monkeypatch, tmp_path, dists, *, lock_text: str | None = None) -> None:
    """Execute the Dockerfile's guard heredoc against fake installed distributions."""
    guard = next(ins.heredoc for ins in STAGES[0] if ins.heredoc)
    constraints = tmp_path / "linux-constraints.txt"
    constraints.write_text("".join(f"{n}=={v}\n" for n, v in _linux_pins().items()), encoding="utf-8")
    code = guard.replace("/tmp/linux-constraints.txt", constraints.as_posix())
    if lock_text is None:
        monkeypatch.chdir(REPO_ROOT)
    else:
        (tmp_path / "requirements.lock.txt").write_text(lock_text, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [_FakeDist(n, v) for n, v in dists])
    exec(compile(code, "<dockerfile-guard>", "exec"), {})


@pytest.mark.parametrize(
    ("dists", "unpinned"),
    [
        (
            [
                ("pip", "25.1"),
                ("setuptools", "65.5.0"),
                ("FastAPI", "0.118.0"),
                ("typing_extensions", "4.15.0"),
            ],
            None,
        ),
        ([("uvloop", "0.21.0"), ("PyYAML", "6.0.3")], None),  # Linux-only pin + name normalisation
        ([("fastapi", "0.118.0"), ("fastapi-cli", "0.0.13")], "fastapi-cli==0.0.13"),  # not in the lock
        ([("numpy", "2.3.4")], "numpy==2.3.4"),  # in the lock, other version
    ],
)
def test_lock_guard_rejects_anything_the_lock_does_not_pin(monkeypatch, tmp_path, dists, unpinned):
    if unpinned is None:
        _run_lock_guard(monkeypatch, tmp_path, dists)
    else:
        with pytest.raises(SystemExit, match=re.escape(unpinned)):
            _run_lock_guard(monkeypatch, tmp_path, dists)


# The shape `uv pip compile --universal --generate-hashes` writes: environment markers, hash continuation
# lines, the same package pinned once per marker. Regenerating the lock this way (the Linux-complete fix
# for the inline uvloop pin) must not turn every marker-carrying pin into a false "not pinned".
UNIVERSAL_LOCK = "".join(
    line + "\n"
    for line in (
        "# This file was autogenerated by uv via the following command:",
        "#    uv pip compile pyproject.toml --universal --generate-hashes -o requirements.lock.txt",
        "colorama==0.4.6 ; sys_platform == 'win32' \\",
        "    --hash=sha256:08695f5cb7ed6e0531a20572697297273c47b8cae5a63ffc6d6ed5c201be6e44",
        "numpy==2.2.6 ; python_full_version < '3.11' \\",
        "    --hash=sha256:b412caa66f72040e6d268491a59f2c43bf03eb6c96dd8f0307829feb7fa2b6fb",
        "numpy==2.3.3 ; python_full_version >= '3.11' \\",
        "    --hash=sha256:cd052f1fa6a78dee696b58a914b7229ecfa41f0a6d96dc663c1220a55e137593",
        "    # via hospital-agent",
        "uvicorn[standard]==0.37.0",
        "uvloop==0.21.0 ; platform_python_implementation != 'PyPy' and sys_platform != 'win32'",
    )
)


@pytest.mark.parametrize(
    ("dists", "unpinned"),
    [
        ([("numpy", "2.3.3"), ("uvicorn", "0.37.0"), ("uvloop", "0.21.0")], None),
        ([("colorama", "0.4.6")], None),
        ([("numpy", "2.2.6")], None),  # pinned for another marker: still a lock version
        ([("numpy", "2.4.0")], "numpy==2.4.0"),
        ([("httpx", "0.28.1")], "httpx==0.28.1"),
    ],
)
def test_lock_guard_reads_universal_hashed_locks(monkeypatch, tmp_path, dists, unpinned):
    if unpinned is None:
        _run_lock_guard(monkeypatch, tmp_path, dists, lock_text=UNIVERSAL_LOCK)
    else:
        with pytest.raises(SystemExit, match=re.escape(unpinned)):
            _run_lock_guard(monkeypatch, tmp_path, dists, lock_text=UNIVERSAL_LOCK)


# --- runtime stage -------------------------------------------------------------------------------
def test_runs_as_a_non_root_user_before_starting():
    keywords = [ins.keyword for ins in FINAL]
    user = _one(FINAL, "USER").args.split(":")[0]
    assert user not in {"root", "0"}
    assert keywords.index("USER") < keywords.index("CMD")
    assert any("useradd" in r and "--system" in r for r in _runs(FINAL))


def test_production_defaults_are_valid_settings():
    env = env_of(FINAL)
    assert env["LLM_CACHE_MODE"] == "off"
    assert env["APP_ENV"] == "prod"
    assert env["DATA_BACKEND"] == "memory"
    assert env["API_HOST"] == "0.0.0.0"
    assert env["API_PORT"] == "8000"
    assert env["API_RELOAD"] == "false"
    # every app variable is a real Settings field and its value validates (typos would be silently ignored)
    app_env = {k: v for k, v in env.items() if k != "PATH" and not k.startswith("PYTHON")}
    unknown = {k for k in app_env if k.lower() not in Settings.model_fields}
    assert not unknown
    settings = Settings(**{k.lower(): v for k, v in app_env.items()})
    assert settings.resolved_data_backend == "memory"
    assert settings.api_port == 8000 and settings.api_reload is False
    assert str(settings.sample_data_dir).replace("\\", "/").endswith("/app/data/sample")


def test_copied_runtime_data_matches_the_settings_paths():
    env = env_of(FINAL)
    workdir = _one(FINAL, "WORKDIR").args
    copies = {
        (workdir + "/" + strip_options(ins.args).split()[-1].removeprefix("./")).rstrip("/")
        for ins in FINAL
        if ins.keyword == "COPY" and "--from=" not in ins.args
    }
    assert env["SAMPLE_DATA_DIR"] in copies
    assert env["HOSPITAL_CONFIG"].rsplit("/", 1)[0] in copies


def test_no_secrets_are_baked_in():
    secretish = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD|SERVICE_ROLE)", re.I)
    for stage in STAGES:
        assert not any(secretish.search(k) for k in env_of(stage))
    for ins in INSTRUCTIONS:
        if ins.keyword == "ARG":
            assert not secretish.search(ins.args)
        if ins.keyword == "COPY":
            assert ".env" not in ins.args.split()


def test_command_is_the_fastapi_server():
    assert json.loads(_one(FINAL, "CMD").args) == ["python", "-m", "main.server.main"]
    assert _one(FINAL, "EXPOSE").args == "8000"


# --- HEALTHCHECK ---------------------------------------------------------------------------------
HEALTHCHECK = _one(FINAL, "HEALTHCHECK")


def test_healthcheck_uses_python_not_curl():
    args = HEALTHCHECK.args
    assert "/server_state_check" in args and "urllib" in args
    assert not re.search(r"\b(curl|wget)\b", args)


def test_healthcheck_timing_is_consistent():
    opts = {k: duration_seconds(v) for k, v in options_of(HEALTHCHECK.args).items() if k != "retries"}
    assert {"interval", "timeout", "start-period", "start-interval"} <= set(opts)
    # probe often while starting (Docker >= 25), then settle; each probe must finish within --timeout
    assert opts["start-interval"] < opts["interval"] and opts["start-interval"] <= opts["start-period"]
    assert opts["timeout"] < opts["interval"]


class _Response(io.BytesIO):
    pass


def _run_healthcheck(monkeypatch, *, payload=None, error=None, port=None):
    code = healthcheck_code(FINAL)
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["url"], seen["timeout"] = url, timeout
        if error is not None:
            raise error
        return _Response(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    if port is None:
        monkeypatch.delenv("API_PORT", raising=False)
    else:
        monkeypatch.setenv("API_PORT", port)
    with pytest.raises(SystemExit) as exc:
        exec(compile(code, "<healthcheck>", "exec"), {})
    return exc.value.code, seen


def test_healthcheck_passes_on_a_healthy_payload(monkeypatch):
    code, seen = _run_healthcheck(monkeypatch, payload={"status": "healthy", "mode": "degraded"})
    assert code == 0
    assert seen["url"] == "http://127.0.0.1:8000/server_state_check"
    # the client gives up before Docker kills the probe (a killed probe says nothing about the API)
    assert 0 < seen["timeout"] < duration_seconds(options_of(HEALTHCHECK.args)["timeout"])


def test_healthcheck_follows_api_port(monkeypatch):
    code, seen = _run_healthcheck(monkeypatch, payload={"status": "healthy"}, port="9001")
    assert code == 0 and seen["url"] == "http://127.0.0.1:9001/server_state_check"


def test_healthcheck_fails_on_an_unexpected_payload(monkeypatch):
    code, _ = _run_healthcheck(monkeypatch, payload={"status": "starting"})
    assert code == 1


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("connection refused"),
        urllib.error.HTTPError("http://127.0.0.1:8000/server_state_check", 500, "error", {}, None),
        TimeoutError("timed out"),
    ],
    ids=["down", "http-500", "timeout"],
)
def test_healthcheck_fails_when_the_server_does_not_answer(monkeypatch, error):
    # An uncaught exception makes `python -c` exit with status 1 => "unhealthy".
    with pytest.raises(type(error)):
        _run_healthcheck(monkeypatch, error=error)

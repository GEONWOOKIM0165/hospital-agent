"""docker-compose.yml: optional .env, container overrides that are real Settings, persistent checkpoints."""

from __future__ import annotations

import json
import shutil
import subprocess
import typing
from pathlib import Path, PurePosixPath

import pytest
import yaml

from main.config import REPO_ROOT, Settings
from tests.devops.dockertools import COMPOSE_FILE, env_of, load_dockerfile, split_stages


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def api(compose) -> dict:
    return compose["services"]["api"]


@pytest.fixture(scope="module")
def image_env() -> dict[str, str]:
    return env_of(split_stages(load_dockerfile())[-1])


def test_builds_the_repo_dockerfile(api):
    assert api["build"]["context"] == "."
    assert api["build"].get("dockerfile", "Dockerfile") == "Dockerfile"


def test_env_file_is_optional(api):
    assert {"path": ".env", "required": False} in api["env_file"]


def test_container_overrides_are_valid_settings(api):
    env = {k: str(v) for k, v in api["environment"].items()}
    assert not {k for k in env if k.lower() not in Settings.model_fields}
    settings = Settings(**{k.lower(): v for k, v in env.items()})
    assert settings.api_host == "0.0.0.0" and settings.api_port == 8000 and settings.api_reload is False
    assert settings.app_env == "prod" and settings.llm_cache_mode == "off"
    assert settings.checkpointer == "sqlite:/data/checkpoints.sqlite"


def _is_path_field(name: str) -> bool:
    annotation = Settings.model_fields[name].annotation
    return annotation is Path or Path in typing.get_args(annotation)


def test_compose_reapplies_the_image_paths_and_agrees_with_the_dockerfile(api, image_env):
    """A host `.env` path (``CACHE_DIR=C:\\...``, a relative folder) must never reach the container, and the
    values compose forces must be the image's own defaults, not a second, drifting configuration."""
    env = {k: str(v) for k, v in api["environment"].items()}
    image_paths = {k for k in image_env if k.lower() in Settings.model_fields and _is_path_field(k.lower())}
    assert image_paths, "expected the image to set its data/cache paths explicitly"
    assert image_paths <= set(env), image_paths - set(env)
    shared = set(env) & set(image_env)
    assert {k: env[k] for k in shared} == {k: image_env[k] for k in shared}


def test_no_secrets_in_the_compose_file(api):
    for key in api.get("environment", {}):
        assert not any(s in key.upper() for s in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "SERVICE_ROLE"))


def test_sqlite_checkpointer_lives_on_a_named_volume(compose, api):
    db = PurePosixPath(api["environment"]["CHECKPOINTER"].removeprefix("sqlite:"))
    mounts = dict(v.split(":", 1)[::-1] for v in api["volumes"])  # target -> source
    target = next(t for t in mounts if db.is_relative_to(t))
    assert mounts[target] in compose["volumes"]


def test_publishes_the_api_port_on_loopback(api):
    assert any(p.startswith("127.0.0.1:") and p.endswith(":8000") for p in api["ports"])


def test_hardening(api):
    assert "no-new-privileges:true" in api["security_opt"]
    assert api["cap_drop"] == ["ALL"]


# --- the real Compose CLI (parses and interpolates locally; no daemon needed) --------------------
def _docker_compose(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI not installed")
    proc = subprocess.run(
        ["docker", "compose", *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0 and "is not a docker command" in proc.stderr:
        pytest.skip("docker compose v2 plugin not installed")
    return proc


def _resolved(tmp_path: Path, dotenv: str | None) -> dict:
    """``docker compose config`` of a copy of our file in an isolated folder (optionally with a `.env`)."""
    shutil.copyfile(COMPOSE_FILE, tmp_path / "docker-compose.yml")
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    proc = _docker_compose("config", "--format", "json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["services"]["api"]


def test_docker_compose_accepts_the_repo_file():
    # --quiet prints nothing, so values from a developer's local .env never reach the test log.
    proc = _docker_compose("-f", str(COMPOSE_FILE), "config", "--quiet", cwd=REPO_ROOT)
    assert proc.returncode == 0, proc.stderr


def test_docker_compose_runs_without_a_dotenv(tmp_path, api):
    service = _resolved(tmp_path, dotenv=None)
    assert service["environment"] == {k: str(v) for k, v in api["environment"].items()}
    (port,) = service["ports"]
    assert (port["host_ip"], str(port["published"]), port["target"]) == ("127.0.0.1", "8000", 8000)
    assert [(v["type"], v["source"], v["target"]) for v in service["volumes"]] == [
        ("volume", "checkpoints", "/data")
    ]


# What the container must run with whatever the host `.env` says (written out, not read from the file
# under test, so deleting an override from docker-compose.yml fails here).
CONTAINER_VALUES = {
    "APP_ENV": "prod",
    "LLM_CACHE_MODE": "off",
    "API_HOST": "0.0.0.0",
    "API_PORT": "8000",
    "CHECKPOINTER": "sqlite:/data/checkpoints.sqlite",
    "CACHE_DIR": "/data/cache",
    "SAMPLE_DATA_DIR": "/app/data/sample",
}


def test_container_values_beat_a_host_style_dotenv(tmp_path):
    """`.env` is written for the host (API_HOST=127.0.0.1, rw cache ...). Compose must keep the container
    values -- with API_HOST=127.0.0.1 the published port would never answer -- and pass the rest through."""
    host_env = {
        "APP_ENV": "dev",
        "LLM_CACHE_MODE": "rw",
        "API_HOST": "127.0.0.1",
        "API_PORT": "8001",
        "CHECKPOINTER": "memory",
        "CACHE_DIR": "C:\\Users\\me\\hospital-agent\\.cache",
        "SAMPLE_DATA_DIR": "data/sample",
        "LOG_LEVEL": "DEBUG",
        "HOST_PORT": "8081",
    }
    service = _resolved(tmp_path, dotenv="".join(f"{k}={v}\n" for k, v in host_env.items()))
    env = service["environment"]
    assert {k: env[k] for k in CONTAINER_VALUES} == CONTAINER_VALUES
    assert env["LOG_LEVEL"] == "DEBUG"  # everything compose does not force still comes from .env
    (port,) = service["ports"]
    assert (port["host_ip"], str(port["published"]), port["target"]) == ("127.0.0.1", "8081", 8000)


def test_the_shipped_env_example_works_as_the_compose_dotenv(tmp_path, monkeypatch):
    """`cp .env.example .env && docker compose up`: Compose parses it (JSON list values included), keeps the
    container values, and the process environment it produces is a valid, keyless, memory-backed Settings."""
    service = _resolved(tmp_path, dotenv=(REPO_ROOT / ".env.example").read_text(encoding="utf-8"))
    env = service["environment"]
    assert {k: env[k] for k in CONTAINER_VALUES} == CONTAINER_VALUES
    # Read it the way the container does: as process environment variables (complex values are JSON there),
    # with nothing from the developer's own shell (e.g. an exported OPENAI_API_KEY) mixed in.
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings = Settings()
    assert not settings.llm_enabled and settings.resolved_data_backend == "memory"
    assert (settings.api_host, settings.api_port, settings.app_env) == ("0.0.0.0", 8000, "prod")

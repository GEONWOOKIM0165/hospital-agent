"""GitHub Actions workflow: parses, uses only pre-cutoff actions, runs lint + offline tests + eval gate."""

from __future__ import annotations

import re

import pytest
import yaml

from tests.devops.dockertools import CI_WORKFLOW, COMPOSE_FILE

# Actions/majors that existed by the 2025-09-30 tech cutoff.
ALLOWED_ACTIONS = {"actions/checkout@v4", "actions/setup-python@v5", "astral-sh/setup-uv@v6"}


@pytest.fixture(scope="module")
def text() -> str:
    return CI_WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def workflow(text) -> dict:
    return yaml.safe_load(text)


def _steps(workflow):
    for job in workflow["jobs"].values():
        yield from job["steps"]


def _run_script(job) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_triggers_on_push_and_pull_request(workflow):
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` key as True
    assert {"push", "pull_request"} <= set(triggers)


def test_read_only_token_and_no_secrets(workflow, text):
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in text


def test_only_pre_cutoff_actions(workflow):
    used = {step["uses"] for step in _steps(workflow) if "uses" in step}
    assert used <= ALLOWED_ACTIONS, used - ALLOWED_ACTIONS


def test_python_311_and_a_pinned_uv(workflow):
    steps = list(_steps(workflow))
    python = [s for s in steps if s.get("uses", "").startswith("actions/setup-python")]
    assert python and all(str(s["with"]["python-version"]) == "3.11" for s in python)
    uv = [s for s in steps if s.get("uses", "").startswith("astral-sh/setup-uv")]
    assert uv and all(re.fullmatch(r"\d+\.\d+\.\d+", str(s["with"]["version"])) for s in uv)


def test_test_job_installs_from_the_lock_then_lints_tests_and_gates_on_eval(workflow):
    script = _run_script(workflow["jobs"]["test"])
    ordered = [
        "uv pip install --system -r requirements.lock.txt",
        "uv pip install --system -e . --no-deps",
        "ruff check .",
        "python -m pytest",
        "python -m dev.eval --mode replay --stage all --check",
    ]
    positions = [script.find(cmd) for cmd in ordered]
    assert -1 not in positions, dict(zip(ordered, positions, strict=True))
    assert positions == sorted(positions)
    # pyproject addopts deselect live tests; the workflow must not re-enable them
    assert "-m live" not in script and "not live" not in script


def test_docker_job_builds_runs_and_health_checks_the_image(workflow):
    script = _run_script(workflow["jobs"]["docker"])
    assert "docker compose config --quiet" in script
    assert "docker build" in script
    assert "{{.State.Health.Status}}" in script and "healthy" in script
    assert "/server_state_check" in script and "/chat" in script
    assert "id -u" in script  # non-root at run time


def test_health_wait_stops_when_the_container_dies(workflow):
    script = _run_script(workflow["jobs"]["docker"])
    assert "{{.State.Status}}" in script and '"$state" != running' in script


def test_docker_job_exercises_the_compose_stack(workflow):
    """Compose is what users run: optional .env read, container values kept, SQLite volume persistent."""
    script = _run_script(workflow["jobs"]["docker"])
    image = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))["services"]["api"]["image"]
    assert f"docker tag hospital-agent:ci {image}" in script  # --no-build reuses the image built above
    assert script.count("docker compose up --detach --no-build --wait") == 2  # before and after restart
    assert "docker compose restart api" in script
    # the throwaway .env carries a host-style API_HOST that compose must override, and the admin token
    # the /sessions/info check authenticates with
    dotenv = re.search(r"printf '([^']*)' > \.env", script)
    assert dotenv and "API_HOST=127.0.0.1" in dotenv.group(1)
    token = re.search(r"ADMIN_TOKEN=([^\\\s]+)", dotenv.group(1)).group(1)
    assert f"X-Admin-Token: {token}" in script and "/sessions/info/$sid" in script


def test_every_job_has_a_timeout(workflow):
    assert all(job.get("timeout-minutes") for job in workflow["jobs"].values())

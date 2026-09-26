"""GitHub Actions workflow: parses, uses only pre-cutoff actions, runs lint + offline tests + eval gate."""

from __future__ import annotations

import re

import pytest
import yaml

from main.config import REPO_ROOT
from tests.devops.dockertools import CI_WORKFLOW, COMPOSE_FILE, DOCKERFILE

# Every action is pinned to the commit of a release published before the 2025-09-30 tech cutoff.
# A floating tag (``@v4``) follows later backports: checkout@v4 resolved to a 2026 commit.
# Verified with the GitHub API (release published_at / tag commit date):
PINNED_ACTIONS = {
    "actions/checkout": ("08eba0b27e820071cde6df949e0beb9ba4906955", "v4.3.0"),  # 2025-08-11
    "actions/setup-python": ("a26af69be951a213d495a4c3e4e4022e16d87065", "v5.6.0"),  # 2025-04-24
    "astral-sh/setup-uv": ("b75a909f75acd358c2196fb9a5f1299a9a8868a4", "v6.7.0"),  # 2025-09-14
}
# Last 3.11 release before the cutoff (2025-06-03; 3.11.14 is from 2025-10-09). "3.11" would pick
# the newest 3.11.x in the runner manifest, i.e. a post-cutoff interpreter.
PYTHON_VERSION = "3.11.13"
USES_LINE = re.compile(
    r"^\s*(?:-\s+)?uses:\s*(?P<action>[\w.-]+/[\w.-]+)@(?P<ref>\S+)\s*(?:#\s*(?P<comment>\S+))?\s*$"
)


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


def test_actions_are_pinned_to_pre_cutoff_release_commits(workflow, text):
    used = [step["uses"] for step in _steps(workflow) if "uses" in step]
    assert used and {u.split("@")[0] for u in used} <= set(PINNED_ACTIONS)
    lines = [m for m in map(USES_LINE.match, text.splitlines()) if m]
    assert len(lines) == len(used)  # every `uses:` line is in the pinned form
    for m in lines:
        sha, version = PINNED_ACTIONS[m["action"]]
        assert m["ref"] == sha, f"{m['action']} must be pinned to the {version} commit, not {m['ref']!r}"
        assert m["comment"] == version  # the human-readable version rides along as a comment


def test_python_is_the_pinned_pre_cutoff_311_everywhere(workflow):
    steps = list(_steps(workflow))
    python = [s for s in steps if s.get("uses", "").startswith("actions/setup-python")]
    assert python and all(str(s["with"]["python-version"]) == PYTHON_VERSION for s in python)
    # the same interpreter as the Docker image and `uv venv` (which reads .python-version)
    assert (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip() == PYTHON_VERSION
    docker_arg = re.search(
        r"^ARG PYTHON_VERSION=(\S+)$", DOCKERFILE.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert docker_arg and docker_arg.group(1) == PYTHON_VERSION


def test_uv_is_pinned_to_a_pre_cutoff_release(workflow):
    uv = [s for s in _steps(workflow) if s.get("uses", "").startswith("astral-sh/setup-uv")]
    # uv 0.8.22: released 2025-09-23
    assert uv and all(str(s["with"]["version"]) == "0.8.22" for s in uv)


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

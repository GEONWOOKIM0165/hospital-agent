"""What the image would actually run, rebuilt offline from the Dockerfile's own instructions.

The daemon is not part of the offline suite, so the two things a real ``docker build``/``run`` proves are
replayed here with the same inputs:

* the builder stage's ``pip install --no-deps --no-build-isolation .`` -- a wheel built by the pinned
  setuptools from exactly the files the ``.dockerignore`` lets into the build context (a data file the
  editable dev install finds but the wheel leaves out would only crash inside the container);
* the runtime stage -- ``/app`` holding only what the stage copies, ``/data`` writable, the image ``ENV``
  plus the compose overrides -- serving the checks the CI ``docker`` job runs (HEALTHCHECK, degraded
  health, ``/chat``, conversations surviving a restart on the SQLite checkpointer).
"""

from __future__ import annotations

import io
import shutil
import socket
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from collections.abc import Iterator
from email.parser import Parser
from pathlib import Path, PurePosixPath

import pytest
import yaml
from fastapi.testclient import TestClient

from main.config import REPO_ROOT, Settings
from main.server.main import create_app
from tests.devops.dockertools import (
    COMPOSE_FILE,
    DockerIgnore,
    Instruction,
    env_of,
    healthcheck_code,
    load_dockerfile,
    split_stages,
    strip_options,
)

STAGES = split_stages(load_dockerfile())
BUILDER, RUNTIME = STAGES[0], STAGES[-1]
PACKAGES = ("main", "rag_doctor_agent")
ADMIN_TOKEN = "devops-test-admin-token"
CI_SMOKE_MESSAGE = "진료시간 알려주세요"  # the message the CI docker job posts to /chat


def _copies(stage: list[Instruction]) -> list[tuple[list[str], str]]:
    """``COPY`` instructions from the build context (not ``--from``) as (sources, destination)."""
    out = []
    for ins in stage:
        if ins.keyword == "COPY" and "--from=" not in ins.args:
            *sources, dest = strip_options(ins.args).split()
            out.append((sources, dest))
    return out


@pytest.fixture(scope="module")
def build_context(tmp_path_factory) -> Path:
    """A copy of exactly the files ``docker build .`` would send to the daemon."""
    root = tmp_path_factory.mktemp("context")
    for rel in DockerIgnore.load().context_files():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    return root


def _copy_into(context: Path, sources: list[str], dest: Path) -> None:
    """Docker ``COPY`` semantics for our cases: one directory -> its contents at ``dest``; files -> into ``dest``."""
    if len(sources) == 1 and (context / sources[0]).is_dir():
        shutil.copytree(context / sources[0], dest, dirs_exist_ok=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    for src in sources:
        path = context / src
        if path.is_dir():
            shutil.copytree(path, dest / path.name, dirs_exist_ok=True)
        else:
            shutil.copy2(path, dest / path.name)


# ---------------------------------------------------------------------------------------------
# Builder stage: the wheel `pip install --no-deps --no-build-isolation .` would install
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wheel(build_context, tmp_path_factory) -> Iterator[zipfile.ZipFile]:
    src = tmp_path_factory.mktemp("src")  # the builder's WORKDIR /src
    for sources, dest in _copies(BUILDER):
        _copy_into(build_context, sources, src / dest.removeprefix("./").rstrip("/"))
    out = tmp_path_factory.mktemp("dist")
    # --no-build-isolation => the already installed (lock-pinned) setuptools backend, no network.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools import build_meta as b; print(b.build_wheel(sys.argv[1]))",
            str(out),
        ],
        cwd=src,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    (built,) = out.glob("*.whl")
    with zipfile.ZipFile(built) as archive:
        yield archive


def _is_documentation(rel: str) -> bool:
    name = PurePosixPath(rel).name
    return name.endswith(".md") or (name.startswith("requirements") and name.endswith(".txt"))


def test_wheel_ships_every_package_file_of_the_build_context(build_context, wheel):
    shipped = set(wheel.namelist())
    context = {
        path.relative_to(build_context).as_posix()
        for top in PACKAGES
        for path in (build_context / top).rglob("*")
        if path.is_file()
    }
    missing = sorted(rel for rel in context if rel not in shipped and not _is_documentation(rel))
    assert not missing, f"in the build context but not installed into the image: {missing}"
    # the files the app opens by path next to its modules
    assert {
        "main/nlu/lexicon.yaml",
        "main/safety/red_flags.yaml",
        "rag_doctor_agent/main/config/rules.yaml",
        "main/server/main.py",
    } <= shipped


def test_wheel_contains_no_tests_dev_tooling_or_caches(wheel):
    tops = {name.split("/", 1)[0] for name in wheel.namelist()}
    dist_info = {t for t in tops if t.endswith(".dist-info")}
    assert len(dist_info) == 1 and tops - dist_info == set(PACKAGES), tops
    assert not [n for n in wheel.namelist() if "__pycache__" in n or n.endswith((".pyc", ".sqlite", ".env"))]


def test_wheel_metadata_requires_exactly_the_pyproject_dependencies(wheel):
    """``pip check`` in the builder validates the installed set against these ``Requires-Dist`` lines."""
    (meta_name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
    meta = Parser().parsestr(wheel.read(meta_name).decode("utf-8"))
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    assert (meta["Name"], meta["Version"]) == (project["name"], project["version"])
    runtime = sorted(
        r.replace(" ", "") for r in meta.get_all("Requires-Dist") if "extra==" not in r.replace(" ", "")
    )
    assert runtime == sorted(d.replace(" ", "") for d in project["dependencies"])


# ---------------------------------------------------------------------------------------------
# Runtime stage: the image ENV + compose overrides, in a stand-in container filesystem
# ---------------------------------------------------------------------------------------------
_REAL_CONNECT = socket.socket.connect  # captured at import, before the root conftest patches it


@pytest.fixture(autouse=True)
def _allow_loopback(monkeypatch):
    """TestClient's event loop needs a loopback socketpair on Windows; everything else stays blocked."""
    blocked = socket.socket.connect
    real = _REAL_CONNECT

    def connect(self, address):
        if isinstance(address, tuple) and address and address[0] in {"127.0.0.1", "::1", "localhost"}:
            return real(self, address)
        return blocked(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


def _container_env() -> dict[str, str]:
    """What the process sees under `docker compose up`: image ENV, then compose `environment` on top."""
    env = {k: v for k, v in env_of(RUNTIME).items() if k.lower() in Settings.model_fields}
    compose = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    env.update({k: str(v) for k, v in compose["services"]["api"]["environment"].items()})
    return env


@pytest.fixture
def container_settings(build_context, tmp_path, monkeypatch) -> Settings:
    workdir = next(ins.args for ins in RUNTIME if ins.keyword == "WORKDIR")
    app_root, data_root = tmp_path / "app", tmp_path / "data"
    for sources, dest in _copies(RUNTIME):
        _copy_into(build_context, sources, app_root / dest.removeprefix("./").rstrip("/"))
    data_root.mkdir()
    roots = {workdir: app_root, "/data": data_root}

    def to_host(value: str) -> str:
        if value.startswith("sqlite:"):
            return "sqlite:" + to_host(value.removeprefix("sqlite:"))
        for prefix, root in roots.items():
            if value == prefix or value.startswith(prefix + "/"):
                return str(root) + value[len(prefix) :]
        return value

    monkeypatch.chdir(app_root)  # WORKDIR: the working directory of `python -m main.server.main`
    # The process environment of the container, and nothing else: no keys, as in CI (a developer's exported
    # OPENAI_API_KEY and friends are removed), plus the admin token the CI compose step writes to `.env`.
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    for key, value in _container_env().items():
        monkeypatch.setenv(key, to_host(value))
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN_TOKEN)
    return Settings()


def _healthcheck_exit_code(monkeypatch, served: TestClient) -> int:
    """Run the Dockerfile's HEALTHCHECK code with urllib routed to the in-process app."""
    seen = []

    def urlopen(url, timeout=None):
        seen.append(url)
        response = served.get("/" + url.split("/", 3)[3])
        response.raise_for_status()
        return io.BytesIO(response.content)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("API_PORT", _container_env()["API_PORT"])
    with pytest.raises(SystemExit) as exc:
        exec(compile(healthcheck_code(RUNTIME), "<healthcheck>", "exec"), {})
    assert seen == [f"http://127.0.0.1:{_container_env()['API_PORT']}/server_state_check"]
    return exc.value.code


def test_container_configuration_passes_the_ci_smoke_checks(container_settings, monkeypatch):
    assert container_settings.app_env == "prod" and container_settings.llm_cache_mode == "off"
    with TestClient(create_app(container_settings, configure_logging=False)) as client:
        assert _healthcheck_exit_code(monkeypatch, client) == 0

        health = client.get("/server_state_check").json()
        assert (health["status"], health["mode"], health["data_backend"]) == ("healthy", "degraded", "memory")

        chat = client.post("/chat", json={"message": CI_SMOKE_MESSAGE})
        body = chat.json()
        assert chat.status_code == 200 and body["success"] is True and body["response"], body


def test_conversations_survive_a_restart_on_the_sqlite_volume(container_settings, tmp_path):
    """The CI compose step: chat, restart the service, the admin route still finds the session."""
    assert container_settings.checkpointer.startswith("sqlite:")
    with TestClient(create_app(container_settings, configure_logging=False)) as client:
        first = client.post("/chat", json={"message": CI_SMOKE_MESSAGE}).json()
    session_id = first["session_id"]
    database = Path(container_settings.checkpointer.removeprefix("sqlite:"))
    assert database.is_file() and database.is_relative_to(tmp_path / "data")

    with TestClient(create_app(container_settings, configure_logging=False)) as client:
        info = client.get(f"/sessions/info/{session_id}", headers={"X-Admin-Token": ADMIN_TOKEN})
        unknown = client.get("/sessions/info/not-a-session", headers={"X-Admin-Token": ADMIN_TOKEN})
    assert info.status_code == 200 and info.json()["session_id"] == session_id
    assert unknown.status_code == 404


def test_nothing_is_written_outside_data(container_settings, tmp_path):
    """`/app` is root-owned in the image; only `/data` (the volume) is writable for the app user."""
    app_root = tmp_path / "app"
    before = sorted(p.relative_to(app_root).as_posix() for p in app_root.rglob("*"))
    with TestClient(create_app(container_settings, configure_logging=False)) as client:
        assert client.post("/chat", json={"message": CI_SMOKE_MESSAGE}).json()["success"] is True
    after = sorted(p.relative_to(app_root).as_posix() for p in app_root.rglob("*"))
    assert after == before
    assert any(p.is_file() for p in (tmp_path / "data").rglob("*"))  # the checkpointer wrote here instead

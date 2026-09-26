"""The Docker build context: the matcher itself first, then what our ``.dockerignore`` lets through."""

from __future__ import annotations

import pytest

from main.config import REPO_ROOT
from tests.devops.dockertools import DockerIgnore, load_dockerfile, split_stages, strip_options


# --- the measuring tool: Docker's documented .dockerignore semantics ---------------------------
@pytest.mark.parametrize(
    ("rules", "path", "excluded"),
    [
        # examples from the Docker docs
        ("*/temp*", "somedir/temporary.txt", True),
        ("*/temp*", "temp.txt", False),  # anchored at the root: '*' must consume one directory
        ("*/*/temp*", "somedir/subdir/temporary.txt", True),
        ("temp?", "tempa", True),
        ("temp?", "temp", False),
        ("**/*.go", "a/b/c.go", True),
        ("**/*.go", "c.go", True),
        ("*.md\n!README.md", "README.md", False),
        ("*.md\n!README.md", "CHANGES.md", True),
        # a pattern matching a parent directory excludes everything below it
        ("archive", "archive/v1/main/server/main.py", True),
        ("archive", "archive_notes.txt", False),
        # last matching line wins; an exception can re-include a nested folder
        ("*\n!data/sample", "data/sample/doctors.json", False),
        ("*\n!data/sample", "data/other.csv", True),
        ("*\n!main\n**/__pycache__", "main/nlu/__pycache__/x.pyc", True),
        ("*\n!main\n**/__pycache__", "main/nlu/lexicon.yaml", False),
        # '*' and '?' never cross '/', character classes work
        ("*.pyc", "pkg/x.pyc", False),
        ("**/*.py[cod]", "pkg/x.pyo", True),
        ("# comment\n\n  ./build/  ", "build/lib/x.py", True),
    ],
)
def test_matcher_follows_docker_semantics(rules, path, excluded):
    assert DockerIgnore.parse(rules).is_excluded(path) is excluded


def test_context_walk_prunes_but_honours_nested_exceptions(tmp_path):
    for rel in (
        "keep/a.py",
        "data/sample/d.json",
        "data/raw/x.csv",
        ".venv/lib/y.py",
        "keep/__pycache__/a.pyc",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x", encoding="utf-8")
    rules = DockerIgnore.parse("*\n!keep\n!data/sample\n**/__pycache__")
    assert rules.context_files(tmp_path) == ["data/sample/d.json", "keep/a.py"]


# --- our .dockerignore ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ignore() -> DockerIgnore:
    return DockerIgnore.load()


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "main/.env",
        ".venv/Lib/site-packages/x.py",
        ".cache/api_cache.sqlite",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/0.13.2/x",
        ".mypy_cache/3.11/main/config.data.json",
        ".git/HEAD",
        ".github/workflows/ci.yml",
        "archive/v1/chat_interface.py",
        "report/REPORT.pdf",
        "out/rag_test_result.json",
        "tests/conftest.py",
        "dev/eval/__init__.py",
        "dev/eval/cache/routing.jsonl",
        "docs/notes.md",
        "chat_session_20250930.json",
        "checkpoints.sqlite",
        "data/checkpoints.sqlite",
        "data/rag_index/index_meta.json",
        "main/__pycache__/config.cpython-311.pyc",
        "rag_doctor_agent/out/result.json",
        "rag_doctor_agent/tests/sample_input.json",
        "hospital_agent.egg-info/PKG-INFO",
        "chat_interface.py",
        "run.py",
    ],
)
def test_secrets_dev_tooling_and_artifacts_stay_out(ignore, path):
    assert ignore.is_excluded(path), path


def test_runtime_files_are_in_the_context(ignore):
    files = set(ignore.context_files())
    required = {
        "pyproject.toml",
        "requirements.lock.txt",
        "README.md",  # pyproject readme
        "LICENSE",  # pyproject license file
        "config/hospital.yaml",
        "data/sample/doctors.json",
    }
    assert required <= files


def test_every_package_module_and_data_file_is_in_the_context(ignore):
    """All importable modules + package data (``*.yaml``/``*.json``) of the shipped packages reach the build."""
    files = set(ignore.context_files())
    for top in ("main", "rag_doctor_agent"):
        for path in (REPO_ROOT / top).rglob("*"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if "__pycache__" in rel or rel.startswith(("rag_doctor_agent/tests/", "rag_doctor_agent/out/")):
                continue
            if path.suffix in {".py", ".yaml", ".json", ".jsonl"}:
                assert rel in files, rel


def test_every_dockerfile_copy_source_exists_in_the_context(ignore):
    files = ignore.context_files()
    for stage in split_stages(load_dockerfile()):
        for ins in stage:
            if ins.keyword != "COPY" or "--from=" in ins.args:
                continue
            *sources, _dest = strip_options(ins.args).split()
            for src in sources:
                assert any(f == src or f.startswith(src.rstrip("/") + "/") for f in files), src

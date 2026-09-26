"""The PEP 517 build environment is pinned, so an isolated ``pip install .`` stays pre-cutoff too."""

from __future__ import annotations

import re
import tomllib

from main.config import REPO_ROOT

# PyPI upload dates, checked against the 2025-09-30 tech cutoff. wheel 0.45.1 is the last release
# with no dependencies of its own (0.46 requires an unpinned ``packaging``).
PRE_CUTOFF_BUILD_REQUIREMENTS = {
    "setuptools": "80.9.0",  # 2025-05-27
    "wheel": "0.45.1",  # 2024-11-23
}
PIN = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>[0-9][0-9A-Za-z.]*)$")


def _build_system() -> dict:
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["build-system"]


def test_every_build_requirement_is_an_exact_pre_cutoff_pin():
    build = _build_system()
    assert build["build-backend"] == "setuptools.build_meta"
    pins = {}
    for requirement in build["requires"]:
        match = PIN.match(requirement)
        assert match, f"unpinned build requirement {requirement!r} resolves to today's release"
        pins[match["name"].lower()] = match["version"]
    assert pins == PRE_CUTOFF_BUILD_REQUIREMENTS


def test_isolated_builds_use_the_same_setuptools_as_the_lock():
    # The Docker image builds with the lock's setuptools (--no-build-isolation); pip/uv isolated
    # builds read [build-system]. Both must be the same backend version.
    lock = (REPO_ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    locked = re.search(r"^setuptools==(\S+)$", lock, re.MULTILINE)
    assert locked and locked.group(1) == PRE_CUTOFF_BUILD_REQUIREMENTS["setuptools"]

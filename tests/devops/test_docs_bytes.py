r"""Markdown docs contain no stray control bytes.

A path written from a Python string without escaping the backslash turns into a control byte:
``data\rag_index`` -> ``data`` + CR + ``ag_index``, ``Scripts\activate`` -> BEL + ``ctivate``. The
text then renders broken (or invisible), and the documented path/command is wrong.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from main.config import REPO_ROOT

CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|\r(?!\n)")  # tab, LF and CRLF are fine


def _docs() -> list[Path]:
    roots = [REPO_ROOT / "docs", REPO_ROOT / "rag_doctor_agent", REPO_ROOT / "dev", REPO_ROOT / "supabase"]
    found = set(REPO_ROOT.glob("*.md"))
    for root in roots:
        found.update(root.rglob("*.md") if root.is_dir() else ())
    # holdout evaluation material stays unread (blind split)
    return sorted(p for p in found if not any(part.startswith("holdout") for part in p.parts))


def test_the_doc_scan_covers_the_readmes():
    names = {p.relative_to(REPO_ROOT).as_posix() for p in _docs()}
    assert {"README.md", "rag_doctor_agent/README.md"} <= names


@pytest.mark.parametrize("doc", _docs(), ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_no_control_bytes(doc):
    data = doc.read_bytes()
    hits = [(m.start(), m.group()) for m in CONTROL.finditer(data)]
    context = [data[max(0, i - 20) : i + 10].decode("utf-8", "replace") for i, _ in hits[:3]]
    assert not hits, f"control bytes {hits[:3]} near {context}"

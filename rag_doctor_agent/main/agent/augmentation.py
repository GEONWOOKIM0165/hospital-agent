"""Title canonicalisation for the title-priority tie-breaker.

v1's symptom synonym dictionary (``SYMPTOM_CANON``) was fitted to one sample file; symptom
knowledge now lives in ``config/rules.yaml`` (``symptom_departments``, see ``symptoms.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

from .utils import normalize_text

TITLE_NORMALIZE: dict[str, tuple[str, ...]] = {
    "대표원장": ("대표원장", "대표", "ceo", "chief director"),
    "센터장": ("센터장", "center head", "director of center", "내과센터장", "신경센터장"),
    "부센터장": ("부센터장",),
    "교수": ("교수", "professor", "associate professor", "assistant professor"),
    "원장": ("원장", "director"),
    "부원장": ("부원장", "vice director"),
    "과장": ("과장",),
    "전문의": ("전문의", "board-certified"),
    "전임의": ("전임의", "fellow"),
    "임상강사": ("임상강사", "clinical instructor"),
}

# Longest alias first so "대표원장" is never read as "원장" and "부센터장" never as "센터장".
_ALIASES: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((normalize_text(alias), canon) for canon, aliases in TITLE_NORMALIZE.items() for alias in aliases),
        key=lambda pair: (-len(pair[0]), pair[0]),
    )
)


def canonical_title(title: str | None) -> str:
    text = normalize_text(title)
    if not text:
        return ""
    for alias, canon in _ALIASES:
        if text == alias:
            return canon
    for alias, canon in _ALIASES:
        if alias in text:
            return canon
    return (title or "").strip()


def title_rank(title: str | None, order: Sequence[str]) -> int:
    """Position in the configured title order; unknown titles sort after all known ones."""
    canon = canonical_title(title)
    order_canon = [canonical_title(t) for t in order]
    return order_canon.index(canon) if canon in order_canon else len(order_canon)

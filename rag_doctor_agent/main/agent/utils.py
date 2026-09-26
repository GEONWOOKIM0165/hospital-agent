"""Text helpers shared by retrieval, symptom matching and the admin-rule parser.

Korean attaches particles (조사) to nouns ("허리가", "무릎이"), so plain whitespace tokens never
match a doctor card that says "허리 통증". Two cheap, dependency-free tools fix that:
``strip_josa`` removes one trailing particle, and ``char_ngrams`` turns every word into character
bigrams so partial overlaps (compounds such as "허리디스크") still score in BM25.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Hashable, Iterable
from typing import TypeVar

H = TypeVar("H", bound=Hashable)

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), " ")
_WORD_RE = re.compile(r"[가-힣]+|[a-z]+")
_HANGUL_RE = re.compile(r"[가-힣]")

# One trailing particle is removed. Particles that are also frequent noun endings in this domain
# are deliberately absent: "과" (내과, 정형외과), "로" (피로), "의" (전문의).
JOSA: tuple[str, ...] = tuple(
    sorted(
        {
            "에서는", "에서도", "으로는", "으로도", "에서", "에게", "한테", "께서", "까지", "부터",
            "처럼", "보다", "이랑", "으로", "하고", "은", "는", "이", "가", "을", "를", "에", "도",
            "만", "랑", "와",
        },
        key=lambda j: (-len(j), j),
    )
)

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?82[-.\s]?0?|0)\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")
_RRN_RE = re.compile(r"(?<!\d)\d{6}[-\s]?[1-8]\d{6}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_LONG_DIGITS_RE = re.compile(r"\d{7,}")
PII_PLACEHOLDER = "[개인정보]"


def normalize_text(text: object) -> str:
    """NFKC, lower case, zero-width characters removed, whitespace collapsed."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).translate(_ZERO_WIDTH).lower()
    return " ".join(t.split())


def words(text: object) -> list[str]:
    """Hangul and Latin word tokens. Digits are dropped: dates and phone numbers are noise here."""
    return _WORD_RE.findall(normalize_text(text))


def strip_josa(word: str) -> str:
    for josa in JOSA:
        if len(word) > len(josa) and word.endswith(josa):
            return word[: -len(josa)]
    return word


def is_hangul(word: str) -> bool:
    return bool(_HANGUL_RE.match(word))


def char_ngrams(text: object, n: int = 2) -> list[str]:
    """Character n-grams per (particle-stripped) Hangul word; Latin words stay whole.

    Words shorter than ``n`` are kept as-is, so a standalone "목" only matches another
    standalone "목" and never the "목" inside "손목" or "목요일".
    """
    grams: list[str] = []
    for word in words(text):
        if not is_hangul(word):
            grams.append(word)
            continue
        stem = strip_josa(word)
        if len(stem) <= n:
            grams.append(stem)
        else:
            grams.extend(stem[i : i + n] for i in range(len(stem) - n + 1))
    return grams


def uniq(items: Iterable[H]) -> list[H]:
    """De-duplicate while keeping first-seen order (deterministic)."""
    return list(dict.fromkeys(items))


def clean_label(value: object) -> str:
    """Prefer the Hangul part of bilingual labels such as ``"정형외과|Orthopedics"``."""
    text = str(value or "").strip()
    if not text:
        return ""
    parts = [p.strip() for p in re.split(r"[|/]+", text) if p.strip()]
    if not parts:
        return text
    korean = [p for p in parts if _HANGUL_RE.search(p)]
    return korean[0] if korean else parts[0]


def scrub_pii(text: str, *, names: Iterable[str] = ()) -> str:
    """Mask phone numbers, resident-registration-like numbers, e-mails, long digit runs and given names.

    Applied to anything that leaves the process (LLM prompts); the recommendation itself never
    needs personal data.
    """
    out = _RRN_RE.sub(PII_PLACEHOLDER, text)
    out = _PHONE_RE.sub(PII_PLACEHOLDER, out)
    out = _EMAIL_RE.sub(PII_PLACEHOLDER, out)
    out = _LONG_DIGITS_RE.sub(PII_PLACEHOLDER, out)
    for name in names:
        name = (name or "").strip()
        if len(name) >= 2:
            out = out.replace(name, PII_PLACEHOLDER)
    return out

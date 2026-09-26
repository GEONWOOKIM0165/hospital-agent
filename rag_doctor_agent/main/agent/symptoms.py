"""Data-driven symptom → department map (``symptom_departments`` in ``config/rules.yaml``).

Replaces v1's two contradicting sources of truth (the hard-coded dict in
``main/agents/agent3_rag.py`` and ``SYMPTOM_CANON``) and their substring collisions
("목" ⊂ "손목"/"목요일", "위" ⊂ "위치", "등" ⊂ "등록").

Matching is word-level, not substring-level:

- A single-syllable word ("목", "등", "배") matches only a whole word after one particle is
  stripped ("목이" → "목"), and only when a symptom cue ("아파", "저려", "뻐근" ...) occurs in the
  same text: a lone syllable never triggers anything by itself.
- A longer word ("무릎", "디스크") may also match inside a compound ("무릎통증", "목디스크").
- A phrase ("잠 못", "속 쓰") matches consecutive words; words after the first match as prefixes
  so conjugations still hit ("잠을 못 자요"). A one-syllable later word is a very loose prefix
  ("위 아" would also match "위 아래로"), so the lexicon spells such stems out ("위 아프").
- ``exclude`` lists words that contain a term but mean something else ("자세히" ⊃ "자세").

Each matched entry votes once for its departments with its weights, scaled by ``1 + ln n`` for
``n`` distinct supporting sentences (the main complaint outweighs a side remark, repetition cannot
dominate) and by the source weight (background notes count less than the symptom list).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator

from .utils import JOSA, normalize_text, strip_josa, uniq, words


class SymptomEntry(BaseModel):
    label: str = Field(description="Canonical Korean symptom label shown to users, e.g. '무릎 통증'.")
    terms: list[str] = Field(default_factory=list)
    cued_terms: list[str] = Field(default_factory=list, description="Terms that also need a cue word.")
    cues: list[str] = Field(default_factory=list, description="Entry-specific cues (default: global cues).")
    departments: dict[str, float]
    expand: list[str] = Field(default_factory=list, description="Retrieval query expansions.")
    exclude: list[str] = Field(
        default_factory=list,
        description="Words that contain a term but mean something else ('자세히' ⊃ '자세'); matches inside them are ignored.",
    )

    @field_validator("cues")
    @classmethod
    def _cues_are_multi_syllable(cls, cues: list[str]) -> list[str]:
        return validate_cues(cues)

    @field_validator("exclude")
    @classmethod
    def _normalise_exclude(cls, words: list[str]) -> list[str]:
        return [w for w in (normalize_text(x).replace(" ", "") for x in words) if w]


def validate_cues(cues: Sequence[str]) -> list[str]:
    cleaned = [normalize_text(c).replace(" ", "") for c in cues if normalize_text(c)]
    short = [c for c in cleaned if len(c) < 2]
    if short:
        raise ValueError(f"symptom cues must have at least two syllables: {short}")
    return cleaned


@dataclass(frozen=True)
class _Term:
    text: str
    words: tuple[str, ...]
    cued: bool


@dataclass(frozen=True)
class _CompiledEntry:
    entry: SymptomEntry
    terms: tuple[_Term, ...]
    cues: tuple[str, ...]


class SymptomMatch(BaseModel):
    label: str
    term: str
    source: int = Field(description="Index of the input text that matched.")
    departments: dict[str, float]


class SymptomAnalysis(BaseModel):
    matches: list[SymptomMatch] = Field(default_factory=list)
    department_scores: dict[str, float] = Field(default_factory=dict)
    ranked_departments: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    expansions: list[str] = Field(default_factory=list)

    def labels_for_department(self, department: str) -> list[str]:
        return uniq(m.label for m in self.matches if department in m.departments)

    def sources_for_department(self, department: str) -> list[int]:
        return uniq(m.source for m in self.matches if department in m.departments)


def _compile_term(raw: str, *, force_cue: bool) -> _Term | None:
    parts = tuple(normalize_text(raw).split())
    if not parts:
        return None
    cued = force_cue or (len(parts) == 1 and len(parts[0]) == 1)
    return _Term(text=" ".join(parts), words=parts, cued=cued)


# When the word is a known one-syllable body part, anything after it must be a particle. Here
# "과/와/로/의" are safe to accept ("목과 어깨"), unlike in general stemming where "내과" or "피로"
# would be mangled.
_SHORT_WORD_SUFFIXES = frozenset(JOSA) | {"과", "로", "의", "쪽", "부분", "부위", "까지도", "이나", "나"}


Span = tuple[int, int]  # character offsets in the space-joined token string


def _first_word_span(term_word: str, token: str) -> tuple[int, int] | None:
    if len(term_word) == 1:
        ok = token == term_word or (token.startswith(term_word) and token[1:] in _SHORT_WORD_SUFFIXES)
        return (0, 1) if ok else None
    pos = token.find(term_word)
    return (pos, pos + len(term_word)) if pos >= 0 else None


def _next_word_matches(term_word: str, token: str) -> bool:
    return token.startswith(term_word) or strip_josa(token) == term_word


def _term_spans(term: _Term, tokens: Sequence[str], offsets: Sequence[int]) -> list[Span]:
    first, rest = term.words[0], term.words[1:]
    spans: list[Span] = []
    for i, token in enumerate(tokens):
        hit = _first_word_span(first, token)
        if hit is None or len(tokens) - i - 1 < len(rest):
            continue
        if all(_next_word_matches(w, tokens[i + 1 + j]) for j, w in enumerate(rest)):
            end = offsets[i] + hit[1] if not rest else offsets[i + len(rest)] + len(rest[-1])
            spans.append((offsets[i] + hit[0], end))
    return spans


def _contained(inner: Span, outer: Span) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1] and (outer[1] - outer[0]) > (inner[1] - inner[0])


def _token_at(span: Span, tokens: Sequence[str], offsets: Sequence[int]) -> str:
    for token, start in zip(tokens, offsets, strict=True):
        if start <= span[0] < start + len(token):
            return token
    return ""


class SymptomLexicon:
    def __init__(self, entries: Sequence[SymptomEntry], cues: Sequence[str]) -> None:
        self._global_cues = tuple(validate_cues(cues))
        compiled = []
        for entry in entries:
            terms = [_compile_term(t, force_cue=False) for t in entry.terms]
            terms += [_compile_term(t, force_cue=True) for t in entry.cued_terms]
            compiled.append(
                _CompiledEntry(
                    entry=entry,
                    terms=tuple(t for t in terms if t is not None),
                    cues=tuple(entry.cues) or self._global_cues,
                )
            )
        self._entries = tuple(compiled)

    @property
    def entries(self) -> tuple[SymptomEntry, ...]:
        return tuple(c.entry for c in self._entries)

    def analyze(
        self,
        texts: Sequence[str],
        *,
        known_departments: Collection[str] | None = None,
        department_weights: Mapping[str, float] | None = None,
        source_weights: Sequence[float] | None = None,
    ) -> SymptomAnalysis:
        """Match every entry against every text; score departments by the matched entries' weights.

        ``known_departments`` limits the result to departments that exist in the roster, so a map
        written for a larger hospital never points at a department nobody can book.
        ``source_weights`` (default 1.0 each) lets background text (history, notes) count less than
        the chief complaint; query expansions are taken only from entries backed by a full-weight text.
        """
        weights = department_weights or {}
        src_w = [float(source_weights[i]) if source_weights and i < len(source_weights) else 1.0
                 for i in range(len(texts))]
        matches: list[SymptomMatch] = []
        # entry index -> distinct input texts that support it (first-match order is kept)
        support: dict[int, list[int]] = {}
        for source, text in enumerate(texts):
            for idx, term in self._match_text(text):
                compiled = self._entries[idx]
                departments = {
                    d: w
                    for d, w in compiled.entry.departments.items()
                    if w > 0 and (known_departments is None or d in known_departments)
                }
                matches.append(
                    SymptomMatch(label=compiled.entry.label, term=term, source=source, departments=departments)
                )
                support.setdefault(idx, []).append(source)

        # Each entry counts once; several *different* sentences describing the same complaint add
        # sub-linearly (1 + ln n), so the main complaint outweighs a one-off side remark
        # ("어지러워요" x5 vs "구토감도 있어요" x1) without letting repetition dominate.
        matched_entries = [self._entries[i] for i in support]
        entry_weight = {idx: max(src_w[s] for s in sources) for idx, sources in support.items()}
        scores: dict[str, float] = {}
        order: dict[str, int] = {}
        for idx, sources in support.items():
            compiled = self._entries[idx]
            strength = entry_weight[idx] * (1.0 + math.log(len(set(sources))))
            for dept, w in compiled.entry.departments.items():
                if w <= 0 or (known_departments is not None and dept not in known_departments):
                    continue
                scores[dept] = scores.get(dept, 0.0) + w * strength * float(weights.get(dept, 1.0))
                order.setdefault(dept, len(order))
        ranked = sorted((d for d in scores if scores[d] > 0), key=lambda d: (-scores[d], order[d]))
        return SymptomAnalysis(
            matches=matches,
            department_scores={d: round(scores[d], 6) for d in ranked},
            ranked_departments=ranked,
            labels=uniq(c.entry.label for c in matched_entries),
            expansions=uniq(
                x for idx in support if entry_weight[idx] >= 1.0 for x in self._entries[idx].entry.expand
            ),
        )

    def _match_text(self, text: str) -> list[tuple[int, str]]:
        """``(entry index, matched term)`` for one text, after longest-match suppression.

        A term whose span lies strictly inside a longer matched term of *another* entry is dropped:
        in "척추측만증" the specific "척추측만" (자세·체형) wins over the generic "척추" (척추·디스크).
        """
        tokens = words(text)
        if not tokens:
            return []
        offsets = [0]
        for token in tokens[:-1]:
            offsets.append(offsets[-1] + len(token) + 1)
        candidates: list[tuple[int, str, Span]] = []
        for idx, compiled in enumerate(self._entries):
            has_cue: bool | None = None
            for term in compiled.terms:
                spans = _term_spans(term, tokens, offsets)
                if compiled.entry.exclude:
                    spans = [
                        s for s in spans
                        if not any(x in _token_at(s, tokens, offsets) for x in compiled.entry.exclude)
                    ]
                if not spans:
                    continue
                if term.cued:
                    if has_cue is None:
                        has_cue = any(cue in token for token in tokens for cue in compiled.cues)
                    if not has_cue:
                        continue
                candidates.extend((idx, term.text, span) for span in spans)
        survivors: dict[int, str] = {}
        for idx, term_text, span in candidates:
            if idx in survivors:
                continue
            if any(other != idx and _contained(span, o_span) for other, _, o_span in candidates):
                continue
            survivors[idx] = term_text
        return sorted(survivors.items())

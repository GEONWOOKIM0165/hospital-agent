"""Deterministic emergency red-flag screener (runs before any routing or booking).

Design
- Phrase-level, data-driven: every pattern, co-occurrence rule, category label and negation morpheme
  lives in ``red_flags.yaml``. This module only normalises text, finds signal hits and applies rules.
- Spacing-insensitive: all whitespace is removed before matching ("숨이안쉬어져요" == "숨이 안 쉬어져요").
- Conservative negation: a hit is dropped only when a negator follows *immediately* (a few bound
  morphemes such as 은/는/지/적은), e.g. "기절한 적은 없어요". An unrelated question later in the
  message ("괜찮을까요?") never cancels an emergency, because missing one is worse than a false alarm.
- "Resolved" hits ("피는 멈췄어요", "쓰러졌는데 의식은 있어요") and known/chronic deficits without an
  acute-onset cue ("뇌졸중 후유증으로 발음이 어눌해요") downgrade their rule to a caution.
- Deterministic and offline; no LLM. The optional router signal is merged with
  :func:`escalate_if_router_flagged`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

SafetyLevel = Literal["emergency", "crisis", "caution", "none"]
RuleLevel = Literal["emergency", "crisis", "caution"]
HitStatus = Literal["active", "negated", "resolved", "baseline"]

DEFAULT_LEXICON = Path(__file__).with_name("red_flags.yaml")
ROUTER_CATEGORY = "router_flagged"

# emergency outranks crisis: an overdose with suicidal intent needs 119 first (the message adds 109).
_SEVERITY: dict[str, int] = {"none": 0, "caution": 1, "crisis": 2, "emergency": 3}
_FRAGMENT_REF = re.compile(r"<<(\w+)>>")
_INVISIBLE = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"}  # zero-width chars, soft hyphen
_CLAUSE_END = re.compile(r"[.!。\n]")


class SafetyAssessment(BaseModel):
    """Result of screening one user message."""

    level: SafetyLevel = "none"
    category: str | None = None  # id of the deciding category (see red_flags.yaml `categories`)
    matched: list[str] = Field(default_factory=list)  # matched phrases as written by the user
    # categories behind the decision, priority order: for a red flag every emergency category and then
    # every crisis one (so an overdose with suicidal intent keeps suicide_self_harm); else every caution one
    categories: list[str] = Field(default_factory=list)

    @property
    def is_red_flag(self) -> bool:
        """Emergency or crisis: the graph must short-circuit to the fixed safety message."""
        return self.level in ("emergency", "crisis")

    @property
    def allows_booking(self) -> bool:
        return self.level in ("caution", "none")


# ---------------------------------------------------------------------------------------------------
# Lexicon schema (validated once at load time)
# ---------------------------------------------------------------------------------------------------
class CategorySpec(BaseModel):
    label: str
    advice: list[str] = Field(default_factory=list)
    watch_for: str | None = None  # "...하면" clause used by the caution note


class SignalSpec(BaseModel):
    label: str
    patterns: list[str] = Field(min_length=1)
    veto: list[str] = Field(default_factory=list)
    resolved_by: list[str] = Field(default_factory=list)
    baseline_by: list[str] = Field(default_factory=list)


class RuleSpec(BaseModel):
    category: str
    level: RuleLevel
    all_of: list[list[str]] = Field(min_length=1)


class NegationSpec(BaseModel):
    connectors: str
    links: str
    cues: str
    contrast_after: str
    question_after: str
    definition_after: str = ""


class LexiconSpec(BaseModel):
    version: int = 1
    fragments: dict[str, str] = Field(default_factory=dict)
    acute_markers: str = ""
    negation: NegationSpec
    categories: dict[str, CategorySpec]
    signals: dict[str, SignalSpec]
    rules: list[RuleSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _references_exist(self) -> LexiconSpec:
        for rule in self.rules:
            if rule.category not in self.categories:
                raise ValueError(f"rule category {rule.category!r} has no entry in `categories`")
            for group in rule.all_of:
                if not group:
                    raise ValueError(f"empty signal group in rule {rule.category!r}")
                unknown = [s for s in group if s not in self.signals]
                if unknown:
                    raise ValueError(f"rule {rule.category!r} references unknown signals {unknown}")
        return self


# ---------------------------------------------------------------------------------------------------
# Compiled form
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Signal:
    id: str
    label: str
    patterns: tuple[re.Pattern[str], ...]
    vetoes: tuple[re.Pattern[str], ...]
    resolved_by: tuple[re.Pattern[str], ...]
    baseline_by: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class _Rule:
    index: int
    category: str
    level: RuleLevel
    groups: tuple[frozenset[str], ...]

    def satisfied_by(self, signals: set[str]) -> bool:
        return all(group & signals for group in self.groups)


@dataclass(frozen=True)
class Hit:
    """One signal occurrence in the normalised text (exposed for debugging/evaluation)."""

    signal: str
    start: int
    end: int
    surface: str
    status: HitStatus


def normalize(text: str) -> tuple[str, str, list[int]]:
    """Return ``(nfkc_text, compact, index)``: ``compact`` has no whitespace, ``index[i]`` maps back."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(nfkc):
        if ch.isspace() or ch in _INVISIBLE:
            continue
        chars.append(ch)
        index.append(i)
    return nfkc, "".join(chars), index


def _expand(pattern: str, fragments: dict[str, str]) -> str:
    def repl(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in fragments:
            raise ValueError(f"unknown fragment <<{name}>> in pattern {pattern!r}")
        return f"(?:{fragments[name]})"

    return _FRAGMENT_REF.sub(repl, pattern)


def _compile_all(
    patterns: Iterable[str], fragments: dict[str, str], where: str
) -> tuple[re.Pattern[str], ...]:
    compiled = []
    for raw in patterns:
        try:
            compiled.append(re.compile(_expand(raw, fragments)))
        except re.error as exc:
            raise ValueError(f"invalid regex in {where}: {raw!r} ({exc})") from exc
    return tuple(compiled)


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class RedFlagScreener:
    """Compiled lexicon + screening logic. Build once and reuse (thread-safe: immutable after init)."""

    def __init__(self, spec: LexiconSpec) -> None:
        self.spec = spec
        frags = spec.fragments
        self._signals = {
            sid: _Signal(
                id=sid,
                label=s.label,
                patterns=_compile_all(s.patterns, frags, f"signal {sid}"),
                vetoes=_compile_all(s.veto, frags, f"signal {sid} veto"),
                resolved_by=_compile_all(s.resolved_by, frags, f"signal {sid} resolved_by"),
                baseline_by=_compile_all(s.baseline_by, frags, f"signal {sid} baseline_by"),
            )
            for sid, s in spec.signals.items()
        }
        self._rules = tuple(
            _Rule(index=i, category=r.category, level=r.level, groups=tuple(frozenset(g) for g in r.all_of))
            for i, r in enumerate(spec.rules)
        )
        neg = spec.negation
        self._connector = re.compile(f"(?:{neg.connectors})")
        self._negation = re.compile(f"(?:{neg.links}){{0,4}}(?:{neg.cues})")
        self._contrast = re.compile(f"(?:{neg.contrast_after})")
        self._question = re.compile(f"(?:{neg.question_after})")
        self._definition = re.compile(f"(?:{neg.definition_after})") if neg.definition_after else None
        self._acute = (
            _compile_all([spec.acute_markers], frags, "acute_markers")[0] if spec.acute_markers else None
        )

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> RedFlagScreener:
        with open(path or DEFAULT_LEXICON, encoding="utf-8") as f:
            return cls(LexiconSpec.model_validate(yaml.safe_load(f)))

    # ---- public ---------------------------------------------------------------------------------------
    def category_info(self, category: str | None) -> CategorySpec | None:
        return self.spec.categories.get(category) if category else None

    def signal_patterns(self) -> dict[str, tuple[re.Pattern[str], ...]]:
        """Compiled patterns per signal (used by lexicon lint tests)."""
        return {sid: s.patterns for sid, s in self._signals.items()}

    def hits(self, text: str) -> list[Hit]:
        """All signal hits with their negation/resolution status, in text order."""
        nfkc, compact, index = normalize(text)
        if not compact:
            return []
        spans: list[tuple[str, int, int]] = []
        for sig in self._signals.values():
            raw = [m.span() for p in sig.patterns for m in p.finditer(compact) if m.end() > m.start()]
            if not raw:
                continue
            vetoed = [m.span() for v in sig.vetoes for m in v.finditer(compact)]
            kept = [s for s in raw if not any(s[0] < ve and vs < s[1] for vs, ve in vetoed)]
            spans.extend((sig.id, start, end) for start, end in _merge(kept))
        spans.sort(key=lambda s: (s[1], s[2]))

        starts: dict[int, int] = {}
        for _, start, end in spans:
            starts[start] = max(starts.get(start, start), end)

        acute = bool(self._acute and self._acute.search(compact))
        result = []
        for sid, start, end in spans:
            sig = self._signals[sid]
            if self._is_negated(compact, end, starts):
                status: HitStatus = "negated"
            elif any(p.search(compact, end) for p in sig.resolved_by):
                status = "resolved"
            elif not acute and any(p.search(compact) for p in sig.baseline_by):
                status = "baseline"
            else:
                status = "active"
            surface = nfkc[index[start] : index[end - 1] + 1]
            result.append(Hit(signal=sid, start=start, end=end, surface=surface, status=status))
        return result

    def screen(self, text: str) -> SafetyAssessment:
        hits = self.hits(text)
        if not hits:
            return SafetyAssessment()
        active = {h.signal for h in hits if h.status == "active"}
        resolved = {h.signal for h in hits if h.status in ("resolved", "baseline")}

        candidates: list[tuple[RuleLevel, _Rule]] = []  # (effective level, rule)
        for rule in self._rules:
            if rule.satisfied_by(active):
                candidates.append((rule.level, rule))
            elif resolved and rule.level != "caution" and rule.satisfied_by(active | resolved):
                candidates.append(("caution", rule))  # resolved or known deficit: keep a caution
        if not candidates:
            return SafetyAssessment()

        top = max(_SEVERITY[level] for level, _ in candidates)
        if top >= _SEVERITY["crisis"]:
            reported = [(lvl, r) for lvl, r in candidates if _SEVERITY[lvl] >= _SEVERITY["crisis"]]
        else:
            reported = candidates
        reported.sort(key=lambda c: (-_SEVERITY[c[0]], c[1].index))
        level: SafetyLevel = reported[0][0]
        categories = list(dict.fromkeys(r.category for _, r in reported))

        used = {s for _, r in reported for g in r.groups for s in g}
        counted = active | resolved if level == "caution" else active
        matched = list(dict.fromkeys(h.surface for h in hits if h.signal in used and h.signal in counted))
        assessment = SafetyAssessment(
            level=level, category=categories[0], matched=matched, categories=categories
        )
        logger.info(
            "safety_screen level=%s category=%s signals=%s",
            assessment.level,
            assessment.category,
            ",".join(sorted(used & counted)),
        )
        return assessment

    # ---- internals ------------------------------------------------------------------------------------
    def _is_negated(self, compact: str, end: int, starts: dict[int, int]) -> bool:
        pos = end
        # enumeration: "가슴 통증이나 호흡곤란 같은 건 없어요" -> follow connectors to the next hit
        for _ in range(4):
            m = self._connector.match(compact, pos)
            if not m or m.end() not in starts:
                break
            pos = starts[m.end()]
        if self._definition and self._definition.match(compact, pos):
            return True
        m = self._negation.match(compact, pos)
        if not m:
            return False
        rest = _CLAUSE_END.split(compact[m.end() : m.end() + 12], maxsplit=1)[0]
        # "없었는데 …" (a change) and "…아닌가요?" (a question) do not negate the hit
        is_question = bool(self._question.match(rest)) or "?" in rest or "？" in rest
        return not (self._contrast.match(rest) or is_question)


@lru_cache(maxsize=4)
def get_screener(path: str | None = None) -> RedFlagScreener:
    """Process-wide screener for the default (or a given) lexicon file."""
    return RedFlagScreener.from_yaml(path)


def screen(text: str) -> SafetyAssessment:
    """Screen one user message with the default Korean lexicon."""
    return get_screener().screen(text)


def category_info(category: str | None) -> CategorySpec | None:
    return get_screener().category_info(category)


def escalate_if_router_flagged(assessment: SafetyAssessment, intent: str | None) -> SafetyAssessment:
    """Stage 2: the LLM router said ``emergency`` although no lexicon rule fired (a paraphrase).

    The rule-based result always wins when it is already a red flag; otherwise the router's
    judgement upgrades the message to a generic emergency (never downgrades anything).
    """
    if intent != "emergency" or assessment.is_red_flag:
        return assessment
    return SafetyAssessment(
        level="emergency",
        category=ROUTER_CATEGORY,
        matched=assessment.matched,
        categories=[ROUTER_CATEGORY],
    )

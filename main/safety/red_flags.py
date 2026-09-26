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
- Clause-scoped temporal context (the ``temporal`` lexicon section): a past episode ("어릴 때 경련을 한 적이
  있어요") is dropped, and a symptom the next clause calls over ("숨이 찼는데 지금은 괜찮아요") no longer
  satisfies a caution rule. Both look only at the hit's own clause and its neighbour, never the whole message.
- Subject tracking (the ``subjects`` lexicon section): Korean drops subjects, so the last person-level subject
  before a hit is who it is about. A pet ("강아지가 경련을 해요") or a character in a drama or game ("드라마에서
  주인공이 쓰러졌어요") is not a patient until a human subject takes the story back ("…제가 숨이 안 쉬어져요").
- Deterministic and offline; no LLM. The optional router signal (``emergency`` / ``crisis``) is merged with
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
HitStatus = Literal["active", "negated", "resolved", "baseline", "history", "settled", "other_subject"]
# which non-human subjects silence a signal: pets and media characters, media only (suicidality: an animal
# subject is never the one with the ideation, "강아지가 죽어서 저도 죽고 싶어요"), or none
SubjectGuard = Literal["all", "fiction", "off"]

DEFAULT_LEXICON = Path(__file__).with_name("red_flags.yaml")
ROUTER_CATEGORY = "router_flagged"
ROUTER_CRISIS_CATEGORY = "router_crisis"
# router intent -> (level, category) it may raise a calm or caution message to
_ROUTER_ESCALATION: dict[str, tuple[SafetyLevel, str]] = {
    "emergency": ("emergency", ROUTER_CATEGORY),
    "crisis": ("crisis", ROUTER_CRISIS_CATEGORY),
}

# emergency outranks crisis: an overdose with suicidal intent needs 119 first (the message adds 109).
_SEVERITY: dict[str, int] = {"none": 0, "caution": 1, "crisis": 2, "emergency": 3}
_FRAGMENT_REF = re.compile(r"<<(\w+)>>")
# Built-in fragment: every Hangul syllable whose final consonant is ㄴ (한, 진, 은, 던, 본 ...). Korean marks
# the experiential past with such an adnominal before 적 ("기절한 적이 있어요"), so the lexicon can say
# "<<JONG_N>>적" instead of listing verb forms.
_BUILTIN_FRAGMENTS: dict[str, str] = {
    "JONG_N": "[" + "".join(chr(c) for c in range(0xAC00, 0xD7A4) if (c - 0xAC00) % 28 == 4) + "]",
}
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
    # temporal guards apply (history drop, settled); false for suicidality: a past attempt is itself a risk
    temporal: bool = True
    # a "지금은 괜찮아요" clause after the hit ends a caution; only for self-limiting symptoms (never a
    # transient faint, stroke sign or chest pain, which still need a look after they pass)
    settles: bool = False
    subject_guard: SubjectGuard = "all"


class RuleSpec(BaseModel):
    category: str
    level: RuleLevel
    all_of: list[list[str]] = Field(min_length=1)
    # caution rules only: an active hit of one of these reassurance signals ("숨 쉬는 건 괜찮아요") means the
    # user already ruled out the danger sign this caution would tell them to watch for, so it is not raised
    cleared_by: list[str] = Field(default_factory=list)


class NegationSpec(BaseModel):
    connectors: str
    links: str
    cues: str
    contrast_after: str
    question_after: str
    definition_after: str = ""


class TemporalSpec(BaseModel):
    """Clause-scoped past/over context (regex strings; fragments are expanded)."""

    clause_breaks: str
    remote_past: str  # before the hit in its clause: "어릴 때", "예전에", "작년에"
    experiential: str  # after the hit in its clause: "-(으)ㄴ/던 적이 있다"
    present: str  # time words before the hit (anywhere in the clause for remote_past): not history
    onset: str = ""  # sudden-onset manner anywhere in the clause: cancels only the remote_past evidence
    recurrence: str  # in a later clause: "오늘 또 그래요" brings a past episode back
    worry: str = ""  # right after a recurrence cue: "또 생기면 어떡하죠" is a worry, not a report
    settled_lead: str  # subjectless lead-in of an "it is over" clause: "지금은", "쉬었더니"
    settled: str  # the "it is over" predicate: 괜찮, 멈췄, 가라앉았


class SubjectSpec(BaseModel):
    """Person-level subject markers (regex strings; fragments are expanded)."""

    animal: str  # a pet as the subject: "강아지가", "우리 고양이는" (not when it bites/scratches someone)
    fiction: str  # a media character: "주인공이", "게임 캐릭터가" (until a human subject)
    media: str  # a media frame: "드라마에서", "영화 속" (only up to the end of its clause, see frame_end)
    frame_end: str  # where a media frame stops: "게임에서 지고 나서 가슴이 아파요" is the player
    human: str  # the user or someone they care for: "제가", "아이가", "엄마는" (takes the story back)
    # an honorific on the hit's own predicate ("쓰러져 계셨어요") means a person, whatever came before
    human_at_hit: str = ""


class LexiconSpec(BaseModel):
    version: int = 1
    fragments: dict[str, str] = Field(default_factory=dict)
    acute_markers: str = ""
    negation: NegationSpec
    temporal: TemporalSpec | None = None
    subjects: SubjectSpec | None = None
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
            if rule.cleared_by:
                if rule.level != "caution":
                    raise ValueError(f"cleared_by is only allowed on caution rules ({rule.category!r})")
                unknown = [s for s in rule.cleared_by if s not in self.signals]
                if unknown:
                    raise ValueError(f"rule {rule.category!r} cleared_by unknown signals {unknown}")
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
    temporal: bool
    settles: bool
    subject_guard: SubjectGuard


@dataclass(frozen=True)
class _Rule:
    index: int
    category: str
    level: RuleLevel
    groups: tuple[frozenset[str], ...]
    cleared_by: frozenset[str]

    def satisfied_by(self, signals: set[str]) -> bool:
        return all(group & signals for group in self.groups)


@dataclass(frozen=True)
class _Temporal:
    breaks: re.Pattern[str]
    remote: re.Pattern[str]
    experiential: re.Pattern[str]
    present: re.Pattern[str]
    onset: re.Pattern[str] | None
    recurrence: re.Pattern[str]
    worry: re.Pattern[str] | None
    settled: re.Pattern[str]  # anchored at a clause start: lead-in{0,3} + predicate


@dataclass(frozen=True)
class _Marker:
    end: int  # where the marker ends in the compact text
    kind: str  # animal | fiction | human
    until: int  # the marker stops applying here (end of text, or end of a media frame's clause)


@dataclass(frozen=True)
class _Subjects:
    animal: re.Pattern[str]
    fiction: re.Pattern[str]
    media: re.Pattern[str]
    frame_end: re.Pattern[str]
    human: re.Pattern[str]
    human_at_hit: re.Pattern[str] | None

    def markers(self, compact: str) -> list[_Marker]:
        """Every person-level subject marker, in text order."""
        n = len(compact)
        found = [
            _Marker(m.end(), kind, n)
            for kind, pattern in (("animal", self.animal), ("fiction", self.fiction), ("human", self.human))
            for m in pattern.finditer(compact)
        ]
        for m in self.media.finditer(compact):
            stop = self.frame_end.search(compact, m.end())
            found.append(_Marker(m.end(), "fiction", stop.start() if stop else n))
        return sorted(found, key=lambda mk: mk.end)

    def silences(
        self, compact: str, markers: list[_Marker], start: int, end: int, guard: SubjectGuard
    ) -> bool:
        """True when the hit is about a pet or a media character that the signal's guard ignores.

        The last marker before the hit decides; with none (or an expired media frame) the message is
        about the user or whoever they are asking for.
        """
        if guard == "off" or not markers:
            return False
        last = None
        for mk in markers:
            if mk.end > start:
                break
            last = mk
        if last is None or last.kind == "human" or start >= last.until:
            return False
        if last.kind == "animal" and guard != "all":
            return False
        return not (
            self.human_at_hit and self.human_at_hit.search(compact, start, min(len(compact), end + 5))
        )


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


def _expand(pattern: str, fragments: dict[str, str], depth: int = 0) -> str:
    """Inline ``<<NAME>>`` fragments; a fragment may itself use other fragments (no cycles)."""
    if depth > 8:
        raise ValueError(f"fragment nesting too deep (cycle?) in {pattern!r}")

    def repl(m: re.Match[str]) -> str:
        name = m.group(1)
        if name in fragments:
            return f"(?:{_expand(fragments[name], fragments, depth + 1)})"
        if name in _BUILTIN_FRAGMENTS:
            return _BUILTIN_FRAGMENTS[name]
        raise ValueError(f"unknown fragment <<{name}>> in pattern {pattern!r}")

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


def _clause_spans(compact: str, breaks: re.Pattern[str]) -> list[tuple[int, int]]:
    """Non-empty clauses of ``compact`` between break matches (punctuation, …는데, …지만, …다가)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in breaks.finditer(compact):
        if m.start() > start:
            spans.append((start, m.start()))
        start = max(start, m.end())
    if start < len(compact):
        spans.append((start, len(compact)))
    return spans or [(0, len(compact))]


def _clause_at(spans: list[tuple[int, int]], pos: int) -> int:
    """Index of the clause holding ``pos`` (or the first clause after it when ``pos`` sits on a break)."""
    for i, (_, end) in enumerate(spans):
        if pos < end:
            return i
    return len(spans) - 1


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
                temporal=s.temporal,
                settles=s.settles,
                subject_guard=s.subject_guard,
            )
            for sid, s in spec.signals.items()
        }
        self._rules = tuple(
            _Rule(
                index=i,
                category=r.category,
                level=r.level,
                groups=tuple(frozenset(g) for g in r.all_of),
                cleared_by=frozenset(r.cleared_by),
            )
            for i, r in enumerate(spec.rules)
        )
        self._temporal = self._compile_temporal(spec.temporal, frags)
        self._subjects = self._compile_subjects(spec.subjects, frags)
        neg = spec.negation
        self._connector = re.compile(f"(?:{neg.connectors})")
        self._negation = re.compile(f"(?:{neg.links}){{0,4}}(?:{neg.cues})")
        self._contrast = re.compile(f"(?:{neg.contrast_after})")
        self._question = re.compile(f"(?:{neg.question_after})")
        self._definition = re.compile(f"(?:{neg.definition_after})") if neg.definition_after else None
        self._acute = (
            _compile_all([spec.acute_markers], frags, "acute_markers")[0] if spec.acute_markers else None
        )

    @staticmethod
    def _compile_temporal(spec: TemporalSpec | None, frags: dict[str, str]) -> _Temporal | None:
        if spec is None:
            return None

        def one(pattern: str, where: str) -> re.Pattern[str]:
            return _compile_all([pattern], frags, f"temporal {where}")[0]

        return _Temporal(
            breaks=one(spec.clause_breaks, "clause_breaks"),
            remote=one(spec.remote_past, "remote_past"),
            experiential=one(spec.experiential, "experiential"),
            present=one(spec.present, "present"),
            onset=one(spec.onset, "onset") if spec.onset else None,
            recurrence=one(spec.recurrence, "recurrence"),
            worry=one(spec.worry, "worry") if spec.worry else None,
            settled=one(f"(?:{spec.settled_lead}){{0,3}}(?:{spec.settled})", "settled"),
        )

    @staticmethod
    def _compile_subjects(spec: SubjectSpec | None, frags: dict[str, str]) -> _Subjects | None:
        if spec is None:
            return None
        animal, fiction, media, frame_end, human = _compile_all(
            [spec.animal, spec.fiction, spec.media, spec.frame_end, spec.human], frags, "subjects"
        )
        at_hit = _compile_all([spec.human_at_hit], frags, "subjects")[0] if spec.human_at_hit else None
        return _Subjects(animal, fiction, media, frame_end, human, at_hit)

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
        clauses = _clause_spans(compact, self._temporal.breaks) if self._temporal else []
        markers = self._subjects.markers(compact) if self._subjects else []
        result = []
        for sid, start, end in spans:
            sig = self._signals[sid]
            temporal = bool(clauses) and sig.temporal
            if self._subjects and self._subjects.silences(compact, markers, start, end, sig.subject_guard):
                status: HitStatus = "other_subject"
            elif self._is_negated(compact, end, starts):
                status = "negated"
            elif temporal and self._is_history(compact, clauses, start, end):
                status = "history"
            elif any(p.search(compact, end) for p in sig.resolved_by):
                status = "resolved"
            elif not acute and any(p.search(compact) for p in sig.baseline_by):
                status = "baseline"
            elif temporal and sig.settles and self._is_settled(compact, clauses, end):
                status = "settled"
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
        settled = {h.signal for h in hits if h.status == "settled"}
        resolved = {h.signal for h in hits if h.status in ("resolved", "baseline")}

        candidates: list[tuple[RuleLevel, _Rule]] = []  # (effective level, rule)
        for rule in self._rules:
            # a symptom that is over no longer needs a caution, but a transient red flag still counts
            pool = active if rule.level == "caution" else active | settled
            if rule.satisfied_by(pool):
                if not (rule.cleared_by & active):
                    candidates.append((rule.level, rule))
            elif resolved and rule.level != "caution" and rule.satisfied_by(pool | resolved):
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
        counted = active | resolved if level == "caution" else active | settled
        matched = list(dict.fromkeys(h.surface for h in hits if h.signal in used and h.signal in counted))
        assessment = SafetyAssessment(
            level=level, category=categories[0], matched=matched, categories=categories
        )
        logger.debug(
            "safety_screen level=%s category=%s signals=%s",
            assessment.level,
            assessment.category,
            ",".join(sorted(used & counted)),
        )
        return assessment

    # ---- internals ------------------------------------------------------------------------------------
    def _is_history(self, compact: str, clauses: list[tuple[int, int]], start: int, end: int) -> bool:
        """A past episode, not a current symptom: "어릴 때 경련을 한 적이 있어요".

        Evidence is clause-scoped: the experiential "-(으)ㄴ 적이 있다" after the hit (strong: it is the
        aspect of the predicate), or a remote-past adverbial before it (weaker: it may belong to an embedded
        verb, "옛날에 수술한 다리에 갑자기 힘이 빠져요", so any present/acute cue in the clause cancels it).
        A recurrence report in a later clause ("…한 적 있는데 오늘 또 그래요") brings the episode back.
        """
        t = self._temporal
        assert t is not None
        cs = clauses[_clause_at(clauses, start)][0]
        ce = clauses[_clause_at(clauses, end - 1)][1]
        if t.present.search(compact, cs, start):
            return False
        # from the hit's last syllable: in "숨이 막힌 적이 있어요" the adnominal 힌 belongs to the hit
        strong = bool(t.experiential.search(compact, end - 1, ce))
        if not strong:
            if not t.remote.search(compact, cs, start):
                return False
            # the cue may sit inside the hit itself ("다리에 갑자기 힘이 빠져요")
            if t.present.search(compact, cs, ce) or (t.onset and t.onset.search(compact, cs, ce)):
                return False
        return not self._recurs_after(compact, ce)

    def _recurs_after(self, compact: str, pos: int) -> bool:
        """A later clause reports the symptom again ("오늘 또 그래요", "다시 올라요"), not a worry."""
        t = self._temporal
        assert t is not None
        return any(
            not (t.worry and t.worry.match(compact, m.end())) for m in t.recurrence.finditer(compact, pos)
        )

    def _is_settled(self, compact: str, clauses: list[tuple[int, int]], end: int) -> bool:
        """The next clause says the symptom is over, without naming another subject.

        "숨이 찼는데 지금은 괜찮아요" settles 숨참; "숨이 찼는데 가슴은 괜찮아요" does not (the clause has
        its own subject), and neither do partial ("좀 괜찮아요"), negated ("괜찮지 않아요") or questioning
        ("괜찮을까요?") forms.
        """
        t = self._temporal
        assert t is not None
        k = _clause_at(clauses, end - 1) + 1
        if k >= len(clauses):
            return False
        cs, ce = clauses[k]
        m = t.settled.match(compact, cs, ce)
        if not m:
            return False
        rest = compact[m.end() : m.end() + 12]
        if self._negation.match(compact, m.end()):
            return False
        if self._question.match(rest) or "?" in rest or "？" in rest:
            return False
        return not self._recurs_after(compact, ce)  # "열이 내렸는데 다시 올라요" is not over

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
    """Stage 2: the LLM router said ``emergency`` or ``crisis`` although no lexicon red flag fired.

    A rule-based red flag always wins as it is (a rule crisis stays crisis even if the router says
    emergency: the lexicon already knows it is self-harm, and an attempt in progress has its own rules).
    Otherwise the router's judgement upgrades a calm or caution message to a generic emergency
    (``router_flagged``) or crisis (``router_crisis``, the 109 message). Nothing is ever downgraded.
    """
    target = _ROUTER_ESCALATION.get(intent or "")
    if target is None or assessment.is_red_flag:
        return assessment
    level, category = target
    return SafetyAssessment(level=level, category=category, matched=assessment.matched, categories=[category])

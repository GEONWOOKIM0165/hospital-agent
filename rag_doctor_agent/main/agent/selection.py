"""Deterministic pieces of doctor selection: query analysis, eligibility, rule ranking, grounding, reasons.

Both the LLM path and the rule path end in ``build_picks``, so every returned doctor is a roster
card that was retrieved (or explicitly requested), is available, is distinct, and carries a
Korean reason built only from that doctor's own specialties and the matched symptom rules.

Rule ranking is relevance first, title second. Relevance = *specific evidence* (how much of what
the user actually said — informative character n-grams and symptom-rule labels — appears on the
doctor's own card, specialties counting more than the free-text profile) plus a smaller
department prior from the symptom rules. The admin title order only decides among doctors whose
relevance lies within a tolerance band, so a shoulder specialist no longer outranks a doctor whose
card mentions the knee just because "교수" precedes "전문의".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import weakref
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator

from .llm import DoctorSelection
from .records import DoctorRecord
from .retriever import DoctorCard, DoctorIndex, Hit
from .rules import RulesConfig
from .symptoms import SymptomAnalysis, SymptomLexicon
from .utils import char_ngrams, normalize_text, scrub_pii, uniq

# Boost that puts an explicitly requested department above anything inferred from symptoms.
_DEPARTMENT_REQUEST_BOOST = 3.0
_BACKGROUND_WEIGHT = 0.5
_MAX_MATCHED_SYMPTOMS = 5
_MAX_REASON_CHARS = 300
# Confidence/efficacy claims the prompt forbids (numbers are checked separately against the card).
_UNSUPPORTED_CLAIM_RE = re.compile(r"%|신뢰도|확률|정확도|퍼센트|성공률|완치|보장")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_HONORIFICS = "선생님|선생|교수님|교수|원장님|원장|센터장님|센터장|전문의|과장님|과장|쌤|박사님|박사|님|씨"
_NAME_FOLLOWERS = _HONORIFICS + "|께서|께|에게|한테|하고|이랑|랑|을|를|이|가|은|는|과|와|으로|로|도|만|의"
# "정민재 센터장님 말고 다른 분" names a doctor to *avoid*: a negation right after the name (and an
# optional honorific/particle) turns the mention into an exclusion instead of a preference.
_NEGATION_AFTER_MENTION_RE = re.compile(
    rf"\s*(?:{_HONORIFICS})?\s*(?:은|는|이|가|을|를|도|에서)?\s*(?:말고|말구|빼고|제외|아니고|아닌\s*다른|싫)"
)

NOTE_EMERGENCY = "응급 상황이 의심되면 예약을 기다리지 말고 즉시 119에 연락하거나 가까운 응급실을 이용해 주세요."

# --- relevance weights (see ``rank_by_rules``) ---------------------------------------------------
# A listed specialty is the doctor's own statement of what they treat; the free-text profile only
# describes typical patients, so a match found only there counts half.
_PROFILE_WEIGHT = 0.5
# Department membership is necessary context but weak evidence about *this* doctor: being in the
# best-matching department is worth a third of a card that fully covers the complaint. A profile that
# names the complaint (0.5) therefore outranks mere membership, while an incidental overlap of one
# word with a long description (a small share of the user's words) does not.
_DEPARTMENT_WEIGHT = 1.0 / 3.0
# Doctors whose relevance differs by at most this much count as equally relevant; the admin title
# order decides among them. Keep _PROFILE_WEIGHT - _DEPARTMENT_WEIGHT > _TIE_TOLERANCE, or a
# profile that names the complaint ties with mere department membership again (sensitivity-checked
# on dev/eval/datasets/recommendation.jsonl: results are flat for profile 0.5-0.7, department
# 0.25-1/3, tolerance 0.05-0.15).
_TIE_TOLERANCE = 0.1
# When none of the user's own words appear on any card, the symptom rules' curated expansions
# ("손가락 저림" → 손목터널증후군) stand in for them — as weaker evidence.
_EXPANSION_SCALE = 0.5
# Symptom-rule labels share the token space with character n-grams; the prefix cannot collide with
# an n-gram (n-grams hold no ":").
_LABEL_TOKEN = "label:"
_CACHE_MAX = 8


class RecommendationQuery(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    text: str = ""
    preferred_doctor: str | None = None
    department: str | None = Field(default=None, description="Hard constraint: only this department.")
    department_hint: str | None = Field(default=None, description="Soft preference (unknown values ignored).")
    exclude_doc_ids: list[int] = Field(default_factory=list)
    top_k: int | None = None
    patient_name: str | None = Field(default=None, description="Only used to scrub prompts; never sent.")
    visit_type: str | None = None

    @field_validator("symptoms")
    @classmethod
    def _drop_blank_symptoms(cls, symptoms: list[str]) -> list[str]:
        # Positions in ``symptoms`` must equal positions in ``texts`` (symptom matches refer to them).
        return [s.strip() for s in symptoms if s and s.strip()]

    @property
    def texts(self) -> list[str]:
        return [t for t in (*self.symptoms, self.text) if t and t.strip()]


class Analyzed(BaseModel):
    analysis: SymptomAnalysis
    dept_scores: dict[str, float]
    retrieval_query: str
    # The user's own words (no synonym expansion). Reasons may only claim what these support.
    user_query: str = ""
    preferred_id: int | None = None
    excluded_ids: list[int] = Field(default_factory=list, description="Request exclusions + doctors declined in text.")
    # Specific evidence per roster doctor (every card, 0..1): the idf-weighted share of the user's
    # informative words and symptom labels found on the card. Empty when computed by older callers.
    evidence: dict[int, float] = Field(default_factory=dict)
    # Specialties of each doctor that carry that evidence (what a reason may cite).
    evidence_specialties: dict[int, list[str]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class DoctorPick(BaseModel):
    doc_id: int
    name: str
    department: str
    title: str | None = None
    reason: str
    matched_symptoms: list[str] = Field(default_factory=list)
    evidence_id: str
    preferred: bool = False


# --- analysis ------------------------------------------------------------------------------------
def _doctor_mentions(text: str, index: DoctorIndex) -> list[tuple[str, bool]]:
    """``(name, negated)`` for roster names in ``text``, in order of first mention."""
    t = normalize_text(text)
    found: list[tuple[int, str, bool]] = []
    for name in sorted({c.record.name for c in index.cards}, key=lambda n: (-len(n), n)):
        pattern = rf"(?<![가-힣]){re.escape(normalize_text(name))}(?=$|[^가-힣]|{_NAME_FOLLOWERS})"
        m = re.search(pattern, t)
        if m:
            found.append((m.start(), name, bool(_NEGATION_AFTER_MENTION_RE.match(t, m.end()))))
    return [(name, negated) for _, name, negated in sorted(found)]


def _cards_named(names: Sequence[str], index: DoctorIndex) -> list[DoctorCard]:
    return [c for name in names for c in sorted(index.cards, key=lambda c: c.doc_id) if c.record.name == name]


def mentioned_doctors(text: str, index: DoctorIndex) -> list[DoctorCard]:
    """Roster doctors named in ``text`` as wanted (not declined), in order of mention.

    Matching against the known roster (not a free "<2-4 syllables> + 원장" regex) is what keeps
    "무릎 전문의 찾고 있어요" from yielding a doctor called "무릎" (v1 bug).
    """
    return _cards_named([n for n, negated in _doctor_mentions(text, index) if not negated], index)


def declined_doctors(text: str, index: DoctorIndex) -> list[DoctorCard]:
    """Roster doctors the text asks to avoid ("정민재 센터장님 말고 다른 분")."""
    return _cards_named([n for n, negated in _doctor_mentions(text, index) if negated], index)


def mentioned_department(texts: Sequence[str], departments: Sequence[str]) -> str | None:
    """First department named in the texts, unless it is declined ("신경외과 말고")."""
    joined = normalize_text(" ".join(texts))
    hits = []
    for d in departments:
        pos = joined.find(d) if d else -1
        if pos >= 0 and not _NEGATION_AFTER_MENTION_RE.match(joined, pos + len(d)):
            hits.append((pos, -len(d), d))
    return min(hits)[2] if hits else None


def _source_weights(query: RecommendationQuery) -> list[float]:
    """The symptom list is the chief complaint; free text (history, notes) is background when a
    symptom list exists and the only evidence otherwise."""
    symptoms = [s for s in query.symptoms if s and s.strip()]
    text_weight = _BACKGROUND_WEIGHT if symptoms else 1.0
    return [1.0] * len(symptoms) + ([text_weight] if query.text and query.text.strip() else [])


def analyze(query: RecommendationQuery, index: DoctorIndex, rules: RulesConfig, lexicon: SymptomLexicon) -> Analyzed:
    known = index.departments
    texts = query.texts
    analysis = lexicon.analyze(
        texts,
        known_departments=set(known),
        department_weights=rules.department_weights,
        source_weights=_source_weights(query),
    )
    dept_scores = dict(analysis.department_scores)
    notes: list[str] = []
    errors: list[str] = []

    # A department named in free text is a hint only when no symptom rule matched ("정형외과 예약하고
    # 싶어요"; otherwise the symptoms decide) and it is not declined ("신경외과 말고 다른 과").
    hint = query.department_hint or (None if analysis.matches else mentioned_department(texts, known))
    if hint:
        if hint in known:
            dept_scores[hint] = max(dept_scores.values(), default=0.0) + _DEPARTMENT_REQUEST_BOOST
        else:
            errors.append("unknown_department")
            notes.append(f"요청하신 진료과({hint[:12]})는 이 병원에서 찾지 못해 증상 기준으로 안내해 드려요.")
    if query.department:
        if query.department in known:
            dept_scores[query.department] = max(dept_scores.values(), default=0.0) + _DEPARTMENT_REQUEST_BOOST
        else:
            errors.append("unknown_department")
            notes.append(f"요청하신 진료과({query.department[:12]})는 이 병원에서 찾지 못했어요.")

    preferred_id = _resolve_preferred(query, texts, index, rules, dept_scores, notes, errors)
    declined = [c.doc_id for c in declined_doctors(" ".join(texts), index) if c.doc_id != preferred_id]
    excluded_ids = uniq([*query.exclude_doc_ids, *declined])
    # Expansions (medical synonyms of chief complaints) widen recall; display labels are not search terms.
    retrieval_query = " ".join(uniq([*texts, *analysis.expansions]))
    if (query.visit_type or "").strip() == "응급":
        notes.append(NOTE_EMERGENCY)
    tables = evidence_tables(index, lexicon)
    units = evidence_units(query, index, analysis, tables, symptom_cues(rules, lexicon))
    return Analyzed(
        analysis=analysis,
        dept_scores=dept_scores,
        retrieval_query=retrieval_query,
        user_query=" ".join(uniq(texts)),
        preferred_id=preferred_id,
        excluded_ids=excluded_ids,
        evidence={c.doc_id: tables.evidence(c.doc_id, units) for c in index.cards},
        evidence_specialties={
            c.doc_id: specs for c in index.cards if (specs := tables.matched_specialties(c.doc_id, units))
        },
        notes=notes,
        errors=errors,
    )


def _resolve_preferred(
    query: RecommendationQuery,
    texts: Sequence[str],
    index: DoctorIndex,
    rules: RulesConfig,
    dept_scores: dict[str, float],
    notes: list[str],
    errors: list[str],
) -> int | None:
    explicit = (query.preferred_doctor or "").strip()
    cards = mentioned_doctors(explicit, index) if explicit else mentioned_doctors(" ".join(texts), index)
    if not cards:
        if explicit:
            errors.append("preferred_not_found")
            who = f"{explicit} 선생님" if re.fullmatch(r"[가-힣]{2,4}", explicit) else "요청하신 의료진"
            notes.append(f"{who}을 의료진 명단에서 찾지 못해, 증상에 맞는 의료진을 안내해 드려요.")
        return None
    first_name = cards[0].record.name
    same_name = [c for c in cards if c.record.name == first_name]
    same_name.sort(key=lambda c: (not rules.is_available(c.record), -dept_scores.get(c.record.department, 0.0),
                                  c.doc_id))
    chosen = same_name[0]
    if not rules.is_available(chosen.record):
        errors.append("preferred_unavailable")
        notes.append(f"요청하신 {first_name} 선생님은 현재 예약할 수 없어, 다른 의료진을 안내해 드려요.")
        return None
    if chosen.doc_id in query.exclude_doc_ids:
        return None
    return chosen.doc_id


# --- specific evidence ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvidenceUnit:
    """One piece of what the user said (a symptom, or the free text) and its specific tokens.

    ``tokens`` maps each token to its idf: character n-grams of the user's own words that
    discriminate between cards (positive BM25 idf) plus ``label:<symptom label>`` for every symptom
    rule the unit matched (the lexicon already resolved "목이 아파요" vs "목이 부었어요" with its
    cue rules). Not specific, hence never evidence by themselves: a lone syllable ("목", "등") and
    the lexicon's symptom cues ("통증", "저림", "아프" …), which say *how* it feels, not *what* or
    *where*. ``scale`` < 1 marks a unit answered by rule expansions instead of the user's words.
    """

    weight: float
    tokens: Mapping[str, float]
    scale: float = 1.0


@dataclass(frozen=True)
class _CardTokens:
    specialty: frozenset[str]
    profile: frozenset[str]
    specialty_items: tuple[tuple[str, frozenset[str]], ...]

    def field_weight(self, token: str) -> float:
        if token in self.specialty:
            return 1.0
        return _PROFILE_WEIGHT if token in self.profile else 0.0


def _bm25_idf(n_docs: int, df: int) -> float:
    """rank-bm25's Okapi idf with ``epsilon=0``: tokens on more than half of the cards weigh nothing.

    0 outside ``0 < df <= n_docs`` — an empty roster must yield "no candidates", not a math error.
    """
    if not 0 < df <= n_docs:
        return 0.0
    return max(0.0, math.log(n_docs - df + 0.5) - math.log(df + 0.5))


def _field_tokens(texts: Sequence[str], ngram: int, lexicon: SymptomLexicon) -> frozenset[str]:
    """Character n-grams and ``label:`` tokens of one card field (each text is matched on its own)."""
    if not texts:
        return frozenset()
    grams = {g for text in texts for g in char_ngrams(text, ngram)}
    labels = {_LABEL_TOKEN + label for label in lexicon.analyze(list(texts)).labels}
    return frozenset(grams | labels)


def _profile_clauses(profile: str) -> list[str]:
    """Profiles are comma-separated descriptions; symptom cues are checked per clause, so "목 아픔"
    in one clause is not validated by a cue from another."""
    return [c.strip() for c in re.split(r"[,.;\n]+", profile or "") if c.strip()]


class EvidenceTables:
    """Per-card evidence tokens by field (specialties vs profile) and the idf of symptom labels.

    Built once per (index, lexicon) and cached: the roster and the rules change rarely, requests often.
    """

    def __init__(self, index: DoctorIndex, lexicon: SymptomLexicon) -> None:
        # The lexicon is used here only and never stored: it is this object's cache key, and a value
        # holding its weak key strongly would keep both alive forever.
        self.cards: dict[int, _CardTokens] = {}
        label_df: Counter[str] = Counter()
        for card in index.cards:
            r = card.record
            items = tuple((spec, _field_tokens([spec], index.ngram, lexicon)) for spec in r.specialties)
            specialty = frozenset(t for _, tokens in items for t in tokens)
            profile = _field_tokens(_profile_clauses(r.profile), index.ngram, lexicon)
            self.cards[card.doc_id] = _CardTokens(specialty, profile, items)
            label_df.update(t for t in specialty | profile if t.startswith(_LABEL_TOKEN))
        self.label_idf = {t: _bm25_idf(len(index.cards), df) for t, df in label_df.items()}
        # Information of one token found on a single card: the least a unit must say to count as
        # fully covered (a unit whose only token is on half the cards cannot be strong evidence).
        self.idf_floor = _bm25_idf(len(index.cards), 1)
        self.expansions = {e.label: list(e.expand) for e in lexicon.entries}
        # Symptom labels of each rule's expansion phrases ("목 디스크" → 목 통증): a curated synonym
        # whose discriminating word is a lone syllable still points at the right cards.
        self.expansion_labels = {
            e.label: uniq(label for x in e.expand for label in lexicon.analyze([x]).labels) for e in lexicon.entries
        }

    def evidence(self, doc_id: int, units: Sequence[EvidenceUnit]) -> float:
        """Weighted mean over units of the idf-weighted share of the unit's tokens on the card
        (specialties count fully, the profile by ``_PROFILE_WEIGHT``)."""
        card = self.cards.get(doc_id)
        if card is None or not units:
            return 0.0
        num = den = 0.0
        for unit in units:
            total = max(sum(unit.tokens.values()), self.idf_floor)
            covered = sum(idf * card.field_weight(t) for t, idf in unit.tokens.items())
            num += unit.weight * unit.scale * covered / total
            den += unit.weight
        return round(num / den, 9) if den else 0.0

    def matched_specialties(self, doc_id: int, units: Sequence[EvidenceUnit]) -> list[str]:
        """Specialties sharing a token with the user's own words (expansion stand-ins are not quotes
        of the user, so a reason never cites them as "related to your symptoms")."""
        card = self.cards.get(doc_id)
        wanted = {t for unit in units if unit.scale >= 1.0 for t in unit.tokens}
        return [spec for spec, tokens in card.specialty_items if tokens & wanted] if card else []


_tables_lock = threading.Lock()
_tables: weakref.WeakKeyDictionary[DoctorIndex, weakref.WeakKeyDictionary[SymptomLexicon, EvidenceTables]] = (
    weakref.WeakKeyDictionary()
)


def evidence_tables(index: DoctorIndex, lexicon: SymptomLexicon) -> EvidenceTables:
    with _tables_lock:
        per_index = _tables.setdefault(index, weakref.WeakKeyDictionary())
        tables = per_index.get(lexicon)
        if tables is None:
            tables = per_index[lexicon] = EvidenceTables(index, lexicon)
        return tables


_lexicons_lock = threading.Lock()
_lexicons: dict[str, SymptomLexicon] = {}


def lexicon_for(rules: RulesConfig) -> SymptomLexicon:
    """The compiled symptom lexicon of ``rules`` (shared by every caller with identical symptom rules)."""
    payload = [list(rules.symptom_cues), [e.model_dump(mode="json") for e in rules.symptom_departments]]
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    with _lexicons_lock:
        lexicon = _lexicons.get(key)
        if lexicon is None:
            if len(_lexicons) >= _CACHE_MAX:
                _lexicons.clear()
            lexicon = _lexicons[key] = rules.lexicon()
        return lexicon


def symptom_cues(rules: RulesConfig, lexicon: SymptomLexicon) -> frozenset[str]:
    """Global and entry-specific cue words of the symptom rules (normalised, >= 2 syllables)."""
    return frozenset([*rules.symptom_cues, *(c for e in lexicon.entries for c in e.cues)])


def _specific_grams(text: str, index: DoctorIndex, cues: Collection[str]) -> dict[str, float]:
    grams: dict[str, float] = {}
    # Sorted, not set order: the evidence sums iterate this dict, and float addition in a
    # hash-seed-dependent order would make scores differ between processes (PYTHONHASHSEED).
    for g in sorted(set(char_ngrams(text, index.ngram))):
        if len(g) < 2 or any(g in cue or cue in g for cue in cues):
            continue
        idf = index.idf(g)
        if idf > 0:
            grams[g] = idf
    return grams


def evidence_units(
    query: RecommendationQuery,
    index: DoctorIndex,
    analysis: SymptomAnalysis,
    tables: EvidenceTables,
    cues: Collection[str] = (),
) -> list[EvidenceUnit]:
    """The user's own words, not the retrieval query: a generic expansion ("무릎" → "관절") would
    make every joint specialist look relevant. Only when none of a unit's own words appear on any
    card do the expansions of its matched symptom rules stand in, at ``_EXPANSION_SCALE``.
    Units weigh like the symptom analysis (free text is background next to a symptom list)."""
    labels_by_source: dict[int, list[str]] = {}
    for m in analysis.matches:
        labels_by_source.setdefault(m.source, []).append(m.label)
    units = []
    for i, (text, weight) in enumerate(zip(query.texts, _source_weights(query), strict=True)):
        labels = uniq(labels_by_source.get(i, []))
        tokens = _specific_grams(text, index, cues)
        tokens.update({_LABEL_TOKEN + label: tables.label_idf.get(_LABEL_TOKEN + label, 0.0) for label in labels})
        tokens = {t: idf for t, idf in tokens.items() if idf > 0}
        if tokens:
            units.append(EvidenceUnit(weight=weight, tokens=tokens))
            continue
        expanded = " ".join(x for label in labels for x in tables.expansions.get(label, []))
        fallback = _specific_grams(expanded, index, cues) if expanded else {}
        for x_label in (x for label in labels for x in tables.expansion_labels.get(label, [])):
            if (idf := tables.label_idf.get(_LABEL_TOKEN + x_label, 0.0)) > 0:
                fallback[_LABEL_TOKEN + x_label] = idf
        if fallback:
            units.append(EvidenceUnit(weight=weight, tokens=fallback, scale=_EXPANSION_SCALE))
    return units


# --- eligibility and rule ranking ---------------------------------------------------------------
class RankedHit(Hit):
    """A retrieval hit annotated with the relevance ``rank_by_rules`` orders by."""

    evidence: float = 0.0
    department_prior: float = Field(default=0.0, description="Department score / best department score.")
    relevance: float = 0.0


def with_preferred(hits: list[Hit], preferred_id: int | None, index: DoctorIndex) -> list[Hit]:
    """An explicit request is evidence too: make sure the requested doctor is among the retrieved."""
    if preferred_id is None or any(h.doc_id == preferred_id for h in hits):
        return hits
    card = index.card(preferred_id)
    if card is None:
        return hits
    return [*hits, Hit(doc_id=card.doc_id, evidence_id=card.evidence_id, score=0.0, ranks={"request": 1})]


def eligible_hits(
    hits: Sequence[Hit],
    index: DoctorIndex,
    rules: RulesConfig,
    query: RecommendationQuery,
    preferred_id: int | None,
    excluded_ids: Collection[int] | None = None,
    *,
    analyzed: Analyzed | None = None,
) -> list[RankedHit]:
    """Available, not excluded, and inside the hard ``department`` (a requested doctor may cross it),
    annotated with the relevance ``rank_by_rules`` orders by.

    ``analyzed`` is recomputed from ``query`` when not given (``analyze`` is pure and cheap), so the
    caller's two-step ``eligible_hits`` → ``rank_by_rules`` contract stays unchanged.
    """
    excluded = set(query.exclude_doc_ids if excluded_ids is None else excluded_ids)
    out: list[Hit] = []
    for hit in hits:
        card = index.card(hit.doc_id)
        if card is None or not rules.is_available(card.record) or hit.doc_id in excluded:
            continue
        if query.department and card.record.department != query.department and hit.doc_id != preferred_id:
            continue
        out.append(hit)
    if not out:
        return []
    if analyzed is None:
        analyzed = analyze(query, index, rules, lexicon_for(rules))
    return [_ranked(hit, index, analyzed) for hit in out]


def _ranked(hit: Hit, index: DoctorIndex, analyzed: Analyzed) -> RankedHit:
    card = index.card(hit.doc_id)
    best = max(analyzed.dept_scores.values(), default=0.0)
    dept = card.record.department if card is not None else ""
    prior = round(analyzed.dept_scores.get(dept, 0.0) / best, 9) if best > 0 else 0.0
    evidence = analyzed.evidence.get(hit.doc_id, 0.0)
    return RankedHit(
        # Only the retrieval fields: an already ranked hit (re-filtered by a caller) is re-annotated
        # instead of passing ``evidence``/``relevance`` twice.
        **hit.model_dump(include=set(Hit.model_fields)),
        evidence=evidence,
        department_prior=prior,
        relevance=round(evidence + _DEPARTMENT_WEIGHT * prior, 9),
    )


def relevance_bands(values: Iterable[float], tolerance: float) -> dict[float, int]:
    """Band index per value, greedily from the top: a band holds the values within ``tolerance`` of
    its highest value (anchoring on the leader keeps bands from chaining 1.0 → 0.95 → 0.9 → …)."""
    bands: dict[float, int] = {}
    leader: float | None = None
    band = -1
    for value in sorted(set(values), reverse=True):
        if leader is None or leader - value > tolerance + 1e-9:
            leader, band = value, band + 1
        bands[value] = band
    return bands


def rank_by_rules(eligible: Sequence[Hit], index: DoctorIndex, rules: RulesConfig, preferred_id: int | None) -> list[int]:
    """Preferred doctor first, then relevance; the title order only breaks near-ties.

    Relevance = specific evidence + ``_DEPARTMENT_WEIGHT`` x department prior. Inside a band of
    near-equal relevance: the department the symptom rules favour first, then doctors with specific
    evidence before doctors that only belong to the department, then the admin title order, then
    exact relevance, fused retrieval score and id (deterministic). Plain ``Hit``s (no query to
    measure relevance against) keep the retrieval order: fused score, title, id.
    """

    def title_rank(doc_id: int) -> int:
        card = index.card(doc_id)
        return rules.title_rank(card.record.title if card is not None else None)

    ranked = [h for h in eligible if isinstance(h, RankedHit)]
    if len(ranked) != len(eligible):
        plain = sorted(eligible, key=lambda h: (h.doc_id != preferred_id, -h.score, title_rank(h.doc_id), h.doc_id))
        return [h.doc_id for h in plain]
    # The requested doctor is placed first by request, not by relevance, so it must not anchor the
    # bands of the others (a very relevant request would otherwise split a near-tie below it).
    band = relevance_bands((h.relevance for h in ranked if h.doc_id != preferred_id), _TIE_TOLERANCE)

    def key(h: RankedHit) -> tuple[bool, int, float, bool, int, float, float, int]:
        return (h.doc_id != preferred_id, band.get(h.relevance, -1), -h.department_prior, h.evidence <= 0,
                title_rank(h.doc_id), -h.relevance, -h.score, h.doc_id)

    return [h.doc_id for h in sorted(ranked, key=key)]


# --- LLM payload and grounding -------------------------------------------------------------------
def selection_payload(
    query: RecommendationQuery, analyzed: Analyzed, candidate_ids: Sequence[int], index: DoctorIndex, top_k: int
) -> dict[str, object]:
    """Only symptoms (PII-scrubbed) and doctor cards leave the process — never name/phone/gender."""
    names = [query.patient_name] if query.patient_name else []
    candidates = []
    for doc_id in candidate_ids:
        card = index.card(doc_id)
        if card is None:
            continue
        r = card.record
        candidates.append({"doctor_id": r.doc_id, "name": r.name, "department": r.department, "title": r.title,
                           "specialties": list(r.specialties), "profile": r.profile})
    return {
        "symptoms": [scrub_pii(s, names=names) for s in query.symptoms],
        "notes": scrub_pii(query.text, names=names),
        "matched_symptom_labels": analyzed.analysis.labels,
        "matched_departments": analyzed.analysis.ranked_departments[:3],
        "preferred_doctor_id": analyzed.preferred_id,
        "top_k": top_k,
        "candidates": candidates,
    }


class Grounded(BaseModel):
    ids: list[int]
    reasons: dict[int, str] = Field(default_factory=dict)
    matched: dict[int, list[str]] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    valid: bool


def ground_selection(
    selection: DoctorSelection,
    *,
    rules_order: Sequence[int],
    preferred_id: int | None,
    top_k: int,
    index: DoctorIndex,
    symptoms: Sequence[str],
) -> Grounded:
    """Keep only suggestions that point at eligible retrieved doctors; repair order and count.

    ``rules_order`` is the eligible set in rule order: ids outside it are dropped (hallucinated,
    unavailable, excluded or never retrieved). If nothing survives, the draft is invalid and the
    graph repairs it with the rule path.
    """
    eligible = set(rules_order)
    errors: list[str] = []
    ids: list[int] = []
    reasons: dict[int, str] = {}
    matched: dict[int, list[str]] = {}
    all_names = {c.record.name for c in index.cards}
    for s in selection.suggestions:
        if s.doctor_id not in eligible:
            errors.append(f"llm_unknown_id:{s.doctor_id}")
            continue
        if s.doctor_id in ids:
            errors.append(f"llm_duplicate_id:{s.doctor_id}")
            continue
        ids.append(s.doctor_id)
        card = index.card(s.doctor_id)
        assert card is not None
        if reason_is_grounded(s.reason, card, index, all_names - {card.record.name}, said=" ".join(symptoms)):
            reasons[s.doctor_id] = s.reason.strip()
        else:
            errors.append(f"llm_reason_replaced:{s.doctor_id}")
        # Echoed back to the user as "their" symptoms: keep only real (>= 2 chars) quotes of the input.
        kept = [m for m in s.matched_symptoms if len(m.strip()) >= 2 and any(m.strip() in sym for sym in symptoms)]
        if kept:
            matched[s.doctor_id] = uniq(m.strip() for m in kept)[:_MAX_MATCHED_SYMPTOMS]

    if not ids:
        return Grounded(ids=[], errors=errors, valid=not rules_order)
    if preferred_id in eligible and ids[0] != preferred_id:
        ids = [preferred_id, *[i for i in ids if i != preferred_id]]
        errors.append("llm_preferred_reordered")
    ids = ids[:top_k]
    target = min(top_k, len(rules_order))
    padded = [i for i in rules_order if i not in ids][: max(0, target - len(ids))]
    if padded:
        errors.append(f"llm_padded:{len(padded)}")
    return Grounded(ids=[*ids, *padded], reasons=reasons, matched=matched, errors=errors, valid=True)


def reason_is_grounded(
    reason: str, card: DoctorCard, index: DoctorIndex, other_names: set[str], *, said: str = ""
) -> bool:
    """A kept LLM reason must be short, free of confidence/efficacy claims and other doctors' names,
    use only numbers from the doctor's own card or the patient's words (``said``; "20년 경력" would be
    invented), and mention the doctor's department or a discriminative word from their own card."""
    text = (reason or "").strip()
    if not text or len(text) > _MAX_REASON_CHARS or _UNSUPPORTED_CLAIM_RE.search(text):
        return False
    r = card.record
    grounding_text = " ".join([r.department, r.title or "", *r.specialties, r.profile, said])
    if any(number not in grounding_text for number in _NUMBER_RE.findall(text)):
        return False
    if any(name and name in text for name in other_names):
        return False
    if card.record.department in text:
        return True
    return bool(index.informative_grams(text) & index.card_grams(card.doc_id))


# --- picks and reasons ---------------------------------------------------------------------------
def build_picks(
    ids: Sequence[int],
    *,
    index: DoctorIndex,
    analyzed: Analyzed,
    query: RecommendationQuery,
    llm_reasons: dict[int, str] | None = None,
    llm_matched: dict[int, list[str]] | None = None,
) -> list[DoctorPick]:
    picks = []
    for doc_id in uniq(ids):
        card = index.card(doc_id)
        if card is None:
            continue
        r = card.record
        preferred = doc_id == analyzed.preferred_id
        reason = (llm_reasons or {}).get(doc_id) or deterministic_reason(card, index, analyzed, preferred=preferred)
        matched = (llm_matched or {}).get(doc_id) or matched_symptoms(card, index, analyzed, query)
        picks.append(
            DoctorPick(doc_id=doc_id, name=r.name, department=r.department, title=r.title, reason=reason,
                       matched_symptoms=matched, evidence_id=card.evidence_id, preferred=preferred)
        )
    return picks


def related_specialties(card: DoctorCard, index: DoctorIndex, analyzed: Analyzed) -> list[str]:
    """Specialties carrying specific evidence from what the user actually said (shared informative
    n-grams or the same symptom label, e.g. "요통" for "허리가 아파요").

    Matching against the synonym-expanded retrieval query would let a generic expansion
    ("무릎" → "관절") make every joint specialist look relevant ("어깨 관절" for knee pain).
    """
    if card.doc_id in analyzed.evidence:
        return list(analyzed.evidence_specialties.get(card.doc_id, []))
    query_grams = index.informative_grams(analyzed.user_query or analyzed.retrieval_query)
    return [s for s in card.record.specialties if index.informative_grams(s) & query_grams]


def matched_symptoms(card: DoctorCard, index: DoctorIndex, analyzed: Analyzed, query: RecommendationQuery) -> list[str]:
    dept = card.record.department
    sources = set(analyzed.analysis.sources_for_department(dept))
    grams = index.card_grams(card.doc_id)
    out = [s.strip() for i, s in enumerate(query.symptoms)
           if s.strip() and (i in sources or index.informative_grams(s) & grams)]
    if not out:
        out = analyzed.analysis.labels_for_department(dept)
    return uniq(out)[:_MAX_MATCHED_SYMPTOMS]


def _label_groups(analysis: SymptomAnalysis, department: str) -> tuple[list[str], list[str]]:
    primary: list[str] = []
    secondary: list[str] = []
    for m in analysis.matches:
        weight = m.departments.get(department)
        if not weight:
            continue
        target = primary if weight >= max(m.departments.values()) else secondary
        target.append(m.label)
    primary = uniq(primary)
    return primary, [x for x in uniq(secondary) if x not in primary]


def deterministic_reason(card: DoctorCard, index: DoctorIndex, analyzed: Analyzed, *, preferred: bool) -> str:
    r: DoctorRecord = card.record
    primary, secondary = _label_groups(analyzed.analysis, r.department)
    specs = related_specialties(card, index, analyzed)
    parts: list[str] = []
    if preferred:
        parts.append("요청하신 의료진이에요.")
    if primary:
        parts.append(f"말씀하신 증상({', '.join(primary[:2])})을 진료하는 {r.department} 의료진이에요.")
    elif secondary:
        parts.append(f"말씀하신 증상({', '.join(secondary[:2])})과 관련된 진료를 하는 {r.department} 의료진이에요.")
    elif not preferred:
        parts.append(f"{r.department} 의료진이에요.")
    if specs:
        parts.append(f"전문 분야({', '.join(specs[:3])})가 증상과 관련 있어요.")
    elif r.specialties:
        parts.append(f"전문 분야: {', '.join(r.specialties[:3])}.")
    if preferred and analyzed.analysis.department_scores and r.department not in analyzed.analysis.department_scores:
        parts.append("다만 말씀하신 증상과 전문 분야가 달라, 진료 전에 확인이 필요할 수 있어요.")
    return " ".join(parts)


def result_departments(picks: Sequence[DoctorPick], analyzed: Analyzed, query: RecommendationQuery) -> list[str]:
    """Departments of the picks in pick order, then the other matched departments by score.

    Symptom-based picks lead and a requested doctor's department comes after them, so
    ``departments[0]`` is the department of the first symptom-based doctor: the one a caller
    shows as "the" recommended department and passes back as ``department=`` for "다른 의사".
    With mixed complaints (두통 + 무릎) this follows the final ranking instead of contradicting it.
    """
    if query.department:
        return [query.department]
    ranked = sorted(analyzed.dept_scores, key=lambda d: -analyzed.dept_scores[d])
    lead = [p.department for p in picks if not p.preferred] + [p.department for p in picks]
    return uniq([*lead, *ranked])

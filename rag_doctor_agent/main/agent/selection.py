"""Deterministic pieces of doctor selection: query analysis, eligibility, rule ranking, grounding, reasons.

Both the LLM path and the rule path end in ``build_picks``, so every returned doctor is a roster
card that was retrieved (or explicitly requested), is available, is distinct, and carries a
Korean reason built only from that doctor's own specialties and the matched symptom rules.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from pydantic import BaseModel, Field, field_validator

from .llm import DoctorSelection
from .records import DoctorRecord
from .retriever import DoctorCard, DoctorIndex, Hit
from .rules import RulesConfig
from .symptoms import SymptomAnalysis, SymptomLexicon
from .utils import normalize_text, scrub_pii, uniq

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
    return Analyzed(
        analysis=analysis,
        dept_scores=dept_scores,
        retrieval_query=retrieval_query,
        user_query=" ".join(uniq(texts)),
        preferred_id=preferred_id,
        excluded_ids=excluded_ids,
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


# --- eligibility and rule ranking ---------------------------------------------------------------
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
) -> list[Hit]:
    """Available, not excluded, and inside the hard ``department`` (a requested doctor may cross it)."""
    excluded = set(query.exclude_doc_ids if excluded_ids is None else excluded_ids)
    out = []
    for hit in hits:
        card = index.card(hit.doc_id)
        if card is None or not rules.is_available(card.record) or hit.doc_id in excluded:
            continue
        if query.department and card.record.department != query.department and hit.doc_id != preferred_id:
            continue
        out.append(hit)
    return out


def rank_by_rules(eligible: Sequence[Hit], index: DoctorIndex, rules: RulesConfig, preferred_id: int | None) -> list[int]:
    """Preferred doctor first, then fused retrieval score, then title priority, then id."""

    def key(hit: Hit) -> tuple[bool, float, int, int]:
        card = index.card(hit.doc_id)
        title = card.record.title if card is not None else None
        return (hit.doc_id != preferred_id, -hit.score, rules.title_rank(title), hit.doc_id)

    return [h.doc_id for h in sorted(eligible, key=key)]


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
    """Specialties sharing informative n-grams with what the user actually said.

    Matching against the synonym-expanded retrieval query would let a generic expansion
    ("무릎" → "관절") make every joint specialist look relevant ("어깨 관절" for knee pain).
    """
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

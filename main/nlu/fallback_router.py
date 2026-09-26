"""Rule-based router, used only in degraded mode (no LLM configured or the LLM is down).

Everything it knows is data in ``lexicon.yaml``; this module only matches and counts:

* phrases are matched leftmost-longest across all classes at once (``PhraseMatcher``), so
  "재예약" is not also "예약" and "목요일" never contains the body part "목";
* a class score is the plain number of matched phrases (never divided by list length, the v1 bug
  that let one greeting word outweigh six booking words);
* booking evidence beats hospital-info evidence on a tie unless the booking is deferred
  ("예약하기 전에 ...", consumed by the lexicon's ``neutral`` phrases); both beat symptom_doctor,
  so "무릎이 아프고 허리도 아픈데 예약하고 싶어요" is a booking request;
* generic verbs (확인/바꾸/옮기/없애, the lexicon's ``action_hints``) choose the action but are no
  booking evidence on their own: "통증 없애고 싶어요" and "자세를 바꿀 때 아파요" are not bookings,
  while a change verb that moves a schedule is ("시간 바꾸고 싶어요", "금요일로 옮겨 주세요");
* "진료 되나요?"-style availability questions (lexicon ``availability``) are a booking with a concrete
  date or time ("담주 수욜 진료 되나요") and a closed-days question with only a weekday ("토요일
  진료 돼요?"); an animal as the patient ("우리 강아지가 다리를 절어요") is not a symptom here;
* greeting only wins when no task class matched; with nothing at all the result is ``general``;
* while a reservation step waits for input, an answer-like message (phone, name, choice, yes/no,
  date, symptoms) continues that step and keeps the flow's action.

Emergency detection is the safety layer's job: this router never returns ``"emergency"``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import cast

from main.nlu.dates import has_date_preference, parse_date_preference
from main.nlu.normalizers import (
    Lexicon,
    PhraseHit,
    PhraseMatcher,
    extract_doctor_name,
    extract_name,
    extract_phone,
    has_past_tense,
    is_affirmative,
    is_negative,
    load_lexicon,
    normalize_text,
    parse_option_number,
    phrase_pattern,
    remove_phones,
)
from main.nlu.schemas import InfoTopic, Intent, ReservationAction, RouteDecision

# The most consequential action wins a tie ("예약 확인하고 취소하려고요" → cancel).
_ACTION_PRIORITY: tuple[ReservationAction, ...] = ("change", "cancel", "rebook", "check", "create")
_TOPIC_PRIORITY: tuple[InfoTopic, ...] = ("hours", "closed_days", "location", "contact", "other")

_MASK = "\x00"
_MAX_OPTIONS_GUESS = 20  # the router does not know how many options were shown; the step does

# --- symptom phrase extraction ------------------------------------------------------------------
# Particles that may follow a body part ("무릎이", "허리 쪽", "목도"); anything else means the
# syllables belong to another word (목요일, 등록, 머리카락).
_BODY_FOLLOWERS = ("이랑", "하고", "에서", "부분", "부위", "안쪽", "바깥쪽", "까지", "이나", "쪽", "이", "가",
                   "은", "는", "을", "를", "도", "에", "의", "뒤", "앞", "옆", "위", "아래", "랑", "과", "와",
                   "만", "좀", "나", "께")  # fmt: skip
_POSITIONS = "위쪽|아래쪽|앞쪽|뒤쪽|안쪽|바깥쪽|위|아래|앞|뒤|옆"
_COORDINATED_RE = re.compile(r"^\s*(?:이랑|랑|하고|과|와|및|이나|나|또는|그리고|이며|도)?\s*[,/·]?\s*$")
_CLAUSE_BREAK_RE = re.compile(r"[.!?;\n]")
_TERM_NEGATED_RE = re.compile(
    r"^\s*(?:은|는|이|가|도)?\s*(?:없(?!애)|안\s*(?:해|하|나|났|생)|아니|괜찮|멀쩡)"
)
# A symptom word negated in place: "안 아파요" (before), "아프지 않아요" / "통증은 없어요" (after);
# "없애" (= get rid of) is not "없" (= none): "통증 없애고 싶어요" still names the pain.
_PRED_NEGATED_BEFORE_RE = re.compile(r"(?<![가-힣])안\s*$")
_PRED_NEGATED_AFTER_RE = re.compile(
    r"^(?:\s*(?:지|진|지는|지도)\s*않|\s*(?:은|는|이|가|도)?\s*(?:없(?!애)|아니))"
)
# "무릎 말고 허리가 아파요": the excluded body part is not a symptom.
_PART_EXCLUDED_RE = re.compile(r"^\s*(?:은|는|이|가)?\s*(?:말고(?!도)|말구|빼고|아니고|아니라|제외)")
_FORWARD_WINDOW = 15  # chars from a body part to its predicate ("무릎이 너무 아파요")
_BACKWARD_WINDOW = 10  # predicate before the body part ("아픈 곳은 무릎이에요")

# --- history vs current complaint -------------------------------------------------------------------
# A symptom told as history ("10년 전에 무릎 수술을 했어요", "예전에 허리 디스크였어요", "작년에
# 발목을 다쳤었는데 지금은 괜찮아요") is not a current complaint. It is history when the rest of its
# clause is in the past tense *and* the episode is marked as remote or over: a remote time before it
# (N년/달 전, 예전, 작년, 어릴 때 ...), the discontinuous past -었었- ("다쳤었는데"), or a later
# resolution ("지금은 괜찮아요"); "다친 적이 있어요" (experience) is history by itself. Recent past
# stays current ("3일 전에 넘어졌어요", "어제 삐었어요"), and so does an onset ("10년 전부터 아파요").
# Clauses end at sentence punctuation or at connectives that carry their own tense (했는데, 아팠지만);
# 고/서 share the tense of the following verb ("10년 전에 다쳐서 수술했어요" is one past clause).
_HISTORY_CLAUSE_END_RE = re.compile(r"[.!?;\n]+|(?:는데|은데|인데|지만|더니)요?")
_REMOTE_PAST_RE = re.compile(
    r"(?:(?:\d{1,2}|몇|수|십|수십|여러|한|두|세|네|다섯)\s*(?:년|해|달|개월)\s*(?:정도\s*|쯤\s*)?전"
    r"|예전|옛날|작년|재작년|지난\s*해|오래\s*전|한참\s*전|과거|왕년"
    r"|어릴\s*(?:때|적)|어렸을\s*(?:때|적)|젊(?:을|었을)\s*(?:때|적)|학생\s*때"
    # "전에" = previously only at the start of the clause or after the speaker ("제가 전에"): not
    # "3일 전에" (recent) or "자기 전에" / "식사 전에" (before sleeping / a meal)
    r"|(?:^\s*|(?<=제가\s)|(?<=저는\s)|(?<=저도\s)|(?<=내가\s)|(?<=나는\s))전에)"
    r"(?!\s*(?:부터|에서부터))"
)
_RESOLVED_RE = re.compile(
    r"(?:지금은|이제는|지금|이젠|요즘은|현재는)\s*(?:다\s*|많이\s*|거의\s*|완전히\s*)?"
    r"(?:괜찮|멀쩡|나았|안\s*아프|좋아졌|회복|완치)|다\s*나았|완치"
)
_EXPERIENCE = r"(?<=[가-힣])\s+적(?:이|은|도)?\s*(?:있|많)"  # "다친 적이 있어요"
_EXPERIENCE_RE = re.compile(_EXPERIENCE)
_EXPERIENCE_AFTER_WORD_RE = re.compile(rf"^\S*{_EXPERIENCE}")  # right after the symptom word itself
_FINAL_SSANG_SIOT = 20  # final consonant ㅆ: the past marker fused into a syllable (했, 았, 었)


def _has_pluperfect(text: str) -> bool:
    """The discontinuous past -었었- ("다쳤었는데", "아팠었어요"): the episode is over."""
    return any(
        "가" <= a <= "힣" and (ord(a) - 0xAC00) % 28 == _FINAL_SSANG_SIOT and a not in "있겠" and b == "었"
        for a, b in zip(text, text[1:], strict=False)
    )


class _HistoryScope:
    """Decides whether a symptom mention at a position of ``text`` is told as history."""

    def __init__(self, text: str) -> None:
        self.text = text
        ends = [m.end() for m in _HISTORY_CLAUSE_END_RE.finditer(text)]
        self._ends = [e for e in ends if e < len(text)] + [len(text)]

    def _clause(self, pos: int) -> tuple[int, int]:
        lo = 0
        for end in self._ends:
            if pos < end:
                return lo, end
            lo = end
        return lo, len(self.text)

    def is_history(self, pos: int, *, predicate: bool) -> bool:
        """``predicate``: ``pos`` is the symptom word paired with a body part, so only a time said
        before it counts ("예전에 다쳤던 무릎이 요즘 아파요" is current: 아파요 is present tense)."""
        lo, hi = self._clause(pos)
        rest = self.text[pos:hi]
        if (_EXPERIENCE_AFTER_WORD_RE if predicate else _EXPERIENCE_RE).search(rest):
            return True
        if not has_past_tense(rest):
            return False
        scope = self.text[lo:pos] if predicate else self.text[lo:hi]
        return bool(
            _REMOTE_PAST_RE.search(scope) or _has_pluperfect(rest) or _RESOLVED_RE.search(self.text, hi)
        )


@dataclass(frozen=True)
class _SymptomModel:
    terms: PhraseMatcher  # conditions + services (stand-alone symptom terms)
    predicates: PhraseMatcher  # symptom words + negations
    body: re.Pattern[str]
    body_canonical: dict[str, str]  # alias without spaces -> canonical body part


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


@lru_cache(maxsize=4)
def _symptom_model(lex: Lexicon) -> _SymptomModel:
    terms = PhraseMatcher(
        [(alias, f"term:{canon}") for canon, aliases in lex.conditions.items() for alias in aliases]
        + [(alias, f"term:{canon}") for canon, aliases in lex.services.items() for alias in aliases]
    )
    stems = [stem for word in lex.symptom_words.values() for stem in word.stems]
    predicates = PhraseMatcher(
        [(stem, f"sym:{w.canonical}") for w in lex.symptom_words.values() for stem in w.stems]
        + [(neg, "neg") for neg in lex.negations]
        + [(decoy, "decoy") for decoy in lex.symptom_decoys]  # longer word wins, then dropped
    )
    canonical = {_compact(a): canon for canon, aliases in lex.body_parts.items() for a in aliases}
    spelled = {_compact(a): a for aliases in lex.body_parts.values() for a in aliases}
    alternatives = "|".join(phrase_pattern(spelled[k]) for k in sorted(spelled, key=lambda k: (-len(k), k)))
    followers = "|".join(sorted({*_BODY_FOLLOWERS, *map(phrase_pattern, stems)}, key=len, reverse=True))
    body = re.compile(
        r"(?:(?<![가-힣])|(?<=[쪽왼양른]))"  # word start, or "왼쪽무릎"/"오른무릎"/"양무릎"
        rf"(?P<part>{alternatives})"
        rf"(?:\s*(?:{_POSITIONS}))?"  # "무릎 위", "무릎 뒤쪽": a spot on the same part
        rf"(?=$|[^가-힣]|{followers})"
    )
    return _SymptomModel(terms, predicates, body, canonical)


def _nearest_predicate(
    text: str, preds: list[PhraseHit], group: list[tuple[int, int, str, int]], lo: int, hi: int
) -> PhraseHit | None:
    """The predicate of a coordinated body-part group: first one after it, else the last one before."""
    g_start, g_end = group[0][0], group[-1][1]
    for p in preds:
        in_reach = g_end <= p.start < hi and p.start - g_end <= _FORWARD_WINDOW
        if in_reach and not _CLAUSE_BREAK_RE.search(text[g_end : p.start]):
            return p
    for p in reversed(preds):
        in_reach = lo <= p.start and p.end <= g_start and g_start - p.end <= _BACKWARD_WINDOW
        if in_reach and not _CLAUSE_BREAK_RE.search(text[p.end : g_start]):
            return p
    return None


def extract_symptom_phrases(text: str) -> list[str]:
    """Short canonical symptom phrases, e.g. "무릎이 너무 아파요" → ``["무릎 통증"]``.

    A body part only becomes a symptom when paired with a symptom word in the same clause
    ("허리가 아프고 다리가 저려요" → 허리 통증, 다리 저림); coordinated parts share one predicate
    ("무릎이랑 허리가 아파요"); a negated or excluded part is dropped ("무릎은 괜찮은데 허리가
    아파요", "허리 안 아파요", "무릎 통증은 없어요", "무릎 말고 허리가 아파요").
    One-syllable parts (목/등/배) never count alone, so "목요일" and "등록" give nothing.
    Stand-alone terms (두통, 어지럼증, 허리디스크, 내시경 ...) are returned by their canonical name.
    Past history is not a current symptom ("10년 전에 무릎 수술을 했어요" → ``[]``, see
    ``_HistoryScope``) unless a current complaint follows it ("... 요즘 다시 아파요" → 무릎 통증).
    """
    return _analyse_symptoms(text)[0]


def _analyse_symptoms(text: str) -> tuple[list[str], list[str]]:
    """(current symptom phrases, body parts / terms mentioned only as past history)."""
    lex = load_lexicon()
    model = _symptom_model(lex)
    t = remove_phones(normalize_text(text))
    scope = _HistoryScope(t)
    found: list[tuple[int, str]] = []
    history: list[tuple[int, str, bool]] = []  # (position, canonical, is a body part) told as history

    def keep(pos: int, canon: str, *, part: bool) -> None:
        if scope.is_history(pos, predicate=False):
            history.append((pos, canon, part))
        else:
            found.append((pos, canon))

    masked = t
    for hit in model.terms.find(t):
        if not _TERM_NEGATED_RE.match(t[hit.end :]):  # "두통은 없는데", "설사는 안 하는데"
            keep(hit.start, hit.labels[0].split(":", 1)[1], part=False)
        masked = masked[: hit.start] + _MASK * (hit.end - hit.start) + masked[hit.end :]

    preds = [
        PhraseHit(p.start, p.end, p.phrase, ("neg",))
        if _PRED_NEGATED_BEFORE_RE.search(masked[: p.start]) or _PRED_NEGATED_AFTER_RE.match(masked[p.end :])
        else p
        for p in model.predicates.find(masked)
        if p.labels[0] != "decoy"
    ]
    # Reduplicated mimetic words are one predicate: "근질근질", "욱신욱신", "쿡쿡".
    for i in range(len(preds) - 1, 0, -1):
        if preds[i].start == preds[i - 1].end and preds[i].labels == preds[i - 1].labels:
            prev = preds.pop(i - 1)
            preds[i - 1] = PhraseHit(prev.start, preds[i - 1].end, prev.phrase, prev.labels)
    # (start, end, canonical part, syllables as written): "몸" is 온몸 but one syllable.
    parts = [
        (m.start(), m.end(), model.body_canonical[_compact(m["part"])], len(_compact(m["part"])))
        for m in model.body.finditer(masked)
    ]
    groups: list[list[tuple[int, int, str, int]]] = []
    for part in parts:
        if groups and _COORDINATED_RE.match(masked[groups[-1][-1][1] : part[0]]):
            groups[-1].append(part)
        else:
            groups.append([part])

    used: set[tuple[int, int]] = set()
    for i, group in enumerate(groups):
        if _PART_EXCLUDED_RE.match(masked[group[-1][1] :]):
            continue
        lo = groups[i - 1][-1][1] if i else 0
        hi = groups[i + 1][0][0] if i + 1 < len(groups) else len(masked)
        pred = _nearest_predicate(masked, preds, group, lo, hi)
        if pred is None:
            # Unpaired: only a multi-syllable word carries meaning alone ("무릎 때문에요"; not "몸이").
            for start, _, canon, written in group:
                if written >= 2:
                    keep(start, canon, part=True)
            continue
        used.add((pred.start, pred.end))
        label = pred.labels[0]
        if label == "neg":
            continue
        symptom = label.split(":", 1)[1]
        for start, _, canon, _written in group:
            if scope.is_history(pred.start, predicate=True):
                history.append((start, canon, True))
            else:
                phrase = f"{canon} {symptom}"
                found.append((start, lex.pair_canonical.get(phrase, phrase)))

    current = [  # unpaired, non-negated symptom words told in the present
        p
        for p in preds
        if (p.start, p.end) not in used
        and p.labels[0].startswith("sym:")
        and not scope.is_history(p.start, predicate=True)  # "작년에 넘어졌었어요"
    ]
    # A current complaint after the history brings it back: "10년 전에 무릎 수술을 했는데 요즘
    # 다시 아파요" → 무릎 통증, "전에 발목 삐었는데 또 삐었어요" → 발목 염좌, "예전에 허리
    # 디스크였는데 또 아파요" → 허리디스크.
    for pos, canon, is_part in history:
        later = next((p for p in current if p.start > pos), None)
        if later is None:
            continue
        if is_part:  # the symptom word now belongs to that part (a term keeps it separate)
            used.add((later.start, later.end))
            phrase = f"{canon} {later.labels[0].split(':', 1)[1]}"
            found.append((pos, lex.pair_canonical.get(phrase, phrase)))
        else:
            found.append((pos, canon))
    for pred in current:
        word = lex.symptom_words[pred.labels[0].split(":", 1)[1]]
        if word.standalone and (pred.start, pred.end) not in used:
            found.append((pred.start, word.canonical))

    phrases: list[str] = []
    for _, phrase in sorted(found, key=lambda item: item[0]):
        if phrase not in phrases:
            phrases.append(phrase)
    return phrases, [canon for _, canon, _ in history]


# --- routing ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Evidence:
    intents: Counter[str]
    actions: Counter[str]
    hints: Counter[str]
    topics: Counter[str]
    step_replies: int
    schedule_words: int
    availability: int


@lru_cache(maxsize=4)
def _routing_matcher(lex: Lexicon) -> PhraseMatcher:
    entries = [(p, f"intent:{k}") for k, phrases in lex.intents.items() for p in phrases]
    entries += [(p, "neutral:-") for p in lex.neutral]
    entries += [(p, f"action:{k}") for k, phrases in lex.actions.items() for p in phrases]
    entries += [(p, f"hint:{k}") for k, phrases in lex.action_hints.items() for p in phrases]
    entries += [(p, f"topic:{k}") for k, phrases in lex.info_topics.items() for p in phrases]
    entries += [(p, "step:reply") for p in lex.step_replies]
    entries += [(p, "schedule:-") for p in lex.schedule_words]
    entries += [(p, "avail:-") for p in lex.availability]
    return PhraseMatcher(entries)


def _collect(text: str) -> _Evidence:
    kinds = ("intent", "action", "hint", "topic", "step", "schedule", "avail")
    counters: dict[str, Counter[str]] = {k: Counter() for k in kinds}
    for hit in _routing_matcher(load_lexicon()).find(text):
        for label in hit.labels:
            kind, name = label.split(":", 1)
            if kind in counters:  # "neutral" phrases only consume their span
                counters[kind][name] += 1
    return _Evidence(
        counters["intent"],
        counters["action"],
        counters["hint"],
        counters["topic"],
        sum(counters["step"].values()),
        sum(counters["schedule"].values()),
        sum(counters["avail"].values()),
    )


def _answer_like(text: str, evidence: _Evidence, symptoms: list[str]) -> bool:
    """Does the message answer the question a reservation step just asked?

    Unambiguous answers (phone, a numbered choice, a doctor's name, an explicit yes) always count.
    Otherwise a hospital-info question is a topic change ("월요일에 쉬나요?", "주차는요?"), and a
    bare name, a no, dates, "다른 선생님" style replies and symptoms count as answers.
    """
    strong = (
        extract_phone(text) is not None
        or parse_option_number(text, _MAX_OPTIONS_GUESS) is not None
        or extract_doctor_name(text) is not None
    )
    if strong or is_affirmative(text):  # "네, 근데 주차는 되나요?" confirms first
        return True
    if sum(evidence.topics.values()):
        return False
    return (
        extract_name(text, expecting_name=True) is not None
        or is_negative(text)
        or has_date_preference(text)
        or evidence.step_replies > 0
        or bool(symptoms)
    )


def looks_like_step_answer(text: str) -> bool:
    """Public form of the continuation test (for a graph step that needs it directly)."""
    t = normalize_text(text)
    return _answer_like(t, _collect(remove_phones(t)), extract_symptom_phrases(t))


_REFERENCE_DAY = date(2000, 1, 3)  # only *which* fields a date expression fills matters here


def _availability_evidence(t: str, evidence: _Evidence) -> tuple[int, int]:
    """(booking, closed_days) points of "진료 되나요?"-style questions: a booking when a concrete
    date or time is named ("담주 수욜 진료 되나요", "내일 진료 볼 수 있어요?"), whether the clinic
    opens when only a weekday is ("토요일 진료 돼요?"); alone it is too vague to count."""
    if not evidence.availability:
        return 0, 0
    pref = parse_date_preference(t, _REFERENCE_DAY)
    if pref.dates or pref.after or pref.before or pref.exact_time:
        return evidence.availability, 0
    return (0, evidence.availability) if pref.weekdays else (0, 0)


@lru_cache(maxsize=4)
def _patient_patterns(lex: Lexicon) -> tuple[re.Pattern[str], PhraseMatcher]:
    def alternation(words: list[str]) -> str:
        return "|".join(phrase_pattern(w) for w in sorted(set(words), key=lambda w: (-len(_compact(w)), w)))

    animals = alternation(list(lex.non_human_patients))
    parts = alternation([a for aliases in lex.body_parts.values() for a in aliases])
    # The animal as subject / topic / possessor ("강아지가", "고양이는요", "강아지 다리가").
    subject = re.compile(
        rf"(?<![가-힣])(?:{animals})(?:(?:이|가|는|은|의|도)요?(?![가-힣])|\s*(?:{parts})(?=[^가-힣]|이|가|은|는|을|를|도|$))"
    )
    return subject, PhraseMatcher((w, "harm") for w in lex.harm_to_speaker)


def _non_human_patient(t: str, lex: Lexicon) -> bool:
    """An animal is the patient ("우리 강아지가 다리를 절어요"), unless it hurt the speaker
    ("강아지가 물어서 손이 부었어요"): then the speaker is the patient."""
    subject, harm = _patient_patterns(lex)
    return subject.search(t) is not None and not harm.find(t)


def _pick(counts: Counter[str], priority: tuple[str, ...]) -> str | None:
    best = max(priority, key=lambda k: counts.get(k, 0))  # max() keeps the first of equal scores
    return best if counts.get(best, 0) > 0 else None


def _change_hint_is_booking(t: str, evidence: _Evidence) -> bool:
    """A generic change verb (바꾸/옮기) is about a booking when it moves a schedule: "시간 바꾸고
    싶어요", "금요일로 옮겨 주세요", "다른 선생님으로 바꿔 주세요" — not "자세를 바꿀 때 아파요"."""
    if not evidence.hints["change"]:
        return False
    return bool(evidence.schedule_words or evidence.step_replies) or has_date_preference(t)


def _pick_action(evidence: _Evidence, lex: Lexicon) -> ReservationAction | None:
    # change/cancel/rebook hints compete with action words ("예약 확인하고 시간 바꾸고 싶어요" =
    # change, "예약한 거 없애주세요" = cancel); the check hint only decides when nothing else does.
    strong = evidence.actions + Counter({k: n for k, n in evidence.hints.items() if k != "check"})
    present = {name for name, n in strong.items() if n > 0}
    for when, then in lex.action_combinations:  # "취소하고 다시 잡고 싶어요" = change
        if when <= present:
            return cast(ReservationAction, then)
    picked = _pick(strong, _ACTION_PRIORITY) or _pick(evidence.hints, _ACTION_PRIORITY)
    return cast(ReservationAction, picked) if picked else None


def _decide(scores: dict[str, int], greeting: int) -> Intent:
    """Booking beats hospital info on a tie (deferred bookings are already neutralised by the
    lexicon), both beat symptom_doctor (symptoms + "예약해 주세요" is a booking), greeting only
    wins when nothing else matched."""
    booking, info = scores["reservation"], scores["hospital_info"]
    if booking and booking >= info:
        return "reservation"
    if info:
        return "hospital_info"
    if scores["symptom_doctor"]:
        return "symptom_doctor"
    return "greeting" if greeting else "general"


def _confidence(scores: dict[str, int], intent: str) -> float:
    """Heuristic, not calibrated: grows with the winning count and its margin over the runner-up."""
    if intent == "general":
        return 0.3
    top = scores.get(intent, 0)
    runner_up = max((v for k, v in scores.items() if k != intent), default=0)
    return round(min(0.9, 0.5 + 0.1 * top + 0.1 * max(top - runner_up, 0)), 2)


def route_without_llm(
    text: str, *, active_step: str | None = None, active_action: ReservationAction | None = None
) -> RouteDecision:
    """Route one user message without an LLM. Deterministic; never returns ``emergency``.

    ``active_step``: the reservation step waiting for an answer, if any. ``active_action``: the flow
    that step belongs to; an answer to a step keeps that action ("2번으로 변경해주세요" while
    choosing a slot is a choice, not a request to change an existing booking).
    """
    lex = load_lexicon()
    t = normalize_text(text)
    evidence = _collect(remove_phones(t))
    non_human = _non_human_patient(t, lex)
    symptoms, history = ([], []) if non_human else _analyse_symptoms(t)
    identity = sum(x is not None for x in (extract_phone(t), extract_name(t), extract_doctor_name(t)))
    avail_booking, avail_closed = _availability_evidence(t, evidence)
    if avail_closed:
        evidence.topics["closed_days"] += avail_closed

    booking = evidence.intents["reservation"] + sum(evidence.actions.values()) + identity + avail_booking
    booking += int(_change_hint_is_booking(t, evidence))
    # Past history is no current symptom, but it is still a medical question ("10년 전에 무릎 수술을
    # 했어요" → which doctor), so it counts as symptom_doctor evidence; an animal patient does not.
    medical = 0 if non_human else evidence.intents["symptom_doctor"] + int(bool(symptoms or history))
    scores: dict[str, int] = {
        "hospital_info": sum(evidence.topics.values()),
        "reservation": booking,
        "symptom_doctor": medical,
    }
    greeting = evidence.intents["greeting"]

    continues = bool(active_step) and _answer_like(t, evidence, symptoms)
    intent: Intent = "reservation" if continues else _decide(scores, greeting)

    action: ReservationAction = "none"
    if continues:
        action = active_action or "none"
    elif intent == "reservation":
        action = _pick_action(evidence, lex) or "create"  # no action word: a new booking

    topic: InfoTopic | None = None
    if intent == "hospital_info":
        topic = cast(InfoTopic, _pick(evidence.topics, _TOPIC_PRIORITY) or "other")

    confidence = 0.8 if continues else _confidence({**scores, "greeting": greeting}, intent)
    return RouteDecision(
        intent=intent,
        action=action,
        symptoms=symptoms,
        info_topic=topic,
        continues_current_step=continues,
        confidence=confidence,
    )


__all__ = ["extract_symptom_phrases", "looks_like_step_answer", "route_without_llm"]

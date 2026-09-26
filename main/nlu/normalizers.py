"""Deterministic normalisers for Korean patient messages (phone, name, gender, choices, yes/no).

Everything here is pure and conservative: when in doubt a function returns ``None``/``False``
instead of guessing, because a wrong name or phone number is worse than asking again.
The vocabulary lives in ``lexicon.yaml`` (data, not code); this module also hosts the lexicon
loader and the leftmost-longest :class:`PhraseMatcher` shared with the fallback router.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml

LEXICON_PATH = Path(__file__).with_name("lexicon.yaml")

_HANGUL = "가-힣"
_WORD_CHARS = "0-9a-zᄀ-ᇿ㄰-㆏가-힣"  # incl. jamo (NFKC turns ㅇ into U+110B)


def normalize_text(text: str) -> str:
    """NFKC (full-width digits/tilde → ASCII, composed Hangul), collapsed whitespace, stripped."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


_FINAL_SSANG_SIOT = 20  # index of the final consonant ㅆ in a composed Hangul syllable
_NON_PAST_SSANG_SIOT = frozenset("있겠")  # 있어요 (exist), 겠 (future / presumptive)


def has_past_tense(text: str) -> bool:
    """Does ``text`` contain a past-tense predicate (했/았/었/였/졌/났/됐/셨 ...)?

    The past marker -았/었- always leaves a final ㅆ on the syllable it fuses with, so the check is
    morphological rather than a word list; 있 and 겠 are the common present/future exceptions.
    """
    return any(
        "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 == _FINAL_SSANG_SIOT and c not in _NON_PAST_SSANG_SIOT
        for c in text
    )


# ---------------------------------------------------------------------------------------------
# Lexicon
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SymptomWord:
    canonical: str
    standalone: bool
    stems: tuple[str, ...]


@dataclass(frozen=True, eq=False)  # identity hash: usable as an lru_cache key
class Lexicon:
    intents: Mapping[str, tuple[str, ...]]
    neutral: tuple[str, ...]  # consumed without scoring (deferred booking, past actions)
    actions: Mapping[str, tuple[str, ...]]
    action_hints: Mapping[str, tuple[str, ...]]  # pick the action, but are no booking evidence
    action_combinations: tuple[tuple[frozenset[str], str], ...]  # ({cancel, rebook}, change)
    schedule_words: tuple[str, ...]  # what a change hint may move ("시간 바꾸고 싶어요")
    availability: tuple[str, ...]  # "진료 되나요": booking only with a date, closed_days with a weekday
    info_topics: Mapping[str, tuple[str, ...]]
    step_replies: tuple[str, ...]
    affirmative_tokens: tuple[str, ...]
    affirmative_phrases: tuple[str, ...]
    negative_tokens: tuple[str, ...]
    negative_phrases: tuple[str, ...]
    negative_patterns: tuple[str, ...]
    surnames: frozenset[str]
    name_stopwords: tuple[str, ...]  # includes body parts, symptoms, conditions, services
    exact_stopwords: frozenset[str]
    body_parts: Mapping[str, tuple[str, ...]]
    symptom_words: Mapping[str, SymptomWord]
    pair_canonical: Mapping[str, str]
    negations: tuple[str, ...]
    conditions: Mapping[str, tuple[str, ...]]
    services: Mapping[str, tuple[str, ...]]
    symptom_decoys: tuple[str, ...]  # words embedding a symptom stem (아파트, 앞당기)
    non_human_patients: tuple[str, ...]  # 강아지, 고양이 ... as the subject of a complaint
    harm_to_speaker: tuple[str, ...]  # 물렸, 할퀴 ...: the animal hurt the speaker
    # Two-syllable words that start with a surname syllable (정말, 여기, 연락): never a 2-syllable name.
    everyday_words: frozenset[str] = frozenset()


def _syllables(phrase: str) -> int:
    return len(re.sub(r"\s+", "", phrase))


def _tokens(section: str, values: Any) -> tuple[str, ...]:
    """Whole-word answer tokens (may be one syllable: 네/예/응). Must be strings, not YAML booleans."""
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"lexicon: {section} must be a list of strings (quote yes/no/on/off)")
    return tuple(normalize_text(v).casefold() for v in values)


def _phrases(section: str, values: Any) -> tuple[str, ...]:
    """Validate a phrase list: strings of at least two characters (no single-syllable triggers)."""
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"lexicon: {section} must be a list of strings")
    out = []
    for value in values:
        phrase = normalize_text(value)
        if _syllables(phrase) < 2:
            raise ValueError(f"lexicon: single-syllable phrase {phrase!r} in {section}")
        out.append(phrase)
    return tuple(out)


def _phrase_groups(section: str, values: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(values, dict):
        raise ValueError(f"lexicon: {section} must be a mapping")
    return {str(k): _phrases(f"{section}.{k}", v) for k, v in values.items()}


def _everyday_words(listed: Any, surnames: frozenset[str], known: Iterable[str]) -> frozenset[str]:
    """Listed everyday words (validated) plus every two-syllable phrase the lexicon already knows
    that starts with a surname syllable (주차, 위치, 진행 ...): both are words, not names."""
    if not isinstance(listed, list) or not all(isinstance(v, str) for v in listed):
        raise ValueError("lexicon: names.everyday_words must be a list of strings")
    words = set()
    for word in listed:
        if not re.fullmatch(rf"[{_HANGUL}]{{2}}", word) or word[0] not in surnames:
            raise ValueError(f"lexicon: everyday word {word!r} is not two syllables starting with a surname")
        words.add(word)
    for phrase in known:
        compact = re.sub(r"\s+", "", phrase)
        if re.fullmatch(rf"[{_HANGUL}]{{2}}", compact) and compact[0] in surnames:
            words.add(compact)
    return frozenset(words)


def parse_lexicon(data: Mapping[str, Any]) -> Lexicon:
    """Build a validated :class:`Lexicon` from the YAML structure (see ``lexicon.yaml``)."""
    answers = data.get("answers", {})
    names = data.get("names", {})
    symptoms = data.get("symptoms", {})
    patients = data.get("patients", {})

    body_parts: dict[str, tuple[str, ...]] = {}
    for canon, aliases in (symptoms.get("body_parts") or {}).items():
        # Body parts may be one syllable (목/등/배): they only ever count paired with a symptom word.
        body_parts[str(canon)] = tuple(normalize_text(str(a)) for a in aliases)

    symptom_words: dict[str, SymptomWord] = {}
    for canon, spec in (symptoms.get("symptom_words") or {}).items():
        symptom_words[str(canon)] = SymptomWord(
            canonical=str(canon),
            standalone=bool(spec.get("standalone", False)),
            stems=_phrases(f"symptoms.symptom_words.{canon}", spec.get("stems", [])),
        )
    conditions = _phrase_groups("symptoms.conditions", symptoms.get("conditions") or {})
    services = _phrase_groups("symptoms.services", symptoms.get("services") or {})

    exact_stopwords = frozenset(str(s) for s in names.get("exact_stopwords", []))
    derived_stopwords: set[str] = set()
    for group in (body_parts, conditions, services):
        for canon, aliases in group.items():
            derived_stopwords.update(re.sub(r"\s+", "", w) for w in (canon, *aliases))
    for word in symptom_words.values():
        derived_stopwords.update(re.sub(r"\s+", "", s) for s in word.stems)
    derived_stopwords.update(re.sub(r"\s+", "", w) for w in patients.get("non_human", []))  # 강아지
    stopwords = [*_phrases("names.stopwords", names.get("stopwords", []))]
    stopwords += sorted(
        w for w in derived_stopwords if len(w) >= 2 and w not in stopwords and w not in exact_stopwords
    )

    for pattern in answers.get("negative_patterns", []):
        re.compile(pattern)  # fail fast on a broken pattern

    actions = _phrase_groups("actions", data.get("actions") or {})
    combinations = []
    for rule in data.get("action_combinations") or []:
        when, then = frozenset(rule["when"]), str(rule["then"])
        if not when <= set(actions) or then not in actions:
            raise ValueError(f"lexicon: action_combinations rule {rule!r} names an unknown action")
        combinations.append((when, then))

    intents = _phrase_groups("intents", data.get("intents") or {})
    action_hints = _phrase_groups("action_hints", data.get("action_hints") or {})
    info_topics = _phrase_groups("info_topics", data.get("info_topics") or {})
    neutral = _phrases("neutral", data.get("neutral", []))
    schedule_words = _phrases("schedule_words", data.get("schedule_words", []))
    availability = _phrases("availability", data.get("availability", []))
    step_replies = _phrases("step_replies", data.get("step_replies", []))
    affirmative_tokens = _tokens("answers.affirmative_tokens", answers.get("affirmative_tokens", []))
    affirmative_phrases = _phrases("answers.affirmative_phrases", answers.get("affirmative_phrases", []))
    negative_tokens = _tokens("answers.negative_tokens", answers.get("negative_tokens", []))
    negative_phrases = _phrases("answers.negative_phrases", answers.get("negative_phrases", []))
    surnames = frozenset(str(s) for s in names.get("surnames", []))
    known_phrases = [
        *(p for group in (intents, actions, action_hints, info_topics) for ps in group.values() for p in ps),
        *neutral, *schedule_words, *availability, *step_replies,
        *affirmative_tokens, *affirmative_phrases, *negative_tokens, *negative_phrases,
    ]  # fmt: skip

    return Lexicon(
        intents=intents,
        neutral=neutral,
        actions=actions,
        action_hints=action_hints,
        action_combinations=tuple(combinations),
        schedule_words=schedule_words,
        availability=availability,
        info_topics=info_topics,
        step_replies=step_replies,
        affirmative_tokens=affirmative_tokens,
        affirmative_phrases=affirmative_phrases,
        negative_tokens=negative_tokens,
        negative_phrases=negative_phrases,
        negative_patterns=tuple(str(p) for p in answers.get("negative_patterns", [])),
        surnames=surnames,
        name_stopwords=tuple(stopwords),
        exact_stopwords=exact_stopwords,
        body_parts=body_parts,
        symptom_words=symptom_words,
        pair_canonical={str(k): str(v) for k, v in (symptoms.get("pair_canonical") or {}).items()},
        negations=_phrases("symptoms.negations", symptoms.get("negations", [])),
        conditions=conditions,
        services=services,
        symptom_decoys=_phrases("symptoms.decoys", symptoms.get("decoys", [])),
        non_human_patients=_phrases("patients.non_human", patients.get("non_human", [])),
        harm_to_speaker=_phrases("patients.harm_to_speaker", patients.get("harm_to_speaker", [])),
        everyday_words=_everyday_words(names.get("everyday_words", []), surnames, known_phrases),
    )


@lru_cache(maxsize=4)
def load_lexicon(path: Path = LEXICON_PATH) -> Lexicon:
    with open(path, encoding="utf-8") as f:
        return parse_lexicon(yaml.safe_load(f))


# ---------------------------------------------------------------------------------------------
# Leftmost-longest phrase matching
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PhraseHit:
    start: int
    end: int
    phrase: str  # lexicon spelling
    labels: tuple[str, ...]  # e.g. ("action:check",)


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def _is_latin(chars: list[str]) -> bool:
    return all(c.isascii() and c.isalnum() for c in chars)


def phrase_pattern(phrase: str) -> str:
    """Regex for one phrase, ignoring spacing: Korean users write "진료시간" and "진료 시간" alike.

    No Korean word boundary is applied: callers that embed it in their own boundary logic (the
    body-part pattern) use it as is. :class:`PhraseMatcher` uses :func:`word_phrase_pattern`.
    Latin words (``mri``) match whole words only, so ``ct`` never fires inside ``doctor``.
    """
    chars = [c for c in phrase if not c.isspace()]
    body = r"\s*".join(re.escape(c) for c in chars)
    if _is_latin(chars):
        return rf"(?<![a-zA-Z0-9]){body}(?![a-zA-Z0-9])"
    return body


_WORD_START = rf"(?<![{_WORD_CHARS}])"


def word_phrase_pattern(phrase: str) -> str:
    """:func:`phrase_pattern` that respects Korean word boundaries.

    Spacing is free only for a match that starts a word ("진료 시간" = "진료시간", "몇시까지").
    A match that starts inside a word (a compound: "병원위치", "실손보험", "공휴일") must be
    written solid, so it can never reach into the next word: "실손" is not in "사실 손목",
    "제 예약" is not in "어제 예약", "문 닫" is not in "질문 닫기". Particles and endings may
    still follow a phrase ("예약하고", "위치가").
    """
    chars = [c for c in phrase if not c.isspace()]
    if _is_latin(chars) or len(chars) < 2:
        return phrase_pattern(phrase)
    solid = "".join(re.escape(c) for c in chars)
    return rf"(?:{_WORD_START}{phrase_pattern(phrase)}|{solid})"


class PhraseMatcher:
    """Matches many phrases at once, leftmost-longest and non-overlapping.

    One combined alternation (longest phrases first) means a longer phrase always wins at a
    position: "재예약" is never also counted as "예약", "진료시간" never as "진료". Phrases follow
    Korean word boundaries (:func:`word_phrase_pattern`).
    """

    def __init__(self, entries: Iterable[tuple[str, str]]) -> None:
        labels: dict[str, list[str]] = {}
        spelling: dict[str, str] = {}
        for phrase, label in entries:
            key = _key(phrase)
            if not key:
                continue
            spelling.setdefault(key, phrase)
            if label not in labels.setdefault(key, []):
                labels[key].append(label)
        self._labels = {k: tuple(v) for k, v in labels.items()}
        self._spelling = spelling
        ordered = sorted(labels, key=lambda k: (-len(k), k))
        self._regex = (
            re.compile("|".join(word_phrase_pattern(spelling[k]) for k in ordered), re.IGNORECASE)
            if ordered
            else None
        )

    def find(self, text: str) -> list[PhraseHit]:
        if self._regex is None:
            return []
        hits = []
        for m in self._regex.finditer(text):
            key = _key(m.group(0))
            hits.append(PhraseHit(m.start(), m.end(), self._spelling[key], self._labels[key]))
        return hits


# ---------------------------------------------------------------------------------------------
# Phone numbers
# ---------------------------------------------------------------------------------------------
# Korean mobile numbers: 010/011/016/017/018/019 (+82 10 ...), separators "-" (or a dash look-alike
# pasted from another app), ".", " " or none. 010 numbers always have a 4-digit middle part, the
# legacy 011/016–019 ones 3 or 4, so a mistyped "010-123-4567" is not accepted (re-ask instead).
# Digit lookarounds stop a longer digit string (an account number, 010-1234-56789) from matching.
_SEP = r"\s*[.\-‐‑‒–—―−]?\s*"
PHONE_RE = re.compile(
    rf"(?<![\d+])(?:\+\s*82{_SEP}0?|0)"
    rf"(?:(?P<p10>10){_SEP}(?P<m10>\d{{4}})|(?P<p>1[16789]){_SEP}(?P<m>\d{{3,4}}))"
    rf"{_SEP}(?P<tail>\d{{4}})(?!\d)"
)


def _format_phone(m: re.Match[str]) -> str:
    return f"0{m['p10'] or m['p']}-{m['m10'] or m['m']}-{m['tail']}"


def extract_phones(text: str) -> list[str]:
    """All mobile numbers in ``text``, normalised to ``010-1234-5678``, in order, without duplicates."""
    seen: list[str] = []
    for m in PHONE_RE.finditer(normalize_text(text)):
        phone = _format_phone(m)
        if phone not in seen:
            seen.append(phone)
    return seen


def extract_phone(text: str) -> str | None:
    phones = extract_phones(text)
    return phones[0] if phones else None


def normalize_phone(value: str) -> str | None:
    """Normalise a value that should be *only* a phone number (``"01012345678"`` → ``010-1234-5678``)."""
    m = PHONE_RE.fullmatch(normalize_text(value))
    return _format_phone(m) if m else None


def remove_phones(text: str) -> str:
    """Blank out phone numbers (same length) so their digits never look like dates or choices."""
    return PHONE_RE.sub(lambda m: " " * len(m.group(0)), text)


def mask_phone(phone: str) -> str:
    """``010-1234-5678`` → ``010-****-5678``; anything unparseable has every digit masked."""
    norm = normalize_phone(phone) or extract_phone(phone)
    if norm:
        head, middle, tail = norm.split("-")
        return f"{head}-{'*' * len(middle)}-{tail}"
    return re.sub(r"\d", "*", phone or "")


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------
# Copulas / honorifics that may follow a name. Longest first; stripped at most once.
_COPULA_SUFFIXES = (
    "이라고 합니다", "라고 합니다", "이라고 해요", "라고 해요",
    "입니다", "이에요", "예요", "이고요", "이구요", "인데요", "이고", "인데", "이요", "이야", "야",
)  # fmt: skip
_HONORIFICS = ("님", "씨")
_NAME_SUFFIXES = (*_COPULA_SUFFIXES, *_HONORIFICS, "요")  # "저는 X..." needs a copula, not an honorific
_SUFFIX_SET = frozenset(s.replace(" ", "") for s in _NAME_SUFFIXES)
# After an open (vowel-final) syllable the copula's 이 drops: "김구요"/"김구야" are "김철이요"/
# "김철이야". After a final consonant a bare 요/야 is a sentence ending ("정말요"), so there it only
# ends a full 3+ syllable name ("김민수요").
_SHORT_COPULAS = frozenset({"요", "야"})
_VERBAL_ENDINGS = ("요", "죠", "까", "니다")  # "정말요", "그렇죠": sentence endings, not names
# Case particles end a phrase, not a name: "나이는", "정보를", "여기로", "주치의", "소아과".
# ("을"/"은"/"이"/"가"/"도" are left out: 김가을, 이지은, 최하은 ... end with them.)
_PARTICLE_ENDINGS = ("는", "를", "에", "의", "로", "와", "과")
# One particle after an exact stop-word is still that word: "정보를", "남성분", "재진이".
_STOP_PARTICLES = frozenset("이가은는을를도에의로와과만요분")
_WEAK_MIN = 3
_BARE_FILLERS = frozenset({"저", "저는", "전", "제", "제가"})  # "저 홍길동이요", "제가 김민수예요"

# How much the context says "this word is a name". Two syllables starting with a surname syllable
# are everyday words far more often than names (정말, 이거, 연락, 여기), so a two-syllable name
# (김구, 권율, 이산) needs a naming cue and must not be an everyday word (lexicon):
#   explicit  "이름은/성함은 X"                                  2–4 syllables
#   named     "저는 X예요", X + copula in a name reply or a contact  2–4 syllables; two only if X
#             clause ("김구예요", "김구요"), X next to a phone number   is no everyday word
#   reply     a bare reply to "성함이?": named with a copula, else weak
#   weak      "환자 X", a bare word ("김철"), "X 선생님"          3–4 syllables
_Cue = Literal["explicit", "named", "reply", "weak"]


def _suffix_tail(suffixes: tuple[str, ...]) -> str:
    """Optional suffix after a name. A greedy name match swallows the first word of a glued
    multi-word suffix ("민준이라고 해요"), so the trailing 해요/합니다 is allowed after 라고."""
    alts = "|".join(r"\s*".join(map(re.escape, s.split())) for s in suffixes)
    return rf"(?:\s*(?:{alts}))?(?:(?<=라고)\s*(?:해요|합니다))?"


_NAME_TAIL = _suffix_tail(_NAME_SUFFIXES)
_COPULA_TAIL = _suffix_tail(_COPULA_SUFFIXES)

_STRONG_ANCHOR_RE = re.compile(
    r"(?:이름|성함|환자명|예약자\s*이름|예약자명|예약자)\s*(?:은|는|이|:|=)?\s*(?:요)?\s*[?.,:]?\s*"
    rf"([{_HANGUL}]+{_NAME_TAIL})"
)
_SELF_INTRO_RE = re.compile(rf"(?<![{_HANGUL}])(?:저는|전|저)\s+([{_HANGUL}]+{_COPULA_TAIL})")
_NEXT_WORD_RE = re.compile(rf"\s+([{_HANGUL}]+{_NAME_TAIL})")  # "김 철수입니다"
_PATIENT_RE = re.compile(rf"(?<![{_HANGUL}])환자(?:분)?\s*(?:은|는|:)?\s+([{_HANGUL}]+)")
_WORD_BEFORE_RE = re.compile(rf"(?<![{_HANGUL}])([{_HANGUL}]+)\s*[,/]?\s*$")
# After a phone number a separator is required: Hangul glued to the digits is a particle or a
# copula ("010-1234-5678인데 ...", "...이고", "...이랑"), never a name.
_WORD_AFTER_RE = re.compile(rf"^(?:\s*[,/]\s*|\s+)([{_HANGUL}]+{_NAME_TAIL})")
_CLAUSE_SPLIT_RE = re.compile(r"[.,!?;\n]+")


def _has_final_consonant(syllable: str) -> bool:
    return "가" <= syllable <= "힣" and (ord(syllable) - 0xAC00) % 28 != 0


@dataclass(frozen=True)
class _Stripped:
    stem: str
    suffix: str | None  # the suffix removed (spaces dropped), None if nothing was
    linked: bool  # a linking 이 was dropped with it ("권율이예요" → 권율)

    @property
    def copula(self) -> bool:
        return self.suffix is not None and self.suffix not in _HONORIFICS


def _strip_suffix(word: str, suffixes: tuple[str, ...] = _NAME_SUFFIXES) -> _Stripped:
    """Remove one copula/honorific suffix. After a consonant-final name the copula is linked by 이,
    which may also be the familiar suffix of a given name (민준 → 민준이): "김민준이예요",
    "민준이야", "민준이라고 해요" all name 김민준 / 민준, so that 이 is dropped with the suffix."""
    compact = re.sub(r"\s+", "", word)
    for suffix in suffixes:
        bare = suffix.replace(" ", "")
        stem = compact[: -len(bare)]
        if not compact.endswith(bare) or not stem:
            continue
        if bare in _SHORT_COPULAS and len(stem) < 3 and (len(stem) < 2 or _has_final_consonant(stem[-1])):
            continue
        linked = not bare.startswith("이") and bare not in _HONORIFICS
        if linked and len(stem) >= 3 and stem.endswith("이") and _has_final_consonant(stem[-2]):
            return _Stripped(stem[:-1], bare, True)
        return _Stripped(stem, bare, False)
    return _Stripped(compact, None, False)


def _valid_name(candidate: str, lex: Lexicon, *, min_len: int = 2) -> bool:
    """``min_len``–4 Hangul syllables, a common surname first, no stop-word inside."""
    if not re.fullmatch(rf"[{_HANGUL}]{{{min_len},4}}", candidate):
        return False
    if candidate.endswith(_VERBAL_ENDINGS) or candidate.endswith(_PARTICLE_ENDINGS):
        return False
    if candidate in lex.surnames:  # "황보" alone is a surname, not a name
        return False
    if candidate in lex.exact_stopwords or (
        candidate[:-1] in lex.exact_stopwords and candidate[-1] in _STOP_PARTICLES
    ):
        return False
    if any(stop in candidate for stop in lex.name_stopwords):
        return False
    compound = len(candidate) >= 3 and candidate[:2] in lex.surnames
    return compound or candidate[0] in lex.surnames


def _bare_reply(text: str, lex: Lexicon) -> str | None:
    """The name-shaped part of a short reply to "성함이 어떻게 되세요?", or ``None``.

    Accepted shapes: "홍길동(이에요)", "홍 길동", "홍길동 입니다", "네, 홍길동입니다", "저 홍길동이요".
    Anything else is a sentence, not a name ("이게 뭐예요", "주차 돼요?", "김도윤 선생님이요").
    """
    words = re.sub(rf"[^\s{_HANGUL}]", " ", remove_phones(text)).split()
    if words and (words[0] in _BARE_FILLERS or words[0] in lex.affirmative_tokens):
        words = words[1:]
    if len(words) >= 2 and words[0] in lex.surnames:  # "홍 길동", "남궁 민수"
        words = [words[0] + words[1], *words[2:]]
    if not words:
        return None
    tail = "".join(words[1:])
    naming_verb = words[0].endswith("라고") and tail in ("해요", "합니다")  # "윤서진이라고 해요"
    return words[0] + tail if not tail or tail in _SUFFIX_SET or naming_verb else None


def _two_syllable_ok(stripped: _Stripped, lex: Lexicon) -> bool:
    """A two-syllable name is no everyday word ("정말", "여기"), also with a dropped linking 이 put
    back: "고양이예요" is 고양이 and "나이예요" is 나이, not the names 고양 / 나이."""
    words = (stripped.stem, stripped.stem + "이") if stripped.linked else (stripped.stem,)
    return not any(w in lex.everyday_words or any(s in w for s in lex.name_stopwords) for w in words)


def name_candidates(text: str, *, expecting_name: bool = False) -> list[str]:
    """All plausible personal names in ``text``, most reliable pattern first.

    Patterns, strongest first: ``이름은/성함은 X``, ``저는 X입니다/인데요``, the word right before
    or after a phone number (``홍길동 010-...``), ``환자 X``, and — in a message that gives contact
    details (a phone number or a gender) — a clause that is only a name with a copula
    (``"남궁민수입니다. 연락처는 010-..."``). Every candidate must start with a
    common Korean surname (lexicon), contain no stop-word (예약/확인/증상/body parts/...) and not
    end in a particle, so "허리 통증입니다" or "예약확인 010-..." yield nothing.
    ``expecting_name=True`` (the assistant just asked for the name) also accepts a short reply that
    is only a name, e.g. ``"홍길동"``, ``"홍길동입니다"``, ``"네, 홍길동이요"`` or ``"민준이에요"``.

    Two-syllable names (김구, 권율, 이산) need a naming cue (see ``_Cue``): "이름은 김구요",
    "저는 권율이에요", "김구 010-...", or a reply/contact clause with a copula ("김구예요",
    "김구요", "이산이라고 해요"); a bare "김구", "환자 김구" or "김구 선생님" is not enough, and an
    everyday word never is ("정말 010-...", "여기요", "저는 여기예요").
    """
    lex = load_lexicon()
    t = normalize_text(text)
    asked_back = t.endswith("?")  # "정말이에요?", "김구요?" question the bot, they do not answer it
    found: list[str] = []

    def consider(raw: str, cue: _Cue, *, need_copula: bool = False) -> None:
        if re.sub(r"\s+", "", raw) in _SUFFIX_SET:  # "010-1234-5678 이에요": only the copula
            return
        stripped = _strip_suffix(raw, _COPULA_SUFFIXES if need_copula else _NAME_SUFFIXES)
        if need_copula and stripped.suffix is None:
            return
        if cue == "reply":
            cue = "named" if stripped.copula and not asked_back else "weak"
        if cue == "named" and len(stripped.stem) == 2 and not _two_syllable_ok(stripped, lex):
            return
        cand = stripped.stem
        if _valid_name(cand, lex, min_len=_WEAK_MIN if cue == "weak" else 2) and cand not in found:
            found.append(cand)

    for m in _STRONG_ANCHOR_RE.finditer(t):
        head = re.sub(r"\s+", "", m.group(1))
        spaced = _NEXT_WORD_RE.match(t, m.end()) if head in lex.surnames else None
        consider(head + spaced.group(1) if spaced else m.group(1), "explicit")  # "이름은 김 철수입니다"
    for m in _SELF_INTRO_RE.finditer(t):
        consider(m.group(1), "named", need_copula=True)
    for m in PHONE_RE.finditer(t):
        before = _WORD_BEFORE_RE.search(t[: m.start()])
        if before:
            consider(before.group(1), "named")
        after = _WORD_AFTER_RE.search(t[m.end() :])
        if after:
            consider(after.group(1), "named")
    for m in _PATIENT_RE.finditer(t):
        consider(m.group(1), "weak")
    if PHONE_RE.search(t) or extract_gender(t):
        for clause in _CLAUSE_SPLIT_RE.split(t):
            bare = _bare_reply(clause, lex)
            if bare:
                consider(bare, "named", need_copula=True)
    if expecting_name:
        bare = _bare_reply(t, lex)
        if bare:
            consider(bare, "reply")
    return found


def extract_name(text: str, *, expecting_name: bool = False) -> str | None:
    candidates = name_candidates(text, expecting_name=expecting_name)
    return candidates[0] if candidates else None


_DOCTOR_RE = re.compile(
    rf"(?<![{_HANGUL}])([{_HANGUL}]{{2,4}})\s*(?:의사\s*선생님|선생님|교수님|원장님|센터장님|전문의|선생|교수|원장|쌤)"
)
# A doctor the user turns down: "김도윤 선생님 말고", "김도윤 교수님은 빼고", "김도윤 선생님 아닌 분",
# "김도윤 선생님 싫어요", "김도윤 선생님한테는 안 갈래요". ("아니면" = "or" and "아닌가요?" = "isn't
# it ...?" are not refusals; "안 되나요?" is left out because it usually asks for that doctor.)
_DOCTOR_DECLINED_RE = re.compile(
    r"^\s*(?:께서는|한테는|에게는|께는|은|는|이|가|을|를|도)?\s*(?:좀|진짜|정말)?\s*"
    r"(?:말고(?!도)|말구|빼고|빼\s*주|제외|아닌(?!가|지)|아니고|아니라|싫|별로|피하|피해|안\s*(?:갈|볼|받))"
)


def _doctor_mentions(text: str) -> list[tuple[str, bool]]:
    """Name-shaped doctor mentions in order, each with whether the user declines that doctor."""
    lex = load_lexicon()
    t = normalize_text(text)
    return [
        (m.group(1), bool(_DOCTOR_DECLINED_RE.match(t[m.end() :])))
        for m in _DOCTOR_RE.finditer(t)
        if _valid_name(m.group(1), lex, min_len=_WEAK_MIN)
    ]


def extract_doctor_name(text: str) -> str | None:
    """A doctor asked for by name ("김도윤 선생님으로 할게요" → 김도윤); same checks as patient names.

    Whether that doctor exists is the repository's call (this only finds a name-shaped word);
    "여자 선생님", "다른 선생님", "원래 선생님", "소아과 선생님", "주치의 선생님" give ``None``, and a
    declined doctor is never the requested one ("김도윤 선생님 말고 박서준 선생님" → 박서준).
    """
    return next((name for name, declined in _doctor_mentions(text) if not declined), None)


def declined_doctor_names(text: str) -> list[str]:
    """Doctors the user turns down by name ("김도윤 선생님 말고 다른 분" → ["김도윤"])."""
    return [name for name, declined in _doctor_mentions(text) if declined]


# ---------------------------------------------------------------------------------------------
# Gender
# ---------------------------------------------------------------------------------------------
# "여자 선생님으로" describes the doctor, "여자친구가" someone else: not the patient's gender.
_NOT_PATIENT = r"(?!\s*(?:의사|선생|원장|교수|전문의|분으로|친구|아이|애))"
_GENDER_RE = re.compile(rf"(?<![{_HANGUL}])(남|여)(?:자|성){_NOT_PATIENT}")
_GENDER_FIELD_RE = re.compile(r"성별\s*(?:은|는|이|:)?\s*(남|여)")
_GENDER_ONLY_RE = re.compile(r"^\s*(남|여)\s*(?:요|이요|입니다)?\s*[.!]?\s*$")


def extract_gender(text: str) -> Literal["남", "여"] | None:
    """``남``/``여`` from "남자입니다", "여성이요", "성별: 남"; ``None`` if absent or contradictory."""
    t = normalize_text(text)
    values = {m.group(1) for m in _GENDER_RE.finditer(t)}
    values |= {m.group(1) for m in _GENDER_FIELD_RE.finditer(t)}
    only = _GENDER_ONLY_RE.match(t)
    if only:
        values.add(only.group(1))
    if len(values) != 1:
        return None
    return "남" if values.pop() == "남" else "여"


# ---------------------------------------------------------------------------------------------
# Numbered choices
# ---------------------------------------------------------------------------------------------
_ORDINAL_VALUES = {"첫": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "넷": 4, "네": 4, "다섯": 5,
                   "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}  # fmt: skip
# "첫째 주 화요일", "둘째 날" are calendar positions, not choices ("두 번째 주세요" still is one).
_NOT_CALENDAR = r"(?!\s*(?:주(?![세시셔])|날|달|해))"
_ORDINAL_RE = re.compile(
    rf"(?<![{_HANGUL}])(첫|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:번\s*)?째{_NOT_CALENDAR}"
)
_NUMBERED_RE = re.compile(
    rf"(?<![\d:/.\-~])(\d{{1,2}})\s*번(?!호|지|길|\s*방문)(?:\s*째{_NOT_CALENDAR})?(?!\s*째)"
)
_LAST_RE = re.compile(r"마지막|맨\s*끝|맨\s*뒤|끝\s*번")
# A bare digit is a choice only when no unit follows (3월 / 2일 / 3시 / 30분 / 2주 / 2개 ...).
_BARE_RE = re.compile(
    r"(?<![\d:/.\-~])(\d{1,2})(?!\s*(?:\d|[:/.\-~]\s*\d|월|일|시|분|년|주|개|명|살|세|층|호|회|차|박|달|번|"
    r"kg|cm|원|%|퍼센트))"
)
_NEGATED_AFTER_RE = re.compile(
    r"^\s*(?:번\s*째|번)?\s*(?:이요|요|은|는|거|것)?\s*(?:말고|말구|아니고|아니라|아니(?!면)|대신|빼고|제외|싫)"
)


def parse_option_number(text: str, n_options: int) -> int | None:
    """1-based choice among ``n_options`` shown options, or ``None``.

    Understands "2번", "2", "두 번째", "첫번째로", "마지막" and corrections ("1번 말고 2번" → 2).
    Phone numbers and date/time numbers ("3월 2일", "3시") are never choices; out-of-range and
    ambiguous answers ("1번이랑 2번 중에...") return ``None`` so the caller re-asks.
    """
    if n_options <= 0:
        return None
    t = remove_phones(normalize_text(text))
    explicit: list[tuple[int, int, int]] = []  # (start, end, value)
    explicit += [(m.start(), m.end(), int(m.group(1))) for m in _NUMBERED_RE.finditer(t)]
    explicit += [(m.start(), m.end(), _ORDINAL_VALUES[m.group(1)]) for m in _ORDINAL_RE.finditer(t)]
    explicit += [(m.start(), m.end(), n_options) for m in _LAST_RE.finditer(t)]
    candidates = explicit or [(m.start(), m.end(), int(m.group(1))) for m in _BARE_RE.finditer(t)]
    values = {v for _, end, v in candidates if not _NEGATED_AFTER_RE.match(t[end:])}
    if len(values) != 1:
        return None
    value = values.pop()
    return value if 1 <= value <= n_options else None


# ---------------------------------------------------------------------------------------------
# Yes / no
# ---------------------------------------------------------------------------------------------
_COUNTER_AFTER = r"(?!\s*(?:번|시|개|명|살|분|째|달|주|가지))"  # "네 번째", "세 시": numerals, not answers
_QUESTION_RE = re.compile(r"(?:\?|나요|까요|니까|을까|는지요|되나)[\s.!~]*$")


@lru_cache(maxsize=4)
def _answer_matchers(lex: Lexicon) -> tuple[re.Pattern[str], re.Pattern[str], PhraseMatcher, re.Pattern[str]]:
    def token_re(tokens: tuple[str, ...]) -> re.Pattern[str]:
        alts = "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True))
        return re.compile(rf"(?<![{_WORD_CHARS}])(?:{alts})+(?![{_WORD_CHARS}]){_COUNTER_AFTER}")

    phrases = PhraseMatcher(
        [(p, "yes") for p in lex.affirmative_phrases] + [(p, "no") for p in lex.negative_phrases]
    )
    negative_patterns = re.compile("|".join(f"(?:{p})" for p in lex.negative_patterns) or r"(?!)")
    return token_re(lex.affirmative_tokens), token_re(lex.negative_tokens), phrases, negative_patterns


def _answer_flags(text: str) -> tuple[bool, bool]:
    lex = load_lexicon()
    yes_tokens, no_tokens, phrases, negative_patterns = _answer_matchers(lex)
    t = normalize_text(text).casefold()
    labels = {label for hit in phrases.find(t) for label in hit.labels}
    yes = bool(yes_tokens.search(t)) or "yes" in labels
    if yes and _QUESTION_RE.search(t):
        # A question is not consent ("네?" = "pardon?", "확정됐나요?") unless it opens with a clear
        # yes followed by more words ("네, 근데 주차는 되나요?").
        opener = yes_tokens.match(t)  # t is already stripped by normalize_text
        yes = opener is not None and re.match(r"[\s,.!~]+\S", t[opener.end() :]) is not None
    no = bool(no_tokens.search(t)) or "no" in labels or bool(negative_patterns.search(t))
    return yes, no


def is_affirmative(text: str) -> bool:
    """Korean "yes" (네/예/응/좋아요/맞아요/그렇게 해주세요/진행해 주세요...).

    Any negative signal wins ("네 취소해 주세요", "안 좋아요"): at a confirmation step an
    ambiguous answer must never count as consent.
    """
    yes, no = _answer_flags(text)
    return yes and not no


def is_negative(text: str) -> bool:
    """Korean "no" / stop (아니요/아뇨/싫어요/취소/잠깐만요/다른 걸로/안 할게요...)."""
    return _answer_flags(text)[1]


__all__ = [
    "LEXICON_PATH",
    "PHONE_RE",
    "Lexicon",
    "PhraseHit",
    "PhraseMatcher",
    "SymptomWord",
    "declined_doctor_names",
    "extract_doctor_name",
    "extract_gender",
    "extract_name",
    "extract_phone",
    "extract_phones",
    "has_past_tense",
    "is_affirmative",
    "is_negative",
    "load_lexicon",
    "mask_phone",
    "name_candidates",
    "normalize_phone",
    "normalize_text",
    "parse_lexicon",
    "parse_option_number",
    "phrase_pattern",
    "remove_phones",
    "word_phrase_pattern",
]

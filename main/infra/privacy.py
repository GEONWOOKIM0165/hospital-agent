"""PII masking for logs, API payloads and anything shown back to users.

Patterns are bounded by ASCII-alphanumeric lookarounds (not ``\\b``): Hangul counts as a word
character in Python regexes, so ``\\b`` would miss "홍길동01012345678입니다", while a plain digit
lookaround would mask fragments of hex ids. Longer digit runs (order numbers, dates) never
match partially.

Personal names cannot be detected by patterns. Code that knows the current patient's name
binds it with :func:`redact_names`; :func:`current_names` exposes it to every place where text
leaves the process (log handler, outbound search queries).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel

_NOT_ALNUM_BEFORE = r"(?<![0-9A-Za-z])"
_NOT_ALNUM_AFTER = r"(?![0-9A-Za-z])"
# Between digit groups: '-', '.' or whitespace, tolerating spaces around the dash ("010 - 1234 - 5678").
_SEP = r"(?:\s{0,2}[-.]\s{0,2}|\s{1,2})?"
_AREA_SEP = r"(?:\s{0,2}[-.)]\s{0,2}|\s{1,2})?"
# Domestic trunk prefix "0", or the international "+82" (the trunk 0 is sometimes kept: "+82 010-…").
_TRUNK = r"(?:\+82[-.\s]?0?|0)"

# user@example.com — local part masked, domain kept for debuggability.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})"
)

# 주민등록번호 / 외국인등록번호: YYMMDD-[1-8]XXXXXX (hyphen optional).
_RRN_RE = re.compile(
    _NOT_ALNUM_BEFORE
    + r"[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[-\s]?[1-8][0-9]{6}"
    + _NOT_ALNUM_AFTER
)

# Korean mobile numbers (010/011/016/017/018/019).
_MOBILE_RE = re.compile(
    _NOT_ALNUM_BEFORE + _TRUNK + r"1[016789]" + _SEP + r"[0-9]{3,4}" + _SEP + r"[0-9]{4}" + _NOT_ALNUM_AFTER
)

# Landlines: Seoul 02, regional 031-064, internet phone 070.
_LANDLINE_RE = re.compile(
    _NOT_ALNUM_BEFORE
    + _TRUNK
    + r"(?:2|[3-6][1-5]|70)"
    + _AREA_SEP
    + r"[0-9]{3,4}"
    + _SEP
    + r"[0-9]{4}"
    + _NOT_ALNUM_AFTER
)

_RRN_MASK = "******-*******"

_KNOWN_NAMES: ContextVar[tuple[str, ...]] = ContextVar("hospital_agent_pii_names", default=())


def _digits(text: str) -> str:
    return re.sub(r"[^0-9]", "", text)


def mask_phone(phone: str) -> str:
    """``010-1234-5678`` / ``01012345678`` / ``+82 10-1234-5678`` → ``010-****-5678`` (last 4 digits kept)."""
    digits = _digits(phone or "")
    # International form of a domestic number (no domestic number starts with 8).
    if digits.startswith("82") and len(digits) >= 10:
        digits = "0" + digits[2:].lstrip("0")
    if not digits:
        return ""
    if len(digits) < 9:  # not a full phone number: keep at most the last 4 digits
        keep = 4 if len(digits) > 4 else 0
        return "*" * (len(digits) - keep) + digits[len(digits) - keep :]
    head = 2 if digits.startswith("02") else 3
    middle = len(digits) - head - 4
    return f"{digits[:head]}-{'*' * middle}-{digits[-4:]}"


def mask_name(name: str) -> str:
    """``홍길동`` → ``홍*동``, ``김철`` → ``김*``, ``남궁민수`` → ``남**수``, one character → ``*``."""
    name = (name or "").strip()
    if len(name) <= 1:
        return "*" * len(name)
    if len(name) == 2:
        return name[0] + "*"
    return name[0] + "*" * (len(name) - 2) + name[-1]


def _mask_email(match: re.Match[str]) -> str:
    local, domain = match.group(1), match.group(2)
    return f"{local[0]}***@{domain}"


def _usable_names(names: Iterable[str]) -> list[str]:
    # Longest first so "남궁민수" is masked before a shorter overlapping name; ties sorted for determinism.
    unique = {n.strip() for n in names if n and len(n.strip()) >= 2}
    return sorted(unique, key=lambda n: (-len(n), n))


def redact(text: str, *, names: Iterable[str] = ()) -> str:
    """Mask e-mails, resident registration numbers and phone numbers; optionally also known names.

    Idempotent: ``redact(redact(x)) == redact(x)``. ``names`` shorter than two characters are
    ignored so that a single syllable never blanket-masks ordinary words.
    """
    if not text:
        return text
    out = _EMAIL_RE.sub(_mask_email, text)
    out = _RRN_RE.sub(_RRN_MASK, out)
    out = _MOBILE_RE.sub(lambda m: mask_phone(m.group(0)), out)
    out = _LANDLINE_RE.sub(lambda m: mask_phone(m.group(0)), out)
    for name in _usable_names(names):
        out = out.replace(name, mask_name(name))
    return out


def _as_plain_data(value: Any) -> dict[str, Any] | None:
    """Field dict of a pydantic model / dataclass instance; ``None`` for anything else or on failure."""
    try:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
    except Exception:  # e.g. a dataclass holding a lock (deepcopy fails): fall back to its string form
        return None
    return None


def redact_data(value: Any, *, names: Iterable[str] = ()) -> Any:
    """Recursively apply :func:`redact` inside containers, pydantic models and dataclasses.

    Any other object (an exception, a domain object with a custom ``__str__`` …) is replaced by
    its redacted string form when that string contains PII — log formatters stringify objects,
    so passing them through untouched would leak. Objects whose text is clean keep their type.
    """
    names = tuple(names)
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return redact(value, names=names)
    if isinstance(value, Mapping):
        return {
            (redact(k, names=names) if isinstance(k, str) else k): redact_data(v, names=names)
            for k, v in value.items()
        }
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # namedtuple
        return type(value)(*(redact_data(v, names=names) for v in value))
    if isinstance(value, list | tuple | set | frozenset):
        return type(value)(redact_data(v, names=names) for v in value)
    structured = _as_plain_data(value)
    if structured is not None:
        return redact_data(structured, names=names)
    text = str(value)
    masked = redact(text, names=names)
    return value if masked == text else masked


def contains_pii(text: str) -> bool:
    """True when :func:`redact` would change ``text`` (pattern-based; names are not detectable)."""
    return bool(text) and redact(text) != text


@contextmanager
def redact_names(*names: str) -> Iterator[None]:
    """Treat these personal names (e.g. the patient in the current turn) as PII inside the block.

    Contextvar-based, so concurrent requests (threads or asyncio tasks) never see each other's names.
    """
    token = _KNOWN_NAMES.set(tuple(_usable_names((*_KNOWN_NAMES.get(), *names))))
    try:
        yield
    finally:
        _KNOWN_NAMES.reset(token)


def current_names() -> tuple[str, ...]:
    """Names bound by the innermost enclosing :func:`redact_names` block (empty outside any block)."""
    return _KNOWN_NAMES.get()

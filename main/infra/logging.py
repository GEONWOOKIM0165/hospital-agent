"""Structured ``key=value`` logging with PII redaction on the root handler.

The redaction filter sits on the *handler* (not the root logger): logger-level filters do not
run for records propagated from child loggers, handler filters do. It formats the message
with its args first and redacts the result, so a phone number hidden inside a dict argument
or an exception message is masked as well.

Correlation fields (``thread_id``, ``turn_id`` …) are bound per request with
:func:`log_context`; names known to belong to the current patient are masked with
:func:`redact_names` (names cannot be detected by patterns).
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, TextIO

from main.infra.privacy import current_names, redact, redact_data, redact_names

__all__ = [
    "ContextFilter",
    "KeyValueFormatter",
    "PiiRedactionFilter",
    "format_pairs",
    "format_value",
    "log_context",
    "log_event",
    "redact_names",
    "setup_logging",
]

_HANDLER_MARK = "_hospital_agent_handler"
# Chatty HTTP client loggers print request URLs (Supabase filters carry PII) at INFO.
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "openai")
_BASE_KEYS = ("ts", "level", "logger", "event", "msg")
_BARE_VALUE = re.compile(r'^[^\s="]+$')

_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("hospital_agent_log_context", default=None)


# --------------------------------------------------------------------------------------
# Context
# --------------------------------------------------------------------------------------
@contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Attach ``fields`` to every record logged inside the block (contextvar: thread- and task-safe)."""
    token = _CONTEXT.set({**(_CONTEXT.get() or {}), **fields})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


# --------------------------------------------------------------------------------------
# Filters and formatter
# --------------------------------------------------------------------------------------
class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.ctx = dict(_CONTEXT.get() or {})
        return True


class PiiRedactionFilter(logging.Filter):
    """Redacts the formatted message (msg % args), structured fields, context, traceback and stack text."""

    def filter(self, record: logging.LogRecord) -> bool:
        names = current_names()
        try:
            message = record.getMessage()
        except Exception:  # malformed %-args must not kill logging
            message = f"{record.msg!s} {record.args!r}"
        record.msg = redact(message, names=names)
        record.args = None
        for attr in ("fields", "ctx"):
            value = getattr(record, attr, None)
            if value:
                setattr(record, attr, redact_data(value, names=names))
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text, names=names)
        if record.stack_info:
            record.stack_info = redact(record.stack_info, names=names)
        return True


def format_value(value: Any) -> str:
    """Render one ``key=value`` value: bare when unambiguous, JSON-quoted otherwise."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if not isinstance(value, Mapping | list | tuple | set | frozenset):
        value = str(value)  # exceptions, datetimes, paths …: their text, quoted like any string
    if isinstance(value, str):
        return value if _BARE_VALUE.match(value) else json.dumps(value, ensure_ascii=False)
    if isinstance(value, set | frozenset):
        value = sorted(value, key=str)  # stable order for identical inputs
    # Containers: compact JSON is already unambiguous unless it holds whitespace.
    try:
        text = json.dumps(value, ensure_ascii=False, default=str, sort_keys=True, separators=(",", ":"))
    except TypeError:  # mixed-type keys cannot be sorted; logging must never raise
        text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return json.dumps(text, ensure_ascii=False) if re.search(r"\s", text) else text


def format_pairs(pairs: dict[str, Any]) -> str:
    return " ".join(f"{k}={format_value(v)}" for k, v in pairs.items())


class KeyValueFormatter(logging.Formatter):
    """``ts=… level=INFO logger=main.x event=booking_done slot_id=3`` (or ``msg="…"`` for plain records)."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        return datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds")

    def format(self, record: logging.LogRecord) -> str:
        pairs: dict[str, Any] = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
        }
        event = getattr(record, "event", None)
        extra: dict[str, Any] = {**(getattr(record, "ctx", None) or {})}
        if event:
            pairs["event"] = event
            extra.update(getattr(record, "fields", None) or {})
        else:
            pairs["msg"] = record.getMessage()
        for key, value in extra.items():
            pairs[f"f_{key}" if key in _BASE_KEYS else key] = value
        line = format_pairs(pairs)
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            line = f"{line}\n{record.exc_text}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


# --------------------------------------------------------------------------------------
# Setup and helpers
# --------------------------------------------------------------------------------------
def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    mapping = logging.getLevelNamesMapping()
    name = str(level).strip().upper()
    if name not in mapping:
        raise ValueError(f"unknown log level {level!r}")
    return mapping[name]


def setup_logging(level: str | int = "INFO", *, stream: TextIO | None = None) -> logging.Handler:
    """Install (once) a redacting key=value handler on the root logger; later calls only adjust level/stream."""
    resolved = _resolve_level(level)
    root = logging.getLogger()
    handler = next((h for h in root.handlers if getattr(h, _HANDLER_MARK, False)), None)
    if handler is None:
        handler = logging.StreamHandler(stream or sys.stderr)
        setattr(handler, _HANDLER_MARK, True)
        handler.addFilter(ContextFilter())
        handler.addFilter(PiiRedactionFilter())
        handler.setFormatter(KeyValueFormatter())
        root.addHandler(handler)
    elif stream is not None and isinstance(handler, logging.StreamHandler):
        handler.setStream(stream)
    root.setLevel(resolved)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(resolved, logging.WARNING))
    return handler


def log_event(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Log a named event with structured fields (redacted here too, in case no redacting handler is installed).

    The plain message is ``"event k=v …"`` so non-key=value handlers stay readable; the
    :class:`KeyValueFormatter` renders ``event`` and ``fields`` from the record attributes.
    """
    if not logger.isEnabledFor(level):
        return
    safe = redact_data(fields, names=current_names())
    message = f"{event} {format_pairs(safe)}".rstrip()
    logger.log(level, "%s", message, extra={"event": event, "fields": safe}, stacklevel=2)

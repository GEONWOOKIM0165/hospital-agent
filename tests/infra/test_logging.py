from __future__ import annotations

import io
import logging

import pytest

from main.infra.logging import (
    KeyValueFormatter,
    PiiRedactionFilter,
    format_value,
    log_context,
    log_event,
    redact_names,
    setup_logging,
)

RAW_PHONE = "010-1234-5678"
MASKED_PHONE = "010-****-5678"


@pytest.fixture
def restore_root_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    noisy = {name: logging.getLogger(name).level for name in ("httpx", "httpcore", "urllib3", "openai")}
    yield root
    for h in root.handlers[:]:
        if h not in handlers:
            root.removeHandler(h)
    root.setLevel(level)
    for name, lvl in noisy.items():
        logging.getLogger(name).setLevel(lvl)


def _ours(root: logging.Logger) -> list[logging.Handler]:
    return [h for h in root.handlers if getattr(h, "_hospital_agent_handler", False)]


def test_setup_logging_is_idempotent(restore_root_logging):
    root = restore_root_logging
    first = setup_logging("INFO", stream=io.StringIO())
    second = setup_logging("debug", stream=io.StringIO())
    assert first is second
    assert len(_ours(root)) == 1
    assert root.level == logging.DEBUG
    assert logging.getLogger("httpx").level == logging.WARNING
    with pytest.raises(ValueError):
        setup_logging("LOUD")


def test_root_handler_redacts_message_args_and_formats_key_value(restore_root_logging):
    buf = io.StringIO()
    setup_logging("INFO", stream=buf)
    log = logging.getLogger("main.test.logging")

    log.info("booking for %s phone=%s", "환자", RAW_PHONE)
    log.info("payload %s", {"phone": "01098765432", "note": "주민번호 900101-1234567"})
    log.debug("hidden %s", RAW_PHONE)  # below level

    out = buf.getvalue()
    assert RAW_PHONE not in out and "01098765432" not in out and "900101-1234567" not in out
    assert MASKED_PHONE in out and "010-****-5432" in out
    assert "hidden" not in out
    first = out.splitlines()[0]
    assert "level=INFO" in first and "logger=main.test.logging" in first
    assert f'msg="booking for 환자 phone={MASKED_PHONE}"' in first


def test_exceptions_and_child_loggers_are_redacted(restore_root_logging):
    buf = io.StringIO()
    setup_logging("INFO", stream=buf)
    try:
        raise RuntimeError(f"insert failed for {RAW_PHONE}")
    except RuntimeError:
        logging.getLogger("main.repository.deep.child").exception("repository error")
    out = buf.getvalue()
    assert "Traceback" in out and "RuntimeError: insert failed for 010-****-5678" in out
    assert RAW_PHONE not in out


def test_log_event_fields_context_and_known_names(restore_root_logging):
    buf = io.StringIO()
    setup_logging("INFO", stream=buf)
    log = logging.getLogger("main.test.events")
    with log_context(thread_id="t-1", turn_id=3), redact_names("홍길동"):
        log_event(
            log, "booking_confirmed", slot_id=42, phone=RAW_PHONE, patient="홍길동", ok=True, note="두 단어"
        )
        log.info("patient 홍길동 asked again")
    log_event(log, "after_context", hits=2)

    lines = buf.getvalue().splitlines()
    assert "event=booking_confirmed" in lines[0]
    for fragment in (
        "slot_id=42",
        f"phone={MASKED_PHONE}",
        "patient=홍*동",
        "ok=true",
        'note="두 단어"',
        "thread_id=t-1",
        "turn_id=3",
    ):
        assert fragment in lines[0]
    assert "홍길동" not in buf.getvalue() and RAW_PHONE not in buf.getvalue()
    assert "patient 홍*동 asked again" in lines[1]
    assert "thread_id" not in lines[2] and "hits=2" in lines[2]


def test_filter_works_with_caplog(caplog):
    caplog.handler.addFilter(PiiRedactionFilter())
    log = logging.getLogger("main.test.caplog")
    with caplog.at_level(logging.INFO):
        log.info("phone %s / %s", RAW_PHONE, {"alt": "01011112222"})
        log_event(log, "lookup", phone="010 3333 4444", level=logging.WARNING)
        try:
            raise ValueError(f"bad {RAW_PHONE}")
        except ValueError:
            log.exception("failed")
    assert (
        RAW_PHONE not in caplog.text
        and "01011112222" not in caplog.text
        and "010 3333 4444" not in caplog.text
    )
    assert MASKED_PHONE in caplog.text and "010-****-2222" in caplog.text and "010-****-4444" in caplog.text
    event = next(r for r in caplog.records if getattr(r, "event", None) == "lookup")
    assert event.levelno == logging.WARNING
    assert event.fields == {"phone": "010-****-4444"}
    assert event.getMessage() == "lookup phone=010-****-4444"


def test_malformed_format_args_do_not_raise():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "value %d", ("not-a-number",), None)
    assert PiiRedactionFilter().filter(record) is True
    assert "not-a-number" in record.getMessage()


def test_formatter_does_not_let_fields_override_base_keys():
    record = logging.LogRecord("main.x", logging.INFO, __file__, 1, "evt", None, None)
    record.event = "evt"
    record.fields = {"level": "fake", "count": 1}
    line = KeyValueFormatter().format(record)
    assert "level=INFO" in line and "f_level=fake" in line and "count=1" in line


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        (None, "null"),
        (True, "true"),
        (3, "3"),
        (0.5, "0.5"),
        ("abc", "abc"),
        ("a b", '"a b"'),
        ("", '""'),
        ({"b": 1, "a": [1, 2]}, '{"a":[1,2],"b":1}'),
        ('x"y', '"x\\"y"'),
    ],
)
def test_format_value(value, rendered):
    assert format_value(value) == rendered


# --------------------------------------------------------------------------------------
# Review additions
# --------------------------------------------------------------------------------------
def test_object_fields_are_redacted_not_stringified_raw(restore_root_logging):
    from pydantic import BaseModel

    class Patient(BaseModel):
        name: str
        phone: str

    buf = io.StringIO()
    setup_logging("INFO", stream=buf)
    log = logging.getLogger("main.test.objects")
    try:
        raise RuntimeError(f"insert failed for {RAW_PHONE}")
    except RuntimeError as exc:
        with redact_names("홍길동"):
            log_event(log, "booking_failed", error=exc, patient=Patient(name="홍길동", phone="01098765432"))
    out = buf.getvalue()
    assert RAW_PHONE not in out and "01098765432" not in out and "홍길동" not in out
    assert f'error="insert failed for {MASKED_PHONE}"' in out
    assert 'patient={"name":"홍*동","phone":"010-****-5432"}' in out


def test_format_value_handles_objects_sets_and_mixed_keys():
    assert format_value(RuntimeError("a b")) == '"a b"'
    assert format_value({"b", "a"}) == '["a","b"]'
    assert format_value({1: "x", "k": 2}) in ('{"1":"x","k":2}', '{"k":2,"1":"x"}')

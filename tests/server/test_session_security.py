"""Session ids are server-issued credentials: issuance, eviction (memory), and what the logs may carry."""

from __future__ import annotations

import logging
import re

import pytest
from fastapi.testclient import TestClient

import main.server.main as server
from main.infra.logging import ContextFilter
from main.safety.red_flags import screen
from main.server.main import SessionRegistry, create_app, session_log_tag
from tests.server.conftest import ADMIN

HEX_ID = re.compile(r"[0-9a-f]{32}")
NAME, PHONE = "송민아", "010-2468-1357"


def post(client: TestClient, message: str, session_id: str | None = None) -> dict:
    payload: dict = {"message": message}
    if session_id is not None:
        payload["session_id"] = session_id
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


class FakeMonotonic:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


# --------------------------------------------------------------------------------------
# Issuance: only ids the server handed out continue a conversation
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("chosen", ["1", "test", "web_client-01", "0" * 32, "a1b2c3d4" * 4])
def test_an_id_the_server_never_issued_starts_a_new_server_issued_session(client, chosen):
    body = post(client, "예약 확인해 주세요", chosen)
    assert body["session_id"] != chosen and HEX_ID.fullmatch(body["session_id"])
    service = client.app.state.service
    assert not service.exists(chosen)  # no thread was opened under the client's id
    assert client.app.state.sessions.get(chosen) is None


def test_an_issued_id_continues_its_conversation(client):
    first = post(client, "예약하고 싶어요")
    sid = first["session_id"]
    second = post(client, f"{NAME} {PHONE} 무릎이 아파요", sid)
    assert second["session_id"] == sid
    assert second["reservation_info"]["action"] == "create"  # the booking flow carried on
    assert len(client.app.state.service.history(sid)) == 4


def test_session_fixation_does_not_share_a_conversation(client):
    # The attacker plants id "1" in the victim's client. The victim's turns land in a session only
    # the victim was told about; the attacker re-using "1" gets yet another, empty session.
    victim = post(client, f"{NAME} {PHONE} 예약 확인해 주세요", "1")
    attacker = post(client, "예약 확인해 주세요", "1")
    assert len({victim["session_id"], attacker["session_id"], "1"}) == 3
    assert len(client.app.state.service.history(attacker["session_id"])) == 2  # nothing of the victim's


def test_after_a_restart_only_issued_shaped_persisted_threads_resume(settings, tmp_path):
    persistent = settings.model_copy(update={"checkpointer": f"sqlite:{tmp_path / 'cp.sqlite'}"})
    with TestClient(create_app(persistent, configure_logging=False)) as c:
        issued = post(c, "예약하고 싶어요")["session_id"]
        c.app.state.service.send("legacy1", "예약하고 싶어요")  # a pre-v2 thread under a chosen id
    with TestClient(create_app(persistent, configure_logging=False)) as c:  # "restart"
        resumed = post(c, "무릎이 아파요", issued)
        assert resumed["session_id"] == issued
        assert resumed["reservation_info"]["action"] == "create"
        legacy = post(c, "예약 확인해 주세요", "legacy1")
        assert legacy["session_id"] != "legacy1" and HEX_ID.fullmatch(legacy["session_id"])


def test_stream_applies_the_same_session_policy(client):
    resp = client.post("/chat/stream", json={"message": "안녕하세요", "session_id": "chosen"})
    final = [line for line in resp.text.splitlines() if line.startswith("data:")][-1]
    assert '"session_id":"chosen"' not in final.replace(" ", "")
    assert HEX_ID.search(final)


# --------------------------------------------------------------------------------------
# Eviction frees the conversation state (the checkpointer thread), not just the index entry
# --------------------------------------------------------------------------------------
def test_cap_eviction_deletes_the_evicted_sessions_thread(make_app, make_service, settings):
    service = make_service()
    app = create_app(
        settings,
        service_factory=lambda _s: service,
        configure_logging=False,
        session_registry=SessionRegistry(max_entries=1),
    )
    with TestClient(app) as c:
        old = post(c, "예약하고 싶어요")["session_id"]
        assert service.exists(old)
        new = post(c, "안녕하세요")["session_id"]
        assert not service.exists(old)  # freed, not merely unlisted
        assert service.exists(new)
        assert c.get("/sessions/list", headers=ADMIN).json()["sessions"] == [new]
        assert post(c, "무릎이 아파요", old)["session_id"] not in (old, new)  # never revived


def test_idle_ttl_eviction_deletes_the_thread(make_app, make_service, settings):
    service = make_service()
    tick = FakeMonotonic()
    registry = SessionRegistry(idle_ttl_s=60, monotonic=tick)
    app = create_app(
        settings, service_factory=lambda _s: service, configure_logging=False, session_registry=registry
    )
    with TestClient(app) as c:
        sid = post(c, "예약하고 싶어요")["session_id"]
        tick.now += 59
        assert post(c, "안녕하세요", sid)["session_id"] == sid  # activity renews the idle clock
        tick.now += 61
        fresh = post(c, "무릎이 아파요", sid)
        assert fresh["session_id"] != sid  # idle too long: a new session
        assert not service.exists(sid) and registry.get(sid) is None


def test_a_failed_thread_delete_does_not_fail_the_users_turn(make_service, settings, caplog):
    service = make_service()

    def broken_reset(session_id):
        raise RuntimeError("disk full")

    service.reset = broken_reset
    app = create_app(
        settings,
        service_factory=lambda _s: service,
        configure_logging=False,
        session_registry=SessionRegistry(max_entries=1),
    )
    with TestClient(app) as c, caplog.at_level(logging.WARNING, logger="main.server.main"):
        old = post(c, "안녕하세요")["session_id"]
        body = post(c, "안녕하세요")
        assert body["success"] is True
    assert any(session_log_tag(old) in r.getMessage() for r in caplog.records)
    assert not any(old in r.getMessage() for r in caplog.records)


def test_registry_never_evicts_a_session_in_use():
    reg = SessionRegistry(max_entries=1)
    held = reg.lock_for("a")
    reg.open("a", "t1")
    reg.open("b", "t2")  # over the cap, but "a" has a request holding its turn lock
    assert reg.get("a") is not None and reg.drain_evicted() == []
    del held
    import gc

    gc.collect()
    reg.open("c", "t3")
    assert [s.session_id for s in reg.summaries()] == ["c"]
    assert reg.drain_evicted() == ["a", "b"]
    assert reg.drain_evicted() == []  # drained exactly once


def test_registry_idle_ttl_hides_and_evicts_idle_records():
    tick = FakeMonotonic()
    reg = SessionRegistry(idle_ttl_s=10, monotonic=tick)
    reg.open("a", "t1")
    tick.now += 5
    reg.open("b", "t2")
    tick.now += 6  # a idle 11s, b idle 6s
    assert not reg.is_live("a") and reg.is_live("b")
    assert [s.session_id for s in reg.summaries()] == ["b"]
    reg.open("c", "t3")
    assert reg.drain_evicted() == ["a"]
    with pytest.raises(ValueError):
        SessionRegistry(idle_ttl_s=0)


def test_reaper_skips_a_session_that_was_resumed_before_it_ran():
    reg = SessionRegistry(max_entries=1)
    reg.open("a", "t1")
    reg.open("b", "t2")  # evicts a
    reg.open("a", "t3")  # a resumed (e.g. after a restart) before the reaper got to it; evicts b
    resets: list[str] = []

    class Service:
        def reset(self, session_id):
            resets.append(session_id)

    server._reap_evicted(Service(), reg)
    assert resets == ["b"]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, (server.DEFAULT_SESSION_MAX_ENTRIES, server.DEFAULT_SESSION_IDLE_TTL_S)),
        ({"SESSION_MAX_ENTRIES": "50", "SESSION_IDLE_TTL_SECONDS": "3600"}, (50, 3600)),
        ({"SESSION_IDLE_TTL_SECONDS": "0"}, (server.DEFAULT_SESSION_MAX_ENTRIES, None)),
        (
            {"SESSION_MAX_ENTRIES": "0", "SESSION_IDLE_TTL_SECONDS": "soon"},
            (server.DEFAULT_SESSION_MAX_ENTRIES, server.DEFAULT_SESSION_IDLE_TTL_S),
        ),
    ],
)
def test_session_limits_come_from_the_environment(monkeypatch, env, expected):
    for name in ("SESSION_MAX_ENTRIES", "SESSION_IDLE_TTL_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    reg = server.session_registry_from_env()
    assert (reg.max_entries, reg.idle_ttl_s) == expected


def test_the_lifespan_builds_the_registry_from_the_environment(make_app, monkeypatch):
    monkeypatch.setenv("SESSION_MAX_ENTRIES", "7")
    monkeypatch.setenv("SESSION_IDLE_TTL_SECONDS", "120")
    with TestClient(make_app()) as c:
        reg = c.app.state.sessions
        assert (reg.max_entries, reg.idle_ttl_s) == (7, 120)


# --------------------------------------------------------------------------------------
# Logs: a salted hash of the id, never the id itself next to safety classifications
# --------------------------------------------------------------------------------------
class _ContextCapture(logging.Handler):
    """Records with the server's log context attached, as the production handler sees them."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self.addFilter(ContextFilter())

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def captured_logs():
    handler = _ContextCapture()
    root, main_logger = logging.getLogger(), logging.getLogger("main")
    old_level = main_logger.level
    root.addHandler(handler)
    main_logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        root.removeHandler(handler)
        main_logger.setLevel(old_level)


def _rendered(record: logging.LogRecord) -> str:
    return " ".join(
        [record.getMessage(), repr(getattr(record, "ctx", {})), repr(getattr(record, "fields", {}))]
    )


def test_logs_carry_a_salted_session_tag_never_the_raw_id(client, captured_logs):
    sid = post(client, "안녕하세요")["session_id"]
    captured_logs.clear()
    post(client, "죽고 싶어요", sid)
    client.delete(f"/sessions/delete/{sid}", headers=ADMIN)
    assert captured_logs
    assert not [r for r in captured_logs if sid in _rendered(r)]
    tag = session_log_tag(sid)
    assert tag != sid[: len(tag)] and len(tag) == 12
    turn = [r for r in captured_logs if getattr(r, "event", None) == "chat_turn"]
    assert turn and turn[0].ctx.get("session") == tag
    screened = [r for r in captured_logs if r.getMessage().startswith("safety_screen")]
    assert screened and all(getattr(r, "ctx", {}).get("session") == tag for r in screened)
    deleted = [r for r in captured_logs if getattr(r, "event", None) == "session_deleted"]
    assert deleted and deleted[0].fields == {"session": tag}


def test_an_unknown_id_is_logged_hashed(client, captured_logs):
    body = post(client, "안녕하세요", "guessed-id")
    unknown = [r for r in captured_logs if getattr(r, "event", None) == "session_unknown"]
    assert unknown and unknown[0].fields == {"requested": session_log_tag("guessed-id")}
    assert unknown[0].ctx.get("session") == session_log_tag(body["session_id"])
    assert not [r for r in captured_logs if "guessed-id" in _rendered(r)]


def test_safety_screening_is_logged_at_debug_not_info(caplog):
    with caplog.at_level(logging.INFO, logger="main.safety.red_flags"):
        assert screen("죽고 싶어요").level == "crisis"
    assert not [r for r in caplog.records if r.name == "main.safety.red_flags"]
    with caplog.at_level(logging.DEBUG, logger="main.safety.red_flags"):
        screen("죽고 싶어요")
    debug = [r for r in caplog.records if r.name == "main.safety.red_flags"]
    assert debug and all(r.levelno == logging.DEBUG for r in debug)


def test_log_tags_are_salted_per_process(monkeypatch):
    before = session_log_tag("abc")
    monkeypatch.setattr(server, "_LOG_SALT", b"another-process!")
    assert session_log_tag("abc") != before

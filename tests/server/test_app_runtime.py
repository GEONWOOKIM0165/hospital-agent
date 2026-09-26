"""Server runtime: lifespan wiring, SQLite persistence, per-session serialisation, registry, entry points."""

from __future__ import annotations

import gc
import sqlite3
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import main.server.main as server
from main.server.main import ProgressReportingGraph, SessionRegistry, create_app
from main.services.conversation import ConversationService
from tests.server.conftest import ADMIN, parse_sse


def test_lifespan_builds_the_real_service_once_and_configures_logging(settings, monkeypatch):
    calls = []
    monkeypatch.setattr(server, "setup_logging", lambda level: calls.append(level))
    built = []
    real = ConversationService.from_settings

    def factory(s):
        built.append(s)
        return real(s)

    with TestClient(create_app(settings, service_factory=factory)) as c:
        assert isinstance(c.app.state.service, ConversationService)
        assert isinstance(c.app.state.service.graph, ProgressReportingGraph)
        assert c.post("/chat", json={"message": "안녕하세요"}).status_code == 200
        assert c.get("/server_state_check").json()["mode"] == "degraded"
    assert built == [settings]
    assert calls == [settings.log_level]


def test_sqlite_checkpointer_survives_restart_and_is_closed_on_shutdown(settings, tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    persistent = settings.model_copy(update={"checkpointer": f"sqlite:{db}"})

    with TestClient(create_app(persistent, configure_logging=False)) as c:
        keep = c.post("/chat", json={"message": "예약하고 싶어요"}).json()["session_id"]
        conn = c.app.state.service.checkpointer.conn
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("select 1")  # closed by the lifespan

    with TestClient(create_app(persistent, configure_logging=False)) as c:  # "restart"
        info = c.get(f"/sessions/info/{keep}", headers=ADMIN)
        assert info.status_code == 200
        assert info.json()["session_info"]["message_count"] == 2
        assert c.get("/sessions/list", headers=ADMIN).json()["sessions"] == []  # registry is per process
        body = c.post("/chat", json={"message": "무릎이 아파요", "session_id": keep}).json()
        assert body["session_id"] == keep  # an issued id resumes its persisted conversation
        assert body["reservation_info"]["action"] == "create"
        assert c.get("/sessions/list", headers=ADMIN).json()["sessions"] == [keep]


def test_turns_of_one_session_never_run_concurrently(make_app, make_service):
    service = make_service()
    real_send = service.send
    active: dict[str, int] = {}
    peak: dict[str, int] = {}
    guard = threading.Lock()

    def slow_send(session_id, text):
        with guard:
            active[session_id] = active.get(session_id, 0) + 1
            peak[session_id] = max(peak.get(session_id, 0), active[session_id])
        time.sleep(0.05)
        try:
            return real_send(session_id, text)
        finally:
            with guard:
                active[session_id] -= 1

    results = []
    with TestClient(make_app(service=service)) as c:
        same = c.post("/chat", json={"message": "처음 왔어요"}).json()["session_id"]
        service.send = slow_send

        def hit(message):
            results.append(c.post("/chat", json={"message": message, "session_id": same}).status_code)

        threads = [
            threading.Thread(target=hit, args=(m,)) for m in ("안녕하세요", "고마워요", "예약하고 싶어요")
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        history = service.history(same)
    assert results == [200, 200, 200]
    assert peak == {same: 1}
    assert [h["role"] for h in history] == ["user", "assistant"] * 4


# --------------------------------------------------------------------------------------
# SessionRegistry
# --------------------------------------------------------------------------------------
def test_registry_tracks_first_and_last_activity():
    reg = SessionRegistry()
    first = reg.open("a", "t1")
    reg.finish("a", "t2")
    again = reg.open("a", "t3")
    assert again is first
    summary = reg.summaries()[0]
    assert (summary.created_at, summary.last_seen, summary.turns) == ("t1", "t3", 1)


def test_registry_is_bounded_and_forgets_the_least_recently_active():
    reg = SessionRegistry(max_entries=2)
    reg.open("a", "t1")
    reg.open("b", "t2")
    reg.open("a", "t3")  # a is now the most recent
    reg.open("c", "t4")
    assert [s.session_id for s in reg.summaries()] == ["a", "c"]
    assert reg.get("b") is None
    assert reg.drain_evicted() == ["b"]  # queued so the server can delete b's conversation state


def test_turn_lock_outlives_removal_of_its_record_and_blocks_eviction():
    # A request still running (or waiting) for "a" holds this lock; forgetting the record must not
    # let a newcomer for "a" get a fresh lock and run a second turn concurrently.
    reg = SessionRegistry(max_entries=1)
    lock = reg.lock_for("a")
    reg.open("a", "t1")
    reg.open("b", "t2")  # over the cap, but a is in use: its record (and thread) is kept
    assert reg.get("a") is not None and reg.lock_for("a") is lock
    reg.remove("a")
    assert reg.get("a") is None and reg.lock_for("a") is lock
    assert reg.lock_for("b") is not lock
    del lock
    gc.collect()
    assert "a" not in reg._locks  # nobody holds it any more: no per-session memory is kept


def test_delete_waits_for_a_running_turn_and_leaves_no_ghost_session(make_app, make_service):
    service = make_service()
    real_send, real_reset = service.send, service.reset
    started, release = threading.Event(), threading.Event()
    order: list[str] = []

    def slow_send(session_id, text):
        started.set()
        assert release.wait(5)
        result = real_send(session_id, text)
        order.append("turn")
        return result

    def spy_reset(session_id):
        order.append("reset")
        real_reset(session_id)

    deleted: dict = {}
    with TestClient(make_app(service=service)) as c:
        d1 = c.post("/chat", json={"message": "처음 왔어요"}).json()["session_id"]
        service.send, service.reset = slow_send, spy_reset
        chat = threading.Thread(
            target=lambda: c.post("/chat", json={"message": "안녕하세요", "session_id": d1})
        )
        chat.start()
        assert started.wait(5)
        delete = threading.Thread(
            target=lambda: deleted.update(resp=c.delete(f"/sessions/delete/{d1}", headers=ADMIN))
        )
        delete.start()
        time.sleep(0.2)
        assert delete.is_alive()  # blocked behind the running turn, not resetting under it
        release.set()
        chat.join(10)
        delete.join(10)
        assert deleted["resp"].status_code == 200
        assert order == ["turn", "reset"]
        assert c.get(f"/sessions/info/{d1}", headers=ADMIN).status_code == 404
        assert c.get("/sessions/list", headers=ADMIN).json()["sessions"] == []


def test_stream_always_ends_even_when_the_turn_dies_with_a_base_exception(
    make_app, make_service, monkeypatch
):
    service = make_service()
    died = []
    monkeypatch.setattr(threading, "excepthook", lambda args: died.append(args.exc_type))

    def die(session_id, text):
        raise SystemExit("worker killed")

    service.send = die
    with TestClient(make_app(service=service)) as c:
        resp = c.post("/chat/stream", json={"message": "안녕하세요"})
    for thread in threading.enumerate():
        if thread.name == "chat-stream-turn":
            thread.join(5)
    assert died == [SystemExit]  # the BaseException still ends the worker; the stream did not hang
    events = parse_sse(resp.text)
    assert [e for e, _ in events] == ["error"]
    assert "worker killed" not in resp.text


def test_openapi_schema_and_docs_render(client):
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    for path in ("/server_state_check", "/chat", "/chat/stream", "/sessions/list"):
        assert path in paths
    assert client.get("/docs").status_code == 200


def test_registry_remove_and_finish_on_unknown_ids():
    reg = SessionRegistry()
    reg.finish("ghost", "t1")  # no-op
    assert reg.remove("ghost") is False
    reg.open("a", "t1")
    assert reg.remove("a") is True and reg.summaries() == []
    with pytest.raises(ValueError):
        SessionRegistry(max_entries=0)


def test_registry_is_thread_safe():
    reg = SessionRegistry()

    def worker(n):
        for i in range(200):
            reg.open(f"s{i % 20}", f"t{n}")
            reg.finish(f"s{i % 20}", f"t{n}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summaries = reg.summaries()
    assert len(summaries) == 20
    assert sum(s.turns for s in summaries) == 8 * 200


# --------------------------------------------------------------------------------------
# Progress wrapper
# --------------------------------------------------------------------------------------
class _FakeGraph:
    name = "fake"

    def __init__(self):
        self.invoked = []

    def invoke(self, input, config=None, **kwargs):
        self.invoked.append(kwargs)
        return {"via": "invoke"}

    def stream(self, input, config=None, **kwargs):
        yield ("updates", {"a": {"x": 1}})
        yield ("values", {"x": 1})
        yield ("updates", {"__interrupt__": ("stop",)})


def test_progress_wrapper_rebuilds_invoke_result_with_interrupts():
    graph = ProgressReportingGraph(_FakeGraph())
    seen = []
    token = server._PROGRESS_LISTENER.set(seen.append)
    try:
        result = graph.invoke({"q": 1}, {})
    finally:
        server._PROGRESS_LISTENER.reset(token)
    assert result == {"x": 1, "__interrupt__": ["stop"]}
    assert seen == ["a"]
    assert graph.name == "fake"  # everything else is delegated


def test_progress_wrapper_passes_through_without_listener_or_for_other_stream_modes():
    inner = _FakeGraph()
    graph = ProgressReportingGraph(inner)
    assert graph.invoke({}, {}) == {"via": "invoke"}
    token = server._PROGRESS_LISTENER.set(lambda node: None)
    try:
        assert graph.invoke({}, {}, stream_mode="updates") == {"via": "invoke"}
    finally:
        server._PROGRESS_LISTENER.reset(token)
    assert inner.invoked == [{}, {"stream_mode": "updates"}]


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------
def test_module_app_is_built_lazily_and_cached(monkeypatch, settings):
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    server._default_app.cache_clear()
    try:
        assert "app" not in vars(server)  # importing the module built nothing
        app = server.app
        assert isinstance(app, FastAPI) and server.app is app
    finally:
        server._default_app.cache_clear()
    with pytest.raises(AttributeError):
        _ = server.not_a_thing


def test_python_m_entry_point_runs_uvicorn_with_settings(monkeypatch, settings):
    configured = settings.model_copy(update={"api_host": "0.0.0.0", "api_port": 8123, "api_reload": True})
    monkeypatch.setattr(server, "get_settings", lambda: configured)
    monkeypatch.setattr(server, "setup_logging", lambda level: None)
    captured = {}
    monkeypatch.setattr(server.uvicorn, "run", lambda target, **kw: captured.update(target=target, **kw))
    server.main()
    assert captured == {
        "target": "main.server.main:create_app",
        "factory": True,
        "host": "0.0.0.0",
        "port": 8123,
        "reload": True,
        "log_config": None,
    }

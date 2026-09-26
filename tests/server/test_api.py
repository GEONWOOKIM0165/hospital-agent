"""HTTP contract of the chat API (v1 routes/shapes + v2 additions), driven through TestClient."""

from __future__ import annotations

import json
import logging
import re

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from main.server.main import APP_VERSION
from tests.server.conftest import ADMIN, parse_sse

# Deliberately not the "홍길동, 010-1234-5678" example the assistant itself shows in its prompts.
NAME, PHONE = "송민아", "010-2468-1357"
PHONE_DIGITS = "01024681357"
RAW_PII = (NAME, PHONE, PHONE_DIGITS, "2468-1357")
V1_KEYS = {"success", "response", "session_id", "reservation_info", "error", "error_step", "timestamp"}
V2_KEYS = {"pending_confirmation", "options", "response_kind", "safety_level"}
FROZEN_TS = "2025-09-30T10:00:00+09:00"


def post(client: TestClient, message: str, session_id: str | None = None) -> dict:
    payload: dict = {"message": message}
    if session_id is not None:
        payload["session_id"] = session_id
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def assert_no_raw_pii(text: str) -> None:
    for token in RAW_PII:
        assert token not in text, f"raw PII {token!r} leaked: {text[:300]}"


def reservations_of(repo):
    patient = repo.find_patient(NAME, PHONE)
    return repo.list_reservations(patient.patient_id) if patient else []


def new_session(client: TestClient, message: str = "안녕하세요") -> str:
    """Session ids are issued by the server: the first turn (no id) returns the one to reuse."""
    return post(client, message)["session_id"]


def reach_confirmation(client: TestClient) -> tuple[str, list[dict]]:
    first = post(client, "예약하고 싶어요")
    sid = first["session_id"]
    bodies = [
        first,
        post(client, f"{NAME} {PHONE} 무릎이 아파요", sid),
        post(client, "1번", sid),
        post(client, "2번", sid),
    ]
    assert bodies[-1]["pending_confirmation"] is True
    assert {b["session_id"] for b in bodies} == {sid}
    return sid, bodies


# --------------------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------------------
def test_health_reports_degraded_mode_and_backend(client):
    resp = client.get("/server_state_check")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "healthy",
        "timestamp": FROZEN_TS,
        "version": APP_VERSION,
        "mode": "degraded",
        "data_backend": "memory",
    }


def test_health_reports_llm_mode_when_an_llm_is_wired(make_app, make_service, fake_llm):
    with TestClient(make_app(service=make_service(llm=fake_llm))) as c:
        assert c.get("/server_state_check").json()["mode"] == "llm"


# --------------------------------------------------------------------------------------
# /chat
# --------------------------------------------------------------------------------------
def test_chat_without_session_id_issues_a_new_hex_session(client):
    body = post(client, "안녕하세요")
    assert set(body) == V1_KEYS | V2_KEYS
    assert re.fullmatch(r"[0-9a-f]{32}", body["session_id"])
    assert body["success"] is True and body["error"] is None
    assert body["response"].strip()
    assert body["timestamp"] == FROZEN_TS
    assert post(client, "안녕하세요")["session_id"] != body["session_id"]


def test_blank_session_id_means_new_session_like_v1(client):
    body = post(client, "안녕하세요", session_id="")
    assert re.fullmatch(r"[0-9a-f]{32}", body["session_id"])


def test_issued_session_id_is_kept_and_a_never_issued_one_is_replaced(client):
    sid = new_session(client)
    assert post(client, "고마워요", session_id=sid)["session_id"] == sid
    replaced = post(client, "안녕하세요", session_id="web_client-01")["session_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", replaced) and replaced not in (sid, "web_client-01")


def test_interrupt_then_resume_across_two_requests_books_only_after_yes(client, repo):
    sid, bodies = reach_confirmation(client)
    waiting = bodies[-1]
    assert waiting["response_kind"] == "confirmation"
    assert waiting["options"] == ["예", "아니오"]
    assert "확정할까요" in waiting["response"]
    assert reservations_of(repo) == []  # nothing written while the graph waits at interrupt()

    done = post(client, "예", sid)
    assert done["success"] is True and done["pending_confirmation"] is False
    assert "완료" in done["response"]
    info = done["reservation_info"]
    assert info["step"] == "done" and info["status"] == "completed"
    booked = reservations_of(repo)
    assert len(booked) == 1 and booked[0].doctor_name == info["last_booking"]["doctor_name"]


def test_declining_at_confirmation_writes_nothing(client, repo):
    sid, _ = reach_confirmation(client)
    body = post(client, "아니요", sid)
    assert body["pending_confirmation"] is False
    assert body["reservation_info"]["step"] == "choose_slot"
    assert reservations_of(repo) == []


def test_sessions_are_isolated(client):
    alice, _ = reach_confirmation(client)
    bob = new_session(client)
    other = post(client, "예", bob)
    assert other["session_id"] == bob and other["pending_confirmation"] is False
    assert post(client, "예", alice)["reservation_info"]["status"] == "completed"


def test_no_raw_phone_or_name_in_any_chat_or_admin_response(client):
    texts = []
    sid = None
    for message in ("예약하고 싶어요", f"{NAME} {PHONE} 무릎이 아파요", "1번", "2번", "예"):
        resp = client.post("/chat", json={"message": message, **({"session_id": sid} if sid else {})})
        sid = resp.json()["session_id"]
        texts.append(resp.text)
    texts.append(client.post("/chat", json={"message": f"{NAME} {PHONE_DIGITS} 예약 확인해 주세요"}).text)
    texts.append(client.get(f"/sessions/info/{sid}", headers=ADMIN).text)
    texts.append(client.get("/sessions/list", headers=ADMIN).text)
    for text in texts:
        assert_no_raw_pii(text)
    masked = json.loads(texts[1])["reservation_info"]
    assert masked["patient_name"] == "송*아" and masked["phone"] == "010-****-1357"


def test_emergency_message_is_flagged(client):
    body = post(client, "갑자기 가슴이 너무 아프고 숨이 안 쉬어져요")
    assert body["response_kind"] == "emergency" and body["safety_level"] == "emergency"
    assert "119" in body["response"]


def test_service_level_failure_is_a_200_with_success_false(client):
    service = client.app.state.service

    def broken_invoke(*_args, **_kwargs):
        raise RuntimeError("graph exploded")

    service.graph.invoke = broken_invoke
    body = post(client, "안녕하세요")
    assert body["success"] is False
    assert body["error"] == "internal_error" and body["error_step"] == "graph"
    assert "graph exploded" not in json.dumps(body, ensure_ascii=False)


# --------------------------------------------------------------------------------------
# Validation (422)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   \n\t "},
        {},
        {"message": None},
        {"message": "안녕", "session_id": "../../etc/passwd"},
        {"message": "안녕", "session_id": "a" * 65},
        {"message": "안녕", "session_id": "세션"},
        {"message": "안녕", "session_id": "has space"},
    ],
)
def test_invalid_requests_are_422(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_message_longer_than_the_configured_limit_is_422_without_echo(make_app, settings):
    small = settings.model_copy(update={"max_message_chars": 30})
    with TestClient(make_app(app_settings=small)) as c:
        ok = c.post("/chat", json={"message": "가" * 30})
        assert ok.status_code == 200
        too_long = f"{PHONE} " + "가" * 30
        resp = c.post("/chat", json={"message": too_long})
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"] == ["body", "message"] and detail[0]["type"] == "string_too_long"
        assert detail[0]["ctx"] == {"max_length": 30}
        assert PHONE not in resp.text and "input" not in detail[0]


def test_422_bodies_never_echo_the_rejected_input(client):
    resp = client.post("/chat", json={"message": "안녕", "session_id": f"{PHONE}!"})
    assert resp.status_code == 422
    assert PHONE not in resp.text
    assert all(set(item) <= {"type", "loc", "msg", "ctx"} for item in resp.json()["detail"])


# --------------------------------------------------------------------------------------
# Admin session routes
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/sessions/list"), ("get", "/sessions/info/{sid}"), ("delete", "/sessions/delete/{sid}")],
)
def test_admin_routes_require_the_token(client, method, path):
    path = path.format(sid=new_session(client))
    call = getattr(client, method)
    assert call(path).status_code == 401
    assert call(path, headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert call(path, headers={"X-Admin-Token": ""}).status_code == 401
    assert call(path, headers=ADMIN).status_code == 200


@pytest.mark.parametrize("token", [None, "", "   "])
def test_admin_routes_are_503_without_a_configured_token(make_app, settings, token):
    no_admin = settings.model_copy(update={"admin_token": None if token is None else SecretStr(token)})
    with TestClient(make_app(app_settings=no_admin)) as c:
        for path in ("/sessions/list", "/sessions/info/s1"):
            assert c.get(path, headers=ADMIN).status_code == 503
        assert c.delete("/sessions/delete/s1", headers=ADMIN).status_code == 503


def test_auth_is_checked_before_path_validation(client):
    assert client.get("/sessions/info/bad id!").status_code == 401
    assert client.get("/sessions/info/bad id!", headers=ADMIN).status_code == 422


def test_session_list_has_ids_and_timestamps_only(client):
    s1 = new_session(client, "안녕하세요")
    s2 = new_session(client, "예약하고 싶어요")
    post(client, "고마워요", s1)
    body = client.get("/sessions/list", headers=ADMIN).json()
    assert body["active_sessions"] == 2
    assert body["sessions"] == [s2, s1]  # least recently active first
    by_id = {d["session_id"]: d for d in body["details"]}
    assert by_id[s1] == {"session_id": s1, "created_at": FROZEN_TS, "last_seen": FROZEN_TS, "turns": 2}
    assert by_id[s2]["turns"] == 1


def test_session_info_is_the_masked_snapshot(client):
    sid, _ = reach_confirmation(client)
    body = client.get(f"/sessions/info/{sid}", headers=ADMIN).json()
    assert body["session_id"] == sid
    info = body["session_info"]
    assert info["pending_confirmation"] is True
    assert info["message_count"] == 7  # the confirmation question joins the history on resume
    assert info["reservation"]["phone"] == "010-****-1357"
    assert info["turns"] == 4 and info["created_at"] == FROZEN_TS
    assert "messages" not in info  # no raw conversation state


def test_unknown_sessions_are_404(client):
    assert client.get("/sessions/info/nope", headers=ADMIN).status_code == 404
    assert client.delete("/sessions/delete/nope", headers=ADMIN).status_code == 404


def test_delete_removes_state_and_registry_entry(client):
    sid, _ = reach_confirmation(client)
    resp = client.delete(f"/sessions/delete/{sid}", headers=ADMIN)
    assert resp.json() == {"message": "세션이 삭제되었습니다", "session_id": sid}
    assert client.get(f"/sessions/info/{sid}", headers=ADMIN).status_code == 404
    assert client.get("/sessions/list", headers=ADMIN).json()["sessions"] == []
    fresh = post(client, "예", sid)  # a deleted id is never revived: a new session, nothing pending
    assert fresh["session_id"] != sid and fresh["pending_confirmation"] is False
    assert client.get(f"/sessions/info/{sid}", headers=ADMIN).status_code == 404
    info = client.get(f"/sessions/info/{fresh['session_id']}", headers=ADMIN).json()
    assert info["session_info"]["message_count"] == 2


# --------------------------------------------------------------------------------------
# Errors, CORS
# --------------------------------------------------------------------------------------
def test_unhandled_error_is_a_generic_500_with_correlation_id(make_app, make_service, caplog):
    service = make_service()

    def boom(session_id, text):
        raise RuntimeError(f"db down for {PHONE}")

    service.send = boom
    with (
        TestClient(make_app(service=service), raise_server_exceptions=False) as c,
        caplog.at_level(logging.ERROR, logger="main.server.main"),
    ):
        resp = c.post("/chat", json={"message": "안녕하세요"}, headers={"Origin": "http://localhost:3000"})
    assert resp.status_code == 500
    body = resp.json()
    assert set(body) == {"success", "error", "correlation_id"}
    assert body["success"] is False and body["error"] == "internal_error"
    assert re.fullmatch(r"[0-9a-f]{32}", body["correlation_id"])
    assert "db down" not in resp.text and PHONE not in resp.text
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    logged = [r for r in caplog.records if body["correlation_id"] in r.getMessage()]
    assert logged and logged[0].exc_info is not None


def test_cors_allows_only_configured_origins(client):
    ok = client.options(
        "/chat",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    bad = client.options(
        "/chat",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers
    simple = client.get("/server_state_check", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_wildcard_cors_origin_is_ignored(make_app, settings):
    wild = settings.model_copy(update={"cors_origins": ["*", "https://app.example"]})
    with TestClient(make_app(app_settings=wild)) as c:
        evil = c.get("/server_state_check", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in evil.headers
        good = c.get("/server_state_check", headers={"Origin": "https://app.example"})
        assert good.headers["access-control-allow-origin"] == "https://app.example"


# --------------------------------------------------------------------------------------
# /chat/stream (SSE)
# --------------------------------------------------------------------------------------
def stream(client: TestClient, message: str, session_id: str | None = None) -> list[tuple[str, str]]:
    payload = {"message": message, **({"session_id": session_id} if session_id else {})}
    resp = client.post("/chat/stream", json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    return parse_sse(resp.text)


def test_stream_reports_nodes_then_the_final_chat_response(client):
    sid = new_session(client)
    events = stream(client, "안녕하세요", sid)
    kinds = [e for e, _ in events]
    assert kinds[-1] == "final" and set(kinds[:-1]) == {"progress"}
    nodes = [json.loads(d)["node"] for e, d in events if e == "progress"]
    assert nodes[0] == "safety_guard" and nodes[-1] == "response_generation"
    assert "manager_agent" in nodes
    labels = {json.loads(d)["node"]: json.loads(d)["label"] for e, d in events if e == "progress"}
    assert labels["safety_guard"] == "안전 확인"
    final = json.loads(events[-1][1])
    assert set(final) == V1_KEYS | V2_KEYS
    assert final["success"] is True and final["session_id"] == sid


def test_stream_handles_interrupt_and_resume_like_chat(client, repo):
    sid = json.loads(stream(client, "예약하고 싶어요")[-1][1])["session_id"]
    for message in (f"{NAME} {PHONE} 무릎이 아파요", "1번"):
        stream(client, message, sid)
    events = stream(client, "2번", sid)
    waiting = json.loads(events[-1][1])
    assert waiting["pending_confirmation"] is True and waiting["options"] == ["예", "아니오"]
    assert reservations_of(repo) == []
    assert "response_generation" not in [json.loads(d)["node"] for e, d in events if e == "progress"]

    events = stream(client, "예", sid)
    done = json.loads(events[-1][1])
    assert done["reservation_info"]["status"] == "completed"
    assert len(reservations_of(repo)) == 1
    for _, data in events:
        assert_no_raw_pii(data)


def test_stream_and_chat_agree_on_the_same_conversation(make_app, make_service):
    turns = ["예약하고 싶어요", f"{NAME} {PHONE} 무릎이 아파요", "1번"]

    def run(client: TestClient, send) -> list[dict]:
        bodies, sid = [], None
        for text in turns:
            body = send(client, text, sid)
            sid = body.pop("session_id")  # each server issues its own random id
            bodies.append(body)
        return bodies

    with TestClient(make_app(service=make_service())) as a:
        via_chat = run(a, post)
    with TestClient(make_app(service=make_service())) as b:
        via_stream = run(b, lambda c, t, sid: json.loads(stream(c, t, sid)[-1][1]))
    assert via_chat == via_stream


def test_stream_validates_like_chat(client):
    assert client.post("/chat/stream", json={"message": " "}).status_code == 422
    assert client.post("/chat/stream", json={"message": "hi", "session_id": "no/slash"}).status_code == 422


def test_stream_reports_unexpected_errors_in_band(make_app, make_service):
    service = make_service()

    def boom(session_id, text):
        raise RuntimeError(f"db down for {PHONE}")

    service.send = boom
    with TestClient(make_app(service=service)) as c:
        events = stream(c, "안녕하세요")
    assert [e for e, _ in events] == ["error"]
    body = json.loads(events[0][1])
    assert body["error"] == "internal_error" and re.fullmatch(r"[0-9a-f]{32}", body["correlation_id"])
    assert PHONE not in events[0][1]


def test_plain_chat_does_not_report_progress(client):
    # The wrapper is a pass-through without a listener: /chat keeps LangGraph's own invoke().
    service = client.app.state.service
    calls = []
    real_invoke = service.graph._graph.invoke

    def spy(*args, **kwargs):
        calls.append(1)
        return real_invoke(*args, **kwargs)

    service.graph._graph.invoke = spy
    post(client, "안녕하세요")
    assert calls == [1]

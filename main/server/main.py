"""FastAPI chat server over the one conversation API (``ConversationService``).

* v1 routes and response fields are kept; v2 only adds fields and ``POST /chat/stream``.
* One service (compiled graph + checkpointer + deps) is built in the lifespan and shared.
  Route handlers are plain ``def``: the synchronous graph runs in Starlette's threadpool
  instead of blocking the event loop. Turns of the *same* session are serialised by a
  per-session lock, so two concurrent requests never race on one checkpoint thread.
* Session admin routes require ``X-Admin-Token`` and only ever return masked data.
* Unhandled errors become ``{"success": false, "error": "internal_error", "correlation_id"}``;
  the traceback is logged (through the PII-redacting handler) under the same id and is never
  sent to the client.

Run with ``python -m main.server.main`` (host/port/reload from Settings) or
``uvicorn main.server.main:app``.
"""

from __future__ import annotations

import logging
import queue
import secrets
import sqlite3
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from main.config import Settings, get_settings
from main.infra.logging import log_context, log_event, setup_logging
from main.server.schemas import (
    SESSION_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    ServerStateResponse,
    SessionDeleteResponse,
    SessionInfoResponse,
    SessionListResponse,
    SessionSummary,
    StreamProgress,
)
from main.services.conversation import ChatTurn, ConversationService

logger = logging.getLogger(__name__)

ServiceFactory = Callable[[Settings], ConversationService]

TAG_DEFAULT = "default - 서버 실행 확인"
TAG_CHAT = "chat - chat api 호출"
TAG_SESSION = "session - 세션 확인 (활성 세션 리스트 조회, 세션 정보 확인, 세션 삭제)"

_INTERRUPT_KEY = "__interrupt__"  # key LangGraph adds to an invoke() result while paused at interrupt()

# Progress labels for ``/chat/stream`` (top-level graph nodes); unknown nodes are sent without a label.
NODE_LABELS: dict[str, str] = {
    "safety_guard": "안전 확인",
    "manager_agent": "요청 분석",
    "reservation_agent": "예약 처리",
    "rag_agent": "의료진 추천",
    "hospital_info": "병원 정보 확인",
    "response_generation": "답변 작성",
}


def _app_version() -> str:
    try:
        return package_version("hospital-agent")
    except PackageNotFoundError:  # a source checkout that was never pip-installed
        return "0+unknown"


APP_VERSION = _app_version()


# --------------------------------------------------------------------------------------
# Session registry (ids and timestamps only — conversation state lives in the checkpointer)
# --------------------------------------------------------------------------------------
@dataclass
class SessionRecord:
    session_id: str
    created_at: str
    last_seen: str
    turns: int = 0

    def summary(self) -> SessionSummary:
        return SessionSummary(
            session_id=self.session_id, created_at=self.created_at, last_seen=self.last_seen, turns=self.turns
        )


class SessionRegistry:
    """Thread-safe index of the sessions this process has served, for the admin list route.

    Bounded: beyond ``max_entries`` the least recently active entry is forgotten (its
    conversation stays in the checkpointer). Sessions restored from a SQLite checkpointer
    after a restart are not listed until they are used again.

    The per-session turn locks live apart from the records, in a weak-value map: a lock exists
    exactly as long as some request holds or waits for it. Evicting or deleting a record
    therefore can never hand a second, concurrent request a fresh lock for a session whose
    turn is still running.
    """

    def __init__(self, max_entries: int = 10_000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max = max_entries
        self._guard = threading.Lock()
        self._records: OrderedDict[str, SessionRecord] = OrderedDict()
        self._locks: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()

    def lock_for(self, session_id: str) -> threading.Lock:
        """The lock that serialises turns of ``session_id`` (keep the reference while using it)."""
        with self._guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[session_id] = lock
            return lock

    def open(self, session_id: str, now: str) -> SessionRecord:
        """Mark activity on ``session_id`` (creating its record) and return the record."""
        with self._guard:
            record = self._records.get(session_id)
            if record is None:
                record = SessionRecord(session_id, created_at=now, last_seen=now)
                self._records[session_id] = record
                while len(self._records) > self._max:
                    self._records.popitem(last=False)
            else:
                record.last_seen = now
                self._records.move_to_end(session_id)
            return record

    def finish(self, session_id: str, now: str) -> None:
        with self._guard:
            record = self._records.get(session_id)
            if record is not None:
                record.turns += 1
                record.last_seen = now

    def get(self, session_id: str) -> SessionRecord | None:
        with self._guard:
            return self._records.get(session_id)

    def remove(self, session_id: str) -> bool:
        with self._guard:
            return self._records.pop(session_id, None) is not None

    def summaries(self) -> list[SessionSummary]:
        with self._guard:
            return [record.summary() for record in self._records.values()]


# --------------------------------------------------------------------------------------
# Progress reporting for /chat/stream
# --------------------------------------------------------------------------------------
_PROGRESS_LISTENER: ContextVar[Callable[[str], None] | None] = ContextVar(
    "chat_progress_listener", default=None
)


class ProgressReportingGraph:
    """Delegates to the compiled graph; ``invoke`` also reports each finished top-level node.

    With a listener bound (only inside a ``/chat/stream`` worker) ``invoke`` runs
    ``stream(stream_mode=["updates", "values"])`` and rebuilds the default ``invoke`` result
    (latest values plus ``__interrupt__``) exactly as LangGraph 0.6's ``Pregel.invoke`` does.
    Without a listener it is a pure pass-through, so ``ConversationService.send`` remains the
    single implementation of a chat turn for both endpoints.
    """

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        listener = _PROGRESS_LISTENER.get()
        if listener is None or kwargs.get("stream_mode", "values") != "values":
            return self._graph.invoke(input, config, **kwargs)
        kwargs.pop("stream_mode", None)
        latest: Any = None
        interrupts: list[Any] = []
        for mode, payload in self._graph.stream(input, config, stream_mode=["updates", "values"], **kwargs):
            if mode == "values":
                latest = payload
            elif isinstance(payload, dict):
                interrupts.extend(payload.get(_INTERRUPT_KEY) or ())
                for node in payload:
                    if node != _INTERRUPT_KEY:
                        listener(node)
        if interrupts:
            return (
                {**latest, _INTERRUPT_KEY: interrupts}
                if isinstance(latest, dict)
                else {_INTERRUPT_KEY: interrupts}
            )
        return latest


def enable_progress_reporting(service: Any) -> None:
    graph = getattr(service, "graph", None)
    if graph is not None and not isinstance(graph, ProgressReportingGraph):
        service.graph = ProgressReportingGraph(graph)


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
class CorrelatedErrorMiddleware:
    """Turns any unhandled exception into a generic 500 JSON body with a correlation id.

    A plain ASGI middleware (inside CORS, so error responses still carry CORS headers). The
    exception is logged here and not re-raised, so the server never prints an unredacted
    traceback of its own.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:
            correlation_id = uuid.uuid4().hex
            logger.exception(
                "unhandled error correlation_id=%s method=%s path=%s",
                correlation_id,
                scope.get("method"),
                scope.get("path"),
            )
            if response_started:  # too late for a clean response; let the server drop the connection
                raise
            body = ErrorResponse(error="internal_error", correlation_id=correlation_id)
            await JSONResponse(body.model_dump(), status_code=500)(scope, receive, send)


async def _validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """FastAPI's 422 shape minus the ``input`` echo (a rejected message may contain PII)."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    detail = []
    for err in errors:
        item = {key: err[key] for key in ("type", "loc", "msg") if key in err}
        ctx = {k: v for k, v in (err.get("ctx") or {}).items() if isinstance(v, str | int | float)}
        if ctx:
            item["ctx"] = ctx
        detail.append(item)
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(detail)})


def _enforce_max_length(message: str, limit: int) -> None:
    if len(message) > limit:
        raise RequestValidationError(
            [
                {
                    "type": "string_too_long",
                    "loc": ("body", "message"),
                    "msg": f"String should have at most {limit} characters",
                    "ctx": {"max_length": limit},
                }
            ]
        )


# --------------------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------------------
def get_service(request: Request) -> ConversationService:
    return request.app.state.service


def get_sessions(request: Request) -> SessionRegistry:
    return request.app.state.sessions


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_admin(
    request: Request,
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
) -> None:
    configured = request.app.state.settings.admin_token
    expected = configured.get_secret_value().strip() if configured else ""
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="관리자 토큰(ADMIN_TOKEN)이 설정되지 않아 세션 관리 기능을 사용할 수 없습니다.",
        )
    if not x_admin_token or not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="관리자 인증이 필요합니다.")


ServiceDep = Annotated[ConversationService, Depends(get_service)]
SessionsDep = Annotated[SessionRegistry, Depends(get_sessions)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
SessionIdPath = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


def _now(service: ConversationService) -> str:
    return service.deps.clock.now().isoformat(timespec="seconds")


def _mode(service: ConversationService) -> Literal["llm", "degraded"]:
    return "degraded" if service.deps.degraded else "llm"


def _chat_response(turn: ChatTurn, timestamp: str) -> ChatResponse:
    return ChatResponse(
        success=turn.error is None,
        response=turn.response,
        session_id=turn.session_id,
        reservation_info=turn.reservation,
        error=turn.error,
        error_step=turn.error_step,
        timestamp=timestamp,
        pending_confirmation=turn.pending_confirmation,
        options=list(turn.options),
        response_kind=turn.kind,
        safety_level=turn.safety_level,
    )


def _run_turn(service: ConversationService, sessions: SessionRegistry, body: ChatRequest) -> ChatResponse:
    session_id = body.session_id or uuid.uuid4().hex
    started = time.perf_counter()
    with sessions.lock_for(session_id), log_context(session_id=session_id):
        # Registered under the lock, so a concurrent delete cannot leave an unlisted live session.
        sessions.open(session_id, _now(service))
        turn = service.send(session_id, body.message)
        sessions.finish(session_id, _now(service))
        log_event(
            logger,
            "chat_turn",
            kind=turn.kind,
            pending_confirmation=turn.pending_confirmation,
            safety_level=turn.safety_level,
            error=turn.error,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )
    return _chat_response(turn, _now(service))


def _stream_events(
    service: ConversationService, sessions: SessionRegistry, body: ChatRequest
) -> Iterator[dict[str, str]]:
    """``progress`` events (one per finished node) then one ``final`` (ChatResponse) or ``error`` event.

    The turn runs in a worker thread that pushes into a queue; this generator (iterated in the
    threadpool by sse-starlette) forwards the queue. A client that disconnects early does not
    cancel the turn — its result stays in the checkpointer like any other turn.
    """
    events: queue.Queue[tuple[str, Any]] = queue.Queue()

    def worker() -> None:
        _PROGRESS_LISTENER.set(lambda node: events.put(("progress", node)))
        outcome: tuple[str, Any] | None = None
        try:
            outcome = ("final", _run_turn(service, sessions, body))
        except Exception:  # the 200 stream has already started: report in-band
            correlation_id = uuid.uuid4().hex
            logger.exception("chat stream failed correlation_id=%s", correlation_id)
            outcome = ("error", ErrorResponse(error="internal_error", correlation_id=correlation_id))
        finally:
            # Always end the stream, even on a BaseException, so the reader never blocks forever.
            events.put(
                outcome or ("error", ErrorResponse(error="internal_error", correlation_id=uuid.uuid4().hex))
            )

    threading.Thread(target=worker, name="chat-stream-turn", daemon=True).start()
    while True:
        kind, item = events.get()
        if kind == "progress":
            progress = StreamProgress(node=item, label=NODE_LABELS.get(item))
            yield {"event": "progress", "data": progress.model_dump_json()}
            continue
        yield {"event": kind, "data": item.model_dump_json()}
        return


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------
router = APIRouter()


@router.get("/server_state_check", response_model=ServerStateResponse, tags=[TAG_DEFAULT])
def server_state_check(service: ServiceDep) -> ServerStateResponse:
    """서버 상태 확인: 실행 모드(llm/degraded)와 데이터 백엔드를 함께 알려줍니다."""
    return ServerStateResponse(
        timestamp=_now(service),
        version=APP_VERSION,
        mode=_mode(service),
        data_backend=service.deps.settings.resolved_data_backend,
    )


@router.post("/chat", response_model=ChatResponse, tags=[TAG_CHAT])
def chat(
    body: ChatRequest, service: ServiceDep, sessions: SessionsDep, settings: SettingsDep
) -> ChatResponse:
    """채팅 한 턴. ``session_id``가 없으면 새 세션을 발급하고, 확인 대기 중이면 이 메시지로 이어서 진행합니다."""
    _enforce_max_length(body.message, settings.max_message_chars)
    return _run_turn(service, sessions, body)


@router.post("/chat/stream", tags=[TAG_CHAT], response_class=EventSourceResponse)
def chat_stream(
    body: ChatRequest, service: ServiceDep, sessions: SessionsDep, settings: SettingsDep
) -> EventSourceResponse:
    """``/chat``과 같은 턴을 SSE로 실행: 처리 단계(progress) 이벤트 뒤에 최종 ChatResponse(final)를 보냅니다."""
    _enforce_max_length(body.message, settings.max_message_chars)
    return EventSourceResponse(_stream_events(service, sessions, body))


@router.get(
    "/sessions/info/{session_id}",
    response_model=SessionInfoResponse,
    tags=[TAG_SESSION],
    dependencies=[Depends(require_admin)],
)
def get_session_info(
    session_id: SessionIdPath, service: ServiceDep, sessions: SessionsDep
) -> SessionInfoResponse:
    """세션 정보 조회 (마스킹된 요약만 반환)."""
    record = sessions.get(session_id)
    if record is None and not service.exists(session_id):
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")
    info = service.snapshot(session_id)
    if record is not None:
        info.update(created_at=record.created_at, last_seen=record.last_seen, turns=record.turns)
    return SessionInfoResponse(session_id=session_id, session_info=info)


@router.delete(
    "/sessions/delete/{session_id}",
    response_model=SessionDeleteResponse,
    tags=[TAG_SESSION],
    dependencies=[Depends(require_admin)],
)
def delete_session(
    session_id: SessionIdPath, service: ServiceDep, sessions: SessionsDep
) -> SessionDeleteResponse:
    """세션 삭제 (대화 상태까지 함께 지웁니다)."""
    if sessions.get(session_id) is None and not service.exists(session_id):
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")
    with sessions.lock_for(session_id):  # never reset a thread in the middle of a turn
        service.reset(session_id)
        sessions.remove(session_id)
    log_event(logger, "session_deleted", session_id=session_id)
    return SessionDeleteResponse(message="세션이 삭제되었습니다", session_id=session_id)


@router.get(
    "/sessions/list",
    response_model=SessionListResponse,
    tags=[TAG_SESSION],
    dependencies=[Depends(require_admin)],
)
def list_sessions(sessions: SessionsDep) -> SessionListResponse:
    """이 서버 프로세스가 처리한 세션 목록 (ID와 생성/최근 활동 시각만)."""
    details = sessions.summaries()
    return SessionListResponse(
        active_sessions=len(details), sessions=[d.session_id for d in details], details=details
    )


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------
def _cors_options(settings: Settings) -> dict[str, Any]:
    origins = [origin.strip() for origin in settings.cors_origins if origin.strip()]
    if "*" in origins:
        logger.warning("CORS_ORIGINS contains '*': wildcard origins are not allowed and were ignored")
        origins = [origin for origin in origins if origin != "*"]
    return {
        "allow_origins": origins,
        "allow_credentials": False,  # the API uses no cookies
        "allow_methods": ["GET", "POST", "DELETE"],
        "allow_headers": ["Content-Type", "X-Admin-Token"],
    }


def _close_checkpointer(service: Any) -> None:
    conn = getattr(getattr(service, "checkpointer", None), "conn", None)
    if isinstance(conn, sqlite3.Connection):
        conn.close()


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    if app.state.configure_logging:
        setup_logging(settings.log_level)
    # Building the service reads files and may open SQLite: keep it off the event loop.
    service = await run_in_threadpool(app.state.service_factory, settings)
    enable_progress_reporting(service)
    app.state.service = service
    app.state.sessions = SessionRegistry()
    log_event(
        logger,
        "server_started",
        version=APP_VERSION,
        mode=_mode(service),
        data_backend=service.deps.settings.resolved_data_backend,
    )
    try:
        yield
    finally:
        await run_in_threadpool(_close_checkpointer, service)


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: ServiceFactory | None = None,
    configure_logging: bool = True,
) -> FastAPI:
    """Build the ASGI app. ``service_factory`` (tests) replaces ``ConversationService.from_settings``."""
    settings = settings or get_settings()
    app = FastAPI(
        title="Medical Reservation Chat API",
        description="바른마디병원 예약·의료진 안내를 위한 LangGraph 기반 Chat API",
        version=APP_VERSION,
        lifespan=_lifespan,
    )
    app.state.settings = settings
    app.state.service_factory = service_factory or ConversationService.from_settings
    app.state.configure_logging = configure_logging
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_middleware(CorrelatedErrorMiddleware)
    app.add_middleware(CORSMiddleware, **_cors_options(settings))  # added last = outermost
    app.include_router(router)
    return app


@lru_cache(maxsize=1)
def _default_app() -> FastAPI:
    return create_app()


def __getattr__(name: str) -> Any:
    """``main.server.main:app`` for uvicorn/Docker, built on first access rather than at import
    (importing this module must not read ``.env`` or build anything)."""
    if name == "app":
        return _default_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    log_event(logger, "server_starting", host=settings.api_host, port=settings.api_port, docs="/docs")
    uvicorn.run(
        "main.server.main:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_config=None,  # uvicorn's records go through our redacting root handler
    )


if __name__ == "__main__":
    main()

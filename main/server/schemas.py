"""HTTP request/response models of the chat API.

The v1 field names and shapes are kept (clients keep working); v2 only *adds* fields.
Everything a response carries about a patient is already masked by the conversation service.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Session ids become LangGraph thread ids and appear in URLs/logs: a small safe alphabet only.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    # The upper bound comes from ``Settings.max_message_chars`` and is enforced by the route.
    message: str = Field(min_length=1, description="사용자 메시지 (앞뒤 공백 제거 후 1자 이상)")
    session_id: str | None = Field(
        default=None,
        pattern=SESSION_ID_PATTERN,
        description=(
            "이어서 대화할 세션 ID(이전 응답의 session_id). 비우거나 서버가 발급하지 않은(또는 만료된) ID를 "
            "보내면 새 세션이 시작되고, 새 ID가 응답의 session_id로 돌아옵니다."
        ),
    )

    @field_validator("session_id", mode="before")
    @classmethod
    def _blank_means_new_session(cls, value: Any) -> Any:
        # v1 treated "" like a missing id (``request.session_id or uuid4()``); keep that.
        if isinstance(value, str) and not value.strip():
            return None
        return value


class ChatResponse(BaseModel):
    # --- v1 fields ---
    success: bool
    response: str
    session_id: str
    reservation_info: dict[str, Any] | None = None  # masked progress (``public_reservation``)
    error: str | None = None
    error_step: str | None = None
    timestamp: str
    # --- v2 additions ---
    pending_confirmation: bool = False
    options: list[str] = Field(default_factory=list)
    response_kind: str | None = None
    safety_level: str | None = None


class ServerStateResponse(BaseModel):
    status: Literal["healthy"] = "healthy"
    timestamp: str
    version: str
    mode: Literal["llm", "degraded"]
    data_backend: Literal["memory", "supabase"]


class SessionSummary(BaseModel):
    session_id: str
    created_at: str
    last_seen: str
    turns: int


class SessionListResponse(BaseModel):
    active_sessions: int
    sessions: list[str]  # v1 shape: ids only
    details: list[SessionSummary] = Field(default_factory=list)


class SessionInfoResponse(BaseModel):
    session_id: str
    session_info: dict[str, Any]


class SessionDeleteResponse(BaseModel):
    message: str
    session_id: str


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    error: str
    correlation_id: str


class StreamProgress(BaseModel):
    node: str
    label: str | None = None


__all__ = [
    "SESSION_ID_PATTERN",
    "ChatRequest",
    "ChatResponse",
    "ErrorResponse",
    "ServerStateResponse",
    "SessionDeleteResponse",
    "SessionInfoResponse",
    "SessionListResponse",
    "SessionSummary",
    "StreamProgress",
]

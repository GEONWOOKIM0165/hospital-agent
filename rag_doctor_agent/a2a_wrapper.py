#!/usr/bin/env python3
"""RAG doctor agent over HTTP (Flask, port 5001).

A simple REST wrapper in the shape of v1's "A2A" endpoints (``/.well-known/agent.json``,
``/a2a/status``, ``/a2a/process``); it is not the JSON-RPC A2A protocol. Changes from v1: no
patient identifiers are echoed (neither ``input_data`` nor name/phone/gender passthrough, and
phone numbers/names typed into symptoms are masked in the echoed symptoms), errors
never leak exception text, failures return proper HTTP status codes, optional bearer-token auth
(``RAG_A2A_TOKEN``), and the agent is built lazily once instead of on every request.

Run: ``python -m rag_doctor_agent.a2a_wrapper`` (or ``python rag_doctor_agent/a2a_wrapper.py``).
"""

from __future__ import annotations

if __package__ in (None, ""):  # executed as a file path: make the project root importable
    import sys
    from pathlib import Path

    _here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]  # avoid shadowing `main`
    sys.path.insert(0, str(_here.parent))

import hmac  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
from collections.abc import Callable, Mapping  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from typing import Any  # noqa: E402

from flask import Flask, jsonify, request  # noqa: E402
from flask.typing import ResponseReturnValue  # noqa: E402

from rag_doctor_agent.main.agent.graph import RAGDoctorAgent, default_agent  # noqa: E402
from rag_doctor_agent.main.agent.output_enforcer import public_dump  # noqa: E402

logger = logging.getLogger(__name__)

AGENT_NAME = "RAG Doctor Agent"
AGENT_VERSION = "2.0.0"
AGENT_DESCRIPTION = "증상 기반 진료과·의료진 추천 에이전트 (의학적 진단이 아닌 진료과 안내)"
CAPABILITIES = ["doctor_recommendation", "symptom_analysis", "department_matching"]
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_MAX_ITEMS = 50
_MAX_CHARS = 2000


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).strip() or None


def _request_id() -> str:
    value = request.headers.get("A2A-Request-ID", "")
    return value if _REQUEST_ID_RE.match(value) else "unknown"


def _validate_payload(data: Any) -> str | None:
    """Return a Korean error message for an unusable payload, else ``None``."""
    if not isinstance(data, dict):
        return "data 는 JSON 객체여야 합니다."
    symptoms = data.get("symptoms")
    if symptoms is not None and not isinstance(symptoms, str | list):
        return "symptoms 는 문자열 또는 문자열 목록이어야 합니다."
    if isinstance(symptoms, list) and len(symptoms) > _MAX_ITEMS:
        return f"symptoms 는 최대 {_MAX_ITEMS}개까지 보낼 수 있습니다."
    has_content = any(data.get(k) for k in ("symptoms", "other_info", "query", "additional_info", "dept", "doctor_name"))
    if not has_content:
        return "symptoms(증상) 또는 query 가 필요합니다."
    total = sum(len(str(v)) for v in data.values())
    if total > _MAX_CHARS * 5:
        return "요청이 너무 깁니다."
    return None


def _agent_card(token_required: bool) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "name": AGENT_NAME,
        "version": AGENT_VERSION,
        "description": AGENT_DESCRIPTION,
        "capabilities": CAPABILITIES,
        "endpoints": {"process": "/a2a/process", "status": "/a2a/status"},
        "auth": {"type": "bearer" if token_required else "none"},
        "supported_actions": [
            {
                "action": "recommend_doctor",
                "description": "환자 증상 기반 의료진 추천",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "symptoms": {"type": ["array", "string"], "items": {"type": "string"}},
                        "other_info": {"type": ["array", "string"], "items": {"type": "string"}},
                        "query": {"type": "string"},
                        "dept": {"type": ["string", "null"]},
                        "doctor_name": {"type": ["string", "null"]},
                        "visit_type": {"type": ["string", "null"]},
                        "preference_datetime": {"type": "array", "items": {"type": "string"}},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                },
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "dept": {"type": "string"},
                        "doctor_name": {"type": "string"},
                        "doctor_id": {"type": ["integer", "null"]},
                        "top_k_suggestions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "의료진명": {"type": "string"},
                                    "진료과": {"type": "string"},
                                    "환자의 구체적인 증상": {"type": "array", "items": {"type": "string"}},
                                    "이유": {"type": "string"},
                                    "doctor_id": {"type": "integer"},
                                },
                            },
                        },
                        "retrieval_evidence": {"type": "array", "items": {"type": "string"}},
                        "method": {"enum": ["llm", "rules"]},
                        "fallback_reason": {"type": ["string", "null"]},
                        "notes": {"type": "array", "items": {"type": "string"}},
                    },
                },
            }
        ],
    }


def create_app(
    agent_factory: Callable[[], RAGDoctorAgent] | None = None, *, token: str | None = None
) -> Flask:
    """Build the Flask app. ``agent_factory`` defaults to the environment-configured agent;
    ``token`` defaults to ``RAG_A2A_TOKEN`` (unset = no auth, for local use only)."""
    app = Flask(__name__)
    factory = agent_factory or default_agent
    required_token = token if token is not None else (os.getenv("RAG_A2A_TOKEN") or "").strip()
    lock = threading.Lock()
    holder: dict[str, RAGDoctorAgent] = {}

    def get_agent() -> RAGDoctorAgent:
        with lock:
            if "agent" not in holder:
                holder["agent"] = factory()
            return holder["agent"]

    def meta() -> dict[str, str]:
        return {"request_id": _request_id(), "version": AGENT_VERSION, "processed_at": _now(),
                "processed_by": AGENT_NAME}

    def fail(status: int, message: str, action: str | None = None) -> ResponseReturnValue:
        body: dict[str, Any] = {"success": False, "error": message, "a2a_metadata": meta()}
        if action is not None:
            body["action"] = action
        return jsonify(body), status

    @app.get("/.well-known/agent.json")
    def agent_card() -> ResponseReturnValue:
        return jsonify(_agent_card(bool(required_token)))

    @app.get("/a2a/status")
    def status() -> ResponseReturnValue:
        try:
            agent = get_agent()
        except Exception as exc:
            logger.warning("a2a_status_agent_unavailable error=%s", type(exc).__name__)
            return jsonify({"status": "error", "success": False, "timestamp": _now(),
                            "error": "에이전트를 초기화하지 못했습니다."}), 503
        return jsonify({
            "status": "ok",
            "success": True,
            "timestamp": _now(),
            "agent": {"name": AGENT_NAME, "version": AGENT_VERSION},
            "doctors_indexed": len(agent.index.cards),
            "llm_enabled": agent.llm is not None,
            "embeddings_enabled": agent.index.embedder is not None,
        })

    @app.post("/a2a/process")
    def process() -> ResponseReturnValue:
        if required_token:
            supplied = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(supplied.encode(), required_token.encode()):
                return fail(401, "인증이 필요합니다.")
        if not request.is_json:
            return fail(415, "Content-Type 은 application/json 이어야 합니다.")
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not body:
            return fail(400, "요청 본문이 비어 있거나 JSON 객체가 아닙니다.")
        action = body.get("action", "")
        if action != "recommend_doctor":
            return fail(400, "지원하지 않는 action 입니다. (지원: recommend_doctor)", action=str(action)[:40])
        data = body.get("data")
        problem = _validate_payload(data)
        if problem or not isinstance(data, dict):
            return fail(400, problem or "data 는 JSON 객체여야 합니다.", action=action)
        try:
            result = get_agent().run_json(data)
        except Exception as exc:  # log the type only: exception text may quote request values
            logger.error("a2a_process_failed error=%s", type(exc).__name__)
            return fail(500, "의료진 추천 처리 중 오류가 발생했습니다.", action=action)
        return jsonify({
            "success": True,
            "action": action,
            "timestamp": _now(),
            "output_data": public_dump(result, patient_name=_str_or_none(data.get("patient_name"))),
            "agent_info": {"name": AGENT_NAME, "version": AGENT_VERSION, "capabilities": CAPABILITIES},
            "a2a_metadata": meta(),
        })

    @app.get("/")
    def home() -> ResponseReturnValue:
        return jsonify({
            "message": "RAG Doctor Agent (REST wrapper)",
            "agent_card": "/.well-known/agent.json",
            "process_endpoint": "/a2a/process",
            "status_endpoint": "/a2a/status",
            "description": AGENT_DESCRIPTION,
        })

    return app


class RAGDoctorA2AWrapper:
    """v1 in-process API: ``main/agents/agent3_rag.py`` imports ``rag_wrapper`` and falls back to its
    own keyword map when the name is missing. Same envelope as ``POST /a2a/process`` (no input echo,
    no identifiers, no exception text); the agent is built lazily on first use."""

    name = AGENT_NAME
    version = AGENT_VERSION
    description = AGENT_DESCRIPTION
    capabilities = CAPABILITIES

    def __init__(self, agent_factory: Callable[[], RAGDoctorAgent] | None = None) -> None:
        self._factory = agent_factory or default_agent

    def process_recommendation(self, patient_data: Mapping[str, Any]) -> dict[str, Any]:
        base: dict[str, Any] = {
            "action": "recommend_doctor",
            "timestamp": _now(),
            "agent_info": {"name": self.name, "version": self.version, "capabilities": self.capabilities},
        }
        try:
            result = self._factory().run_json(patient_data)
        except Exception as exc:  # log the type only: exception text may quote request values
            logger.error("rag_wrapper_failed error=%s", type(exc).__name__)
            return {"success": False, **base, "error": "의료진 추천 처리 중 오류가 발생했습니다."}
        patient = _str_or_none(patient_data.get("patient_name")) if isinstance(patient_data, Mapping) else None
        return {"success": True, **base, "output_data": public_dump(result, patient_name=patient)}


rag_wrapper = RAGDoctorA2AWrapper()

# Module-level app for `flask --app rag_doctor_agent.a2a_wrapper run`; the agent itself is built lazily.
app = create_app()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    host = os.getenv("RAG_HOST", "127.0.0.1")
    port = int(os.getenv("RAG_PORT", "5001"))
    logger.info("rag_a2a_start host=%s port=%d", host, port)
    create_app().run(host=host, port=port, debug=os.getenv("RAG_DEBUG") == "1")


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=True)
    main()

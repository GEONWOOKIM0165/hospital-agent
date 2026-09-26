"""Deterministic stand-ins for the OpenAI clients, used to *record* a tiny cache offline.

The fake answers every schema the application asks for as a pure function of the messages, so a
recording run followed by replays exercises the real cache/replay path without any network.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import BaseMessage, HumanMessage

from main.llm.port import LLMResponseError, Role, T
from rag_doctor_agent.main.agent.embeddings import HashingEmbedder


def _last_human(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


class DeterministicFakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return {"provider": "fake-eval", "model": "deterministic", "role": role}

    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T:
        from main.nlu.fallback_router import extract_symptom_phrases, route_without_llm
        from main.nlu.normalizers import extract_gender, extract_name, extract_phone

        self.calls += 1
        text = _last_human(messages)
        name = schema.__name__
        if name == "RouteDecision":
            return schema.model_validate(route_without_llm(text).model_dump())
        if name == "PatientSlots":
            return schema.model_validate(
                {
                    "name": extract_name(text),
                    "phone": extract_phone(text),
                    "gender": extract_gender(text),
                    "symptoms": extract_symptom_phrases(text),
                    "preferred_doctor": None,
                    "date_text": None,
                }
            )
        if name == "StepReply":
            return schema.model_validate(
                {"action": "unclear", "option_number": None, "doctor_name": None, "date_text": None}
            )
        if name == "HospitalAnswer":
            return schema.model_validate({"answer": "확인된 정보가 없어요.", "grounded": False})
        if name == "DoctorSelection":
            return schema.model_validate(
                {"department": "", "suggestions": []}
            )  # the agent repairs with rules
        raise LLMResponseError(f"DeterministicFakeLLM has no answer for {name}")


@pytest.fixture
def fake_inner_llm() -> DeterministicFakeLLM:
    return DeterministicFakeLLM()


@pytest.fixture
def fake_inner_embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=64)

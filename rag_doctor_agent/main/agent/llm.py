"""LLM seam for doctor selection and admin commands.

The agent accepts any object with ``invoke(schema, messages, *, role)`` returning a schema
instance (structurally the application's ``main.llm.port.StructuredLLM``; this package never
imports ``main``). ``OpenAIStructuredLLM`` is the standalone implementation used by the CLIs and
the Flask wrapper: OpenAI Structured Outputs (``json_schema`` strict) via langchain-openai, model
from ``CHAT_MODEL`` (default ``gpt-4.1-mini``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from functools import cached_property
from typing import Any, Literal, Protocol, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, SecretStr

from ..prompts.prompt_templates import SELECTION_SYSTEM_PROMPT

T = TypeVar("T", bound=BaseModel)
Role = Literal["router", "chat"]

DEFAULT_CHAT_MODEL = "gpt-4.1-mini"
# Reasoning models reject a non-default temperature (v1 sent temperature=0.2 and silently fell back).
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class StructuredLLMLike(Protocol):
    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T: ...


class LLMNotConfigured(RuntimeError):
    """``OPENAI_API_KEY`` is missing: run rule-based."""


# --- selection schema (strict structured output: every field required, no defaults) ---------------
class SelectedDoctor(BaseModel):
    doctor_id: int = Field(description="candidates 에 있는 doctor_id 중 하나")
    reason: str = Field(description="전문 분야와 증상의 관련성을 설명하는 한국어 해요체 한두 문장 (수치·진단 금지)")
    matched_symptoms: list[str] = Field(description="환자가 말한 증상 표현 중 이 의료진과 관련된 것")


class DoctorSelection(BaseModel):
    department: str = Field(description="첫 번째 의료진의 진료과")
    suggestions: list[SelectedDoctor] = Field(description="적합한 순서대로, 서로 다른 의료진")


def build_selection_messages(payload: dict[str, Any], *, top_k: int, title_order: Sequence[str]) -> list[BaseMessage]:
    system = SELECTION_SYSTEM_PROMPT.format(top_k=top_k, title_order=" > ".join(title_order) or "없음")
    return [
        SystemMessage(content=system),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False, sort_keys=True)),
    ]


# --- standalone OpenAI implementation ------------------------------------------------------------
def is_reasoning_model(model: str) -> bool:
    return model.startswith(_REASONING_PREFIXES)


class OpenAIStructuredLLM:
    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise LLMNotConfigured("OPENAI_API_KEY is not set")
        self._api_key = key
        self.model = model or os.getenv("CHAT_MODEL") or DEFAULT_CHAT_MODEL
        self._base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        self._timeout_s = timeout_s
        self._max_retries = max_retries

    def _params(self) -> dict[str, Any]:
        return {"reasoning_effort": "minimal"} if is_reasoning_model(self.model) else {"temperature": 0.0}

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return {
            "provider": "openai",
            "base_url": self._base_url or "https://api.openai.com/v1",
            "model": self.model,
            "params": self._params(),
            "structured": "json_schema-strict",
        }

    @cached_property
    def _chat(self) -> Any:
        from langchain_openai import ChatOpenAI  # heavy import, only when an LLM is really used

        return ChatOpenAI(
            model=self.model,
            api_key=SecretStr(self._api_key),
            base_url=self._base_url,
            timeout=self._timeout_s,
            max_retries=self._max_retries,
            **self._params(),
        )

    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T:
        runnable = self._chat.with_structured_output(schema, method="json_schema", strict=True)
        result = runnable.invoke(list(messages))
        if result is None:
            raise ValueError(f"empty structured output for {schema.__name__}")
        return result if isinstance(result, schema) else schema.model_validate(result)


def default_llm_from_env() -> OpenAIStructuredLLM | None:
    try:
        return OpenAIStructuredLLM()
    except LLMNotConfigured:
        return None

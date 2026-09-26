"""OpenAI implementations of the LLM ports (langchain-openai 0.3.x / openai 1.x)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI

from main.config import Settings
from main.llm.port import LLMResponseError, LLMUnavailable, Role, T

# Reasoning models reject `temperature`; they take `reasoning_effort` instead.
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def is_reasoning_model(model: str) -> bool:
    return model.startswith(_REASONING_PREFIXES)


class OpenAIStructuredLLM:
    """``ChatOpenAI.with_structured_output(method="json_schema", strict=True)`` behind the port."""

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_enabled:
            raise LLMUnavailable("OPENAI_API_KEY is not set")
        self._settings = settings

    def _model_name(self, role: Role) -> str:
        return self._settings.router_model if role == "router" else self._settings.chat_model

    def _params(self, model: str) -> dict[str, Any]:
        if is_reasoning_model(model):
            # "minimal" exists only for the gpt-5 family; o-series models accept low/medium/high.
            return {"reasoning_effort": "minimal" if model.startswith("gpt-5") else "low"}
        return {"temperature": self._settings.llm_temperature}

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        model = self._model_name(role)
        return {
            "provider": "openai",
            "base_url": self._settings.openai_base_url or "https://api.openai.com/v1",
            "model": model,
            "params": self._params(model),
            "structured": "json_schema-strict",
        }

    @lru_cache(maxsize=8)  # noqa: B019 - one client per model for the lifetime of this object
    def _chat(self, model: str) -> ChatOpenAI:
        assert self._settings.openai_api_key is not None
        return ChatOpenAI(
            model=model,
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
            timeout=self._settings.llm_timeout_s,
            max_retries=self._settings.llm_max_retries,
            **self._params(model),
        )

    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T:
        runnable = self._chat(self._model_name(role)).with_structured_output(
            schema, method="json_schema", strict=True
        )
        result = runnable.invoke(list(messages))
        if result is None:
            raise LLMResponseError(f"empty structured output for {schema.__name__}")
        if not isinstance(result, schema):
            result = schema.model_validate(result)
        return result


class OpenAIEmbedder:
    def __init__(self, settings: Settings) -> None:
        if not settings.llm_enabled:
            raise LLMUnavailable("OPENAI_API_KEY is not set")
        assert settings.openai_api_key is not None
        self.model = settings.embed_model
        self._client = OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        batch = list(texts)
        for i in range(0, len(batch), 256):
            resp = self._client.embeddings.create(model=self.model, input=batch[i : i + 256])
            out.extend(d.embedding for d in resp.data)
        return out

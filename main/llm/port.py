"""Ports (interfaces) for language-model access.

Every LLM call in the application goes through ``StructuredLLM.invoke(schema, messages)``:
the model must answer with an instance of a Pydantic schema. This single seam is where
caching, retries and test doubles plug in, and it removes free-text JSON scraping entirely.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# "router": cheap/fast intent classification. "chat": extraction and answers.
Role = Literal["router", "chat"]


class LLMUnavailable(RuntimeError):
    """No LLM is configured (e.g. OPENAI_API_KEY missing). Callers fall back to rule-based paths."""


class LLMResponseError(RuntimeError):
    """The LLM answered, but not with a valid instance of the requested schema."""


class StructuredLLM(Protocol):
    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T: ...

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        """Everything besides the prompt that influences the answer (model, params, endpoint).

        Used to build cache keys; must be JSON-serialisable.
        """
        ...


class Embedder(Protocol):
    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

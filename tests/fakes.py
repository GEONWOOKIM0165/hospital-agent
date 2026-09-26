"""Test doubles for the LLM port.

``langchain_core``'s fake chat models cannot do ``with_structured_output``, so the fake sits
at our own port instead: it returns pre-programmed schema instances and records every call
(so tests can also assert *what* was sent, e.g. that no phone number reaches the router).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from main.llm.port import LLMResponseError, Role, T

Reply = BaseModel | dict[str, Any] | Callable[[Sequence[BaseMessage]], BaseModel | dict[str, Any]]
Matcher = str | Callable[[str], bool] | None


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


@dataclass
class _Rule:
    schema: type[BaseModel]
    when: Matcher
    reply: Reply
    times: int | None  # None = unlimited

    def matches(self, schema: type[BaseModel], text: str) -> bool:
        if schema is not self.schema or self.times == 0:
            return False
        if self.when is None:
            return True
        if isinstance(self.when, str):
            return self.when in text
        return bool(self.when(text))


@dataclass
class Call:
    schema: type[BaseModel]
    role: Role
    messages: list[BaseMessage]

    @property
    def text(self) -> str:
        return "\n".join(str(m.content) for m in self.messages)


@dataclass
class ScriptedStructuredLLM:
    rules: list[_Rule] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    strict: bool = True  # unexpected calls raise instead of silently returning something

    def on(self, schema: type[BaseModel], reply: Reply, *, when: Matcher = None, times: int | None = None):
        self.rules.append(_Rule(schema, when, reply, times))
        return self

    def describe(self, role: Role = "chat") -> dict[str, Any]:
        return {"provider": "scripted", "model": "fake", "role": role}

    def invoke(self, schema: type[T], messages: Sequence[BaseMessage], *, role: Role = "chat") -> T:
        self.calls.append(Call(schema, role, list(messages)))
        text = last_human_text(messages)
        for rule in self.rules:
            if rule.matches(schema, text):
                if rule.times is not None:
                    rule.times -= 1
                value = rule.reply(messages) if callable(rule.reply) else rule.reply
                return value if isinstance(value, schema) else schema.model_validate(value)
        if self.strict:
            raise LLMResponseError(f"ScriptedStructuredLLM: no rule for {schema.__name__} / {text!r}")
        raise LLMResponseError("no scripted reply")

    def calls_for(self, schema: type[BaseModel]) -> list[Call]:
        return [c for c in self.calls if c.schema is schema]

"""Public output schema of ``build_and_run_agent`` (Korean alias fields kept for v1 consumers).

Changes from v1: ``doctor_id`` on every suggestion and at the top level (v1 silently dropped it),
nullable passthrough fields (an explicit ``null`` phone no longer crashes), no ``null`` padding
suggestions, and observability fields ``method`` / ``fallback_reason`` / ``errors`` / ``notes``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .utils import scrub_pii

# Passthrough fields that identify the patient; transports (HTTP, CLI) must not echo them.
PII_FIELDS = frozenset({"patient_name", "patient_gender", "phone_num"})
_SYMPTOMS_ALIAS = "환자의 구체적인 증상"


class Suggestion(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    의료진명: str | None = None
    진료과: str | None = None
    환자의_구체적인_증상: list[str] | None = Field(default=None, alias="환자의 구체적인 증상")
    이유: str | None = None
    doctor_id: int | None = None


class OutputSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    patient_name: str | None = None
    patient_gender: str | None = None
    phone_num: str | None = None
    chat_start_date: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    visit_type: str | None = None
    preference_datetime: list[str] = Field(default_factory=list)
    dept: str = ""
    doctor_name: str = ""
    doctor_id: int | None = None
    top_k_suggestions: list[Suggestion] = Field(default_factory=list)
    retrieval_evidence: list[str] = Field(default_factory=list)
    method: Literal["llm", "rules"] = "rules"
    fallback_reason: str | None = None
    errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def enforce_output(payload: dict) -> OutputSchema:
    return OutputSchema.model_validate(payload)


def public_dump(output: OutputSchema, *, patient_name: str | None = None) -> dict[str, Any]:
    """Alias-keyed dict for transports: identifier fields dropped and free-text echoes (symptoms,
    per-doctor symptoms, notes) scrubbed, since users type phone numbers or names into them too."""
    names = [patient_name] if patient_name else []
    out = output.model_dump(by_alias=True, exclude=set(PII_FIELDS))
    out["symptoms"] = [scrub_pii(s, names=names) for s in out["symptoms"]]
    out["notes"] = [scrub_pii(n, names=names) for n in out["notes"]]
    for suggestion in out["top_k_suggestions"]:
        quoted = suggestion.get(_SYMPTOMS_ALIAS)
        if quoted:
            suggestion[_SYMPTOMS_ALIAS] = [scrub_pii(s, names=names) for s in quoted]
    return out

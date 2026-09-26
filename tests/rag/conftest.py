"""Fixtures for the RAG doctor agent and the DoctorRecommender (offline, deterministic)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from main.config import REPO_ROOT
from main.repository.base import RepositoryError
from main.repository.models import Doctor
from rag_doctor_agent.main.agent.graph import RAGDoctorAgent, reset_default_agent
from rag_doctor_agent.main.agent.records import DoctorRecord, load_records
from rag_doctor_agent.main.agent.rules import DEFAULT_RULES_PATH, RulesConfig, load_rules

SAMPLE_DOCTORS = REPO_ROOT / "data" / "sample" / "doctors.json"
FIXTURES = REPO_ROOT / "rag_doctor_agent" / "tests"
UNAVAILABLE_DOC_ID = 303  # 홍길동, `available: false` in the sample data and in rules.yaml


class StubRepository:
    """Only what the recommender needs from ``HospitalRepository`` (Module A is written in parallel)."""

    def __init__(self, doctors: Sequence[Doctor]) -> None:
        self.doctors = [d.model_copy() for d in doctors]
        self.roster_calls = 0  # find_doctors() without filters = index (re)builds
        self.filtered_calls = 0
        self.fail = False

    @classmethod
    def from_sample(cls) -> StubRepository:
        with open(SAMPLE_DOCTORS, encoding="utf-8") as f:
            data = json.load(f)
        fields = ("doc_id", "name", "department", "title", "specialties", "available")
        return cls([Doctor(**{k: d[k] for k in fields}) for d in data["doctors"]])

    def list_departments(self) -> list[str]:
        return list(dict.fromkeys(d.department for d in self.doctors))

    def find_doctors(
        self, *, department: str | None = None, doc_ids: Sequence[int] | None = None, name: str | None = None
    ) -> list[Doctor]:
        if self.fail:
            raise RepositoryError("storage unavailable")
        if department is None and doc_ids is None and name is None:
            self.roster_calls += 1
        else:
            self.filtered_calls += 1
        out = self.doctors
        if department is not None:
            out = [d for d in out if d.department == department]
        if doc_ids is not None:
            out = [d for d in out if d.doc_id in set(doc_ids)]
        if name is not None:
            out = [d for d in out if d.name == name]
        return [d.model_copy() for d in out]

    def set_available(self, doc_id: int, available: bool) -> None:
        for d in self.doctors:
            if d.doc_id == doc_id:
                d.available = available


@pytest.fixture
def sample_records() -> list[DoctorRecord]:
    return load_records(SAMPLE_DOCTORS)


@pytest.fixture
def rules() -> RulesConfig:
    return load_rules()


@pytest.fixture
def rules_file(tmp_path: Path) -> Path:
    target = tmp_path / "rules.yaml"
    shutil.copy2(DEFAULT_RULES_PATH, target)
    return target


@pytest.fixture
def agent(sample_records, rules) -> RAGDoctorAgent:
    return RAGDoctorAgent.from_records(sample_records, rules=rules, top_k=3)


@pytest.fixture
def stub_repo() -> StubRepository:
    return StubRepository.from_sample()


@pytest.fixture
def no_openai_env(monkeypatch):
    """Standalone entry points read the environment: make sure no real key or corpus leaks in."""
    for var in ("OPENAI_API_KEY", "RAG_DATA_DIR", "RAG_DOCTORS_PATH", "RAG_RULES_PATH", "TOP_K", "CHAT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    reset_default_agent()
    yield
    reset_default_agent()

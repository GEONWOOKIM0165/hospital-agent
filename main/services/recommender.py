"""Doctor recommendation service: the application's seam to the RAG doctor agent.

The doctor-card index is built lazily, once, from ``repo.find_doctors()``, so every recommended
``doc_id`` exists in the hospital database by construction. The final picks are re-checked
against the repository (existence + availability) before they are returned; if a doctor went
unavailable since the index was built, the index is refreshed and the request is answered again.

Works fully offline with ``llm=None`` and ``embedder=None`` (character n-gram BM25 + the symptom
rules); with an LLM the agent lets it choose among retrieved candidates and discards anything that
is not a retrieved, available doctor. No confidence percentages are produced: ``reason`` is a
Korean sentence grounded in the doctor's own specialties.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from main.llm.port import Embedder, StructuredLLM
from main.repository.base import HospitalRepository, RepositoryError
from rag_doctor_agent.main.agent.graph import AgentResult, RAGDoctorAgent
from rag_doctor_agent.main.agent.records import DoctorRecord, coerce_records, enrich_records, load_records_dir
from rag_doctor_agent.main.agent.rules import RulesConfig, load_rules
from rag_doctor_agent.main.agent.selection import DoctorPick, RecommendationQuery

logger = logging.getLogger(__name__)

NOTE_REPOSITORY_ERROR = "지금은 의료진 정보를 불러오지 못했어요. 잠시 후 다시 시도해 주세요."


class DoctorCandidate(BaseModel):
    doc_id: int
    name: str
    department: str
    title: str | None = None
    reason: str


class Recommendation(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list, description="First entry has recommended doctors.")
    doctors: list[DoctorCandidate] = Field(default_factory=list)
    method: Literal["rag", "rules"] = "rules"
    evidence: list[str] = Field(default_factory=list, description="'doctor:<id>' cards and 'rule:<label>' matches.")
    fallback_reason: str | None = None
    notes: list[str] = Field(default_factory=list, description="Korean notes for the user (e.g. doctor unavailable).")
    errors: list[str] = Field(default_factory=list, description="Machine-readable diagnostics for logs.")


class DoctorRecommender:
    def __init__(
        self,
        repo: HospitalRepository,
        *,
        llm: StructuredLLM | None,
        embedder: Embedder | None,
        top_k: int = 3,
        rules: RulesConfig | None = None,
        corpus_dir: Path | None = None,
    ) -> None:
        """``corpus_dir`` (e.g. ``settings.rag_data_dir``) optionally enriches doctor cards with extra
        specialties/profile text; a record only applies to the doctor with the same id *and* name."""
        self._repo = repo
        self._llm = llm
        self._embedder = embedder
        self._top_k = top_k
        self._rules = rules
        self._corpus_dir = corpus_dir
        self._lock = threading.Lock()
        self._agent: RAGDoctorAgent | None = None
        self._build_errors: list[str] = []

    # --- index lifecycle ----------------------------------------------------------------------
    def refresh(self) -> None:
        """Drop the index; the next call rebuilds it from the repository."""
        with self._lock:
            self._agent = None

    def _get_agent(self) -> tuple[RAGDoctorAgent, list[str]]:
        """The agent and the diagnostics of the build that produced it (read together under the lock,
        so a concurrent ``refresh()`` + rebuild cannot pair one build's agent with another's errors)."""
        with self._lock:
            if self._agent is None:
                self._agent, self._build_errors = self._build_agent()
            return self._agent, list(self._build_errors)

    def _build_agent(self) -> tuple[RAGDoctorAgent, list[str]]:
        records = coerce_records(self._repo.find_doctors())
        if self._corpus_dir is not None and Path(self._corpus_dir).is_dir():
            records = enrich_records(records, load_records_dir(Path(self._corpus_dir)))
        rules = self._rules if self._rules is not None else load_rules()
        try:
            agent = RAGDoctorAgent.from_records(
                records, rules=rules, llm=self._llm, embedder=self._embedder, top_k=self._top_k
            )
            return agent, []
        except Exception as exc:  # embedding endpoint down: keep serving with BM25 + rules
            if self._embedder is None:
                raise
            logger.warning("recommender_embeddings_unavailable error=%s", type(exc).__name__)
            agent = RAGDoctorAgent.from_records(records, rules=rules, llm=self._llm, embedder=None, top_k=self._top_k)
            return agent, [f"embedding_error:{type(exc).__name__}"]

    # --- API ----------------------------------------------------------------------------------
    def recommend(
        self,
        symptoms: list[str],
        *,
        text: str = "",
        preferred_doctor: str | None = None,
        department: str | None = None,
        exclude_doc_ids: Sequence[int] = (),
    ) -> Recommendation:
        """Recommend up to ``top_k`` available doctors.

        For "다른 의사" pass the previous ``departments[0]`` as ``department`` and the doctors
        already shown as ``exclude_doc_ids``: alternatives then stay inside that department.
        """
        query = RecommendationQuery(
            symptoms=[s for s in symptoms if s and s.strip()],
            text=text or "",
            preferred_doctor=preferred_doctor,
            department=department,
            exclude_doc_ids=list(exclude_doc_ids),
            top_k=self._top_k,
        )
        return self._recommend(query, retry=True)

    def _recommend(self, query: RecommendationQuery, *, retry: bool) -> Recommendation:
        try:
            agent, build_errors = self._get_agent()
        except RepositoryError as exc:
            logger.warning("recommender_repository_error error=%s", type(exc).__name__)
            return Recommendation(
                symptoms=query.symptoms, fallback_reason="repository_error", notes=[NOTE_REPOSITORY_ERROR],
                errors=["repository_error"],
            )
        result = agent.run(query)
        verified = self._verify(result.picks, agent)
        if len(verified) < len(result.picks):
            logger.info("recommender_stale_index dropped=%d", len(result.picks) - len(verified))
            if retry:
                self.refresh()
                return self._recommend(query, retry=False)
            evidence = [*(p.evidence_id for p in verified), *(e for e in result.evidence if e.startswith("rule:"))]
            result = result.model_copy(
                update={"picks": verified, "evidence": evidence, "errors": [*result.errors, "stale_index"]}
            )
        return self._to_recommendation(result, build_errors)

    def _verify(self, picks: Sequence[DoctorPick], agent: RAGDoctorAgent) -> list[DoctorPick]:
        """Keep picks that still exist in the repository and are available (live check)."""
        if not picks:
            return []
        try:
            current = self._repo.find_doctors(doc_ids=[p.doc_id for p in picks])
        except RepositoryError as exc:
            logger.warning("recommender_verify_skipped error=%s", type(exc).__name__)
            return list(picks)
        live: dict[int, DoctorRecord] = {r.doc_id: r for r in coerce_records(current)}
        return [p for p in picks if p.doc_id in live and agent.rules.is_available(live[p.doc_id])]

    def _to_recommendation(self, result: AgentResult, build_errors: Sequence[str]) -> Recommendation:
        return Recommendation(
            symptoms=result.symptoms,
            departments=result.departments,
            doctors=[
                DoctorCandidate(doc_id=p.doc_id, name=p.name, department=p.department, title=p.title, reason=p.reason)
                for p in result.picks
            ],
            method="rag" if result.method == "llm" else "rules",
            evidence=result.evidence,
            fallback_reason=result.fallback_reason,
            notes=result.notes,
            errors=[*build_errors, *result.errors],
        )

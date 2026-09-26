"""RAG doctor agent as a LangGraph graph (compiled once per agent).

    START → analyze → retrieve ─┬─(candidates and an LLM)→ select_llm ──┐
                                └─(otherwise)────────────→ select_rules ┴→ validate ─┬─ ok ─────→ finalize → END
                                                                                     └─ repair → repair_with_rules → finalize

v1 fixes: ``validate`` never raises (it records ``valid`` and the router sends invalid drafts to
``repair_with_rules``, which was unreachable before); the LLM is skipped when nothing eligible
was retrieved; ``logs``/``errors`` use list reducers instead of in-place mutation; every
suggestion is a retrieved, available, distinct roster doctor; ``method``/``fallback_reason``/
``errors`` are surfaced in the output. No patient identifiers are sent to the LLM.
"""

from __future__ import annotations

import logging
import operator
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .embeddings import EmbedderLike
from .embeddings_openai import default_embedder_from_env
from .llm import DoctorSelection, StructuredLLMLike, build_selection_messages, default_llm_from_env
from .output_enforcer import OutputSchema, Suggestion
from .records import (
    DoctorRecord,
    coerce_records,
    default_index_dir,
    find_sample_doctors_file,
    load_records,
    load_records_dir,
)
from .retriever import DoctorIndex, Hit, load_index
from .rules import DEFAULT_RULES_PATH, TOP_K_RANGE, RulesConfig, env_top_k, load_rules
from .selection import (
    Analyzed,
    DoctorPick,
    RecommendationQuery,
    analyze,
    build_picks,
    eligible_hits,
    ground_selection,
    rank_by_rules,
    result_departments,
    selection_payload,
    with_preferred,
)
from .utils import uniq

logger = logging.getLogger(__name__)

Method = Literal["llm", "rules"]


class AgentState(TypedDict, total=False):
    query: RecommendationQuery
    analyzed: Analyzed
    hits: list[Hit]
    candidate_ids: list[int]  # eligible doctors in rule order
    selection: DoctorSelection | None
    draft_ids: list[int]
    llm_reasons: dict[int, str]
    llm_matched: dict[int, list[str]]
    method: Method
    fallback_reason: str | None
    valid: bool
    picks: list[DoctorPick]
    logs: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


class AgentResult(BaseModel):
    picks: list[DoctorPick] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    symptom_labels: list[str] = Field(default_factory=list)
    method: Method = "rules"
    fallback_reason: str | None = None
    evidence: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RAGDoctorAgent:
    def __init__(
        self,
        index: DoctorIndex,
        *,
        rules: RulesConfig | None = None,
        llm: StructuredLLMLike | None = None,
        top_k: int | None = None,
    ) -> None:
        self.index = index
        self.rules = rules if rules is not None else load_rules()
        self.llm = llm
        self.top_k = _clamp_top_k(top_k if top_k is not None else env_top_k(self.rules.top_k))
        self._lexicon = self.rules.lexicon()
        self._app = self._build_graph().compile()

    @classmethod
    def from_records(
        cls,
        records: Sequence[Any],
        *,
        rules: RulesConfig | None = None,
        llm: StructuredLLMLike | None = None,
        embedder: EmbedderLike | None = None,
        top_k: int | None = None,
        index_dir: Path | None = None,
    ) -> RAGDoctorAgent:
        rules = rules if rules is not None else load_rules()
        coerced = coerce_records(records)
        ngram = rules.retrieval.ngram
        if index_dir is not None and (index_dir / "index_meta.json").is_file():
            index = load_index(index_dir, records=coerced, embedder=embedder, ngram=ngram)
        else:
            index = DoctorIndex(coerced, embedder=embedder, ngram=ngram)
        return cls(index, rules=rules, llm=llm, top_k=top_k)

    # --- public API ----------------------------------------------------------------------------
    def run(self, query: RecommendationQuery) -> AgentResult:
        initial: Any = {"query": query, "logs": [], "errors": []}
        state = cast(AgentState, self._app.invoke(initial))
        picks = state.get("picks", [])
        analyzed = state["analyzed"]
        notes = list(analyzed.notes)
        if not picks and query.department and query.department in self.index.departments:
            # e.g. "다른 의사" after every available doctor of the department was already shown
            notes.append(f"{query.department}에는 지금 더 안내해 드릴 수 있는 의료진이 없어요.")
        return AgentResult(
            picks=picks,
            departments=result_departments(picks, analyzed, query),
            symptoms=list(query.symptoms) or analyzed.analysis.labels,
            symptom_labels=analyzed.analysis.labels,
            method=state.get("method", "rules"),
            fallback_reason=state.get("fallback_reason"),
            evidence=[*(p.evidence_id for p in picks), *(f"rule:{label}" for label in analyzed.analysis.labels)],
            errors=uniq(state.get("errors", [])),
            logs=state.get("logs", []),
            notes=notes,
        )

    def run_json(self, input_json: Mapping[str, Any]) -> OutputSchema:
        query, passthrough = parse_input(input_json)
        return to_output_schema(self.run(query), passthrough, query)

    # --- graph ---------------------------------------------------------------------------------
    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("analyze", self._analyze)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("select_llm", self._select_llm)
        graph.add_node("select_rules", self._select_rules)
        graph.add_node("validate", self._validate)
        graph.add_node("repair_with_rules", self._repair_with_rules)
        graph.add_node("finalize", self._finalize)
        graph.add_edge(START, "analyze")
        graph.add_edge("analyze", "retrieve")
        graph.add_conditional_edges("retrieve", self._route_select, {"llm": "select_llm", "rules": "select_rules"})
        graph.add_edge("select_llm", "validate")
        graph.add_edge("select_rules", "validate")
        graph.add_conditional_edges("validate", self._route_validate, {"ok": "finalize", "repair": "repair_with_rules"})
        graph.add_edge("repair_with_rules", "finalize")
        graph.add_edge("finalize", END)
        return graph

    def _query_top_k(self, query: RecommendationQuery) -> int:
        return _clamp_top_k(query.top_k) if query.top_k else self.top_k

    def _analyze(self, state: AgentState) -> dict[str, Any]:
        analyzed = analyze(state["query"], self.index, self.rules, self._lexicon)
        return {"analyzed": analyzed, "logs": ["analyze"], "errors": list(analyzed.errors)}

    def _retrieve(self, state: AgentState) -> dict[str, Any]:
        query, analyzed = state["query"], state["analyzed"]
        cfg = self.rules.retrieval
        errors: list[str] = []
        try:
            hits = self.index.search(
                analyzed.retrieval_query,
                dept_scores=analyzed.dept_scores,
                rrf_k=cfg.rrf_k,
                channel_weights=cfg.channel_weights,
                dense_pool=cfg.dense_pool,
                errors=errors,  # a failing query embedding degrades to BM25 + rules inside search()
            )
        except Exception as exc:  # defensive: an index bug must not crash the request
            logger.warning("rag_retrieve_failed error=%s", type(exc).__name__)
            hits = []
            errors.append(f"retrieve_error:{type(exc).__name__}")
        hits = with_preferred(hits, analyzed.preferred_id, self.index)
        eligible = eligible_hits(
            hits, self.index, self.rules, query, analyzed.preferred_id, analyzed.excluded_ids, analyzed=analyzed
        )
        order = rank_by_rules(eligible, self.index, self.rules, analyzed.preferred_id)
        return {"hits": hits, "candidate_ids": order, "logs": [f"retrieve:{len(hits)}"], "errors": errors}

    def _route_select(self, state: AgentState) -> str:
        return "llm" if state.get("candidate_ids") and self.llm is not None else "rules"

    def _select_rules(self, state: AgentState) -> dict[str, Any]:
        candidates = state.get("candidate_ids", [])
        reason = "no_candidates" if not candidates else ("llm_disabled" if self.llm is None else None)
        top_k = self._query_top_k(state["query"])
        return {"draft_ids": candidates[:top_k], "method": "rules", "fallback_reason": reason,
                "logs": ["select_rules"]}

    def _select_llm(self, state: AgentState) -> dict[str, Any]:
        assert self.llm is not None
        query, analyzed = state["query"], state["analyzed"]
        top_k = self._query_top_k(query)
        shown = state.get("candidate_ids", [])[: max(self.rules.retrieval.llm_candidates, top_k)]
        payload = selection_payload(query, analyzed, shown, self.index, top_k)
        messages = build_selection_messages(payload, top_k=top_k, title_order=self.rules.title_order)
        try:
            selection = self.llm.invoke(DoctorSelection, messages, role="chat")
        except Exception as exc:  # network, schema, quota ...: the rule path repairs it
            logger.warning("rag_llm_failed error=%s", type(exc).__name__)
            name = type(exc).__name__
            return {"selection": None, "method": "llm", "fallback_reason": f"llm_error:{name}",
                    "errors": [f"llm_error:{name}"], "logs": ["select_llm_failed"]}
        return {"selection": selection, "candidate_ids": shown, "method": "llm", "fallback_reason": None,
                "logs": ["select_llm"]}

    def _validate(self, state: AgentState) -> dict[str, Any]:
        """Check the draft without raising; invalid drafts go to ``repair_with_rules``."""
        candidates = state.get("candidate_ids", [])
        top_k = self._query_top_k(state["query"])
        try:
            if state.get("method") == "llm":
                selection = state.get("selection")
                if selection is None:
                    return {"valid": False, "logs": ["validate:no_draft"]}
                grounded = ground_selection(
                    selection,
                    rules_order=candidates,
                    preferred_id=state["analyzed"].preferred_id,
                    top_k=top_k,
                    index=self.index,
                    symptoms=state["query"].symptoms,
                )
                if not grounded.valid:
                    return {"valid": False, "fallback_reason": "llm_ungrounded", "errors": grounded.errors,
                            "logs": ["validate:ungrounded"]}
                return {"valid": True, "draft_ids": grounded.ids, "llm_reasons": grounded.reasons,
                        "llm_matched": grounded.matched, "errors": grounded.errors, "logs": ["validate:ok"]}
            draft = state.get("draft_ids", [])
            ok = len(draft) == len(set(draft)) and len(draft) <= top_k and set(draft) <= set(candidates)
            return {"valid": ok, "logs": ["validate:ok" if ok else "validate:invalid_rules_draft"]}
        except Exception as exc:  # defensive: a validator bug must not crash the request
            logger.error("rag_validate_error error=%s", type(exc).__name__)
            return {"valid": False, "errors": [f"validate_error:{type(exc).__name__}"], "logs": ["validate:error"]}

    def _route_validate(self, state: AgentState) -> str:
        return "ok" if state.get("valid") else "repair"

    def _repair_with_rules(self, state: AgentState) -> dict[str, Any]:
        top_k = self._query_top_k(state["query"])
        candidates = state.get("candidate_ids", [])
        return {"draft_ids": candidates[:top_k], "method": "rules", "llm_reasons": {}, "llm_matched": {},
                "fallback_reason": state.get("fallback_reason") or "invalid_draft", "logs": ["repair_with_rules"]}

    def _finalize(self, state: AgentState) -> dict[str, Any]:
        picks = build_picks(
            state.get("draft_ids", []),
            index=self.index,
            analyzed=state["analyzed"],
            query=state["query"],
            llm_reasons=state.get("llm_reasons"),
            llm_matched=state.get("llm_matched"),
        )
        return {"picks": picks, "logs": ["finalize"]}


def _clamp_top_k(value: int) -> int:
    return max(TOP_K_RANGE[0], min(TOP_K_RANGE[1], int(value)))


# ======================================================================================
# JSON contract (v1-compatible input, OutputSchema output)
# ======================================================================================
_PASSTHROUGH_STR = ("patient_name", "patient_gender", "phone_num", "chat_start_date", "visit_type")


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _top_k_or_none(value: Any) -> int | None:
    """``3``, ``"3"`` and ``3.0`` are accepted (JSON clients send any of them); anything else is ignored."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(v).strip() for v in value if v is not None and str(v).strip()]
    return [str(value).strip()]


def parse_input(data: Mapping[str, Any]) -> tuple[RecommendationQuery, dict[str, Any]]:
    """Accept ``symptoms`` (list|str), ``other_info`` (list|str), ``query``/``additional_info``,
    ``doctor_name``, ``dept``, ``top_k`` and the v1 passthrough fields (any of them may be null)."""
    if not isinstance(data, Mapping):
        raise TypeError("input must be a JSON object")
    extra = [*_str_list(data.get("other_info")), *_str_list(data.get("query")), *_str_list(data.get("additional_info"))]
    query = RecommendationQuery(
        symptoms=uniq(_str_list(data.get("symptoms"))),
        text=" ".join(uniq(extra)),
        preferred_doctor=_str_or_none(data.get("doctor_name")),
        department_hint=_str_or_none(data.get("dept")),
        top_k=_top_k_or_none(data.get("top_k")),
        patient_name=_str_or_none(data.get("patient_name")),
        visit_type=_str_or_none(data.get("visit_type")),
    )
    passthrough: dict[str, Any] = {k: _str_or_none(data.get(k)) for k in _PASSTHROUGH_STR}
    passthrough["preference_datetime"] = _str_list(data.get("preference_datetime"))
    return query, passthrough


def to_output_schema(result: AgentResult, passthrough: Mapping[str, Any], query: RecommendationQuery) -> OutputSchema:
    first = result.picks[0] if result.picks else None
    return OutputSchema(
        **passthrough,
        symptoms=[s.strip() for s in query.symptoms if s.strip()],
        dept=first.department if first else (result.departments[0] if result.departments else ""),
        doctor_name=first.name if first else "",
        doctor_id=first.doc_id if first else None,
        top_k_suggestions=[
            Suggestion.model_validate(
                {"의료진명": p.name, "진료과": p.department, "환자의 구체적인 증상": p.matched_symptoms, "이유": p.reason,
                 "doctor_id": p.doc_id}
            )
            for p in result.picks
        ],
        retrieval_evidence=[p.evidence_id for p in result.picks],
        method=result.method,
        fallback_reason=result.fallback_reason,
        errors=result.errors,
        notes=result.notes,
    )


# ======================================================================================
# Standalone default agent (CLIs, Flask wrapper, v1 callers)
# ======================================================================================
_DEFAULT_AGENT: RAGDoctorAgent | None = None
_DEFAULT_LOCK = threading.Lock()


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def load_standalone_records() -> list[DoctorRecord]:
    """``RAG_DATA_DIR`` corpus (v2 flat layout or v1 ``db_data/``) if present, else the sample hospital."""
    data_dir = os.getenv("RAG_DATA_DIR", "").strip()
    if data_dir:
        root = Path(data_dir)
        records: list[DoctorRecord] = []
        for directory in (root, root / "db_data", root / "db_data" / "preprocessed"):
            if directory.is_dir():
                records.extend(load_records_dir(directory))
        if records:
            return coerce_records(records, merge=True)
        logger.warning("rag_data_dir_empty fallback=sample_hospital")
    explicit = os.getenv("RAG_DOCTORS_PATH", "").strip()
    path = Path(explicit) if explicit else find_sample_doctors_file()
    if path is None or not path.is_file():
        logger.warning("rag_no_doctor_roster_found")
        return []
    return load_records(path)


def build_default_agent(*, use_llm: bool | None = None, use_embeddings: bool | None = None) -> RAGDoctorAgent:
    """Agent configured from the environment. The LLM/embeddings are used only when ``OPENAI_API_KEY``
    is set (and ``RAG_DISABLE_LLM`` / ``RAG_DISABLE_EMBEDDINGS`` are not)."""
    rules_path = Path(os.getenv("RAG_RULES_PATH", "").strip() or DEFAULT_RULES_PATH)
    rules = load_rules(rules_path)
    use_llm = (not _env_flag("RAG_DISABLE_LLM")) if use_llm is None else use_llm
    use_embeddings = (not _env_flag("RAG_DISABLE_EMBEDDINGS")) if use_embeddings is None else use_embeddings
    llm = default_llm_from_env() if use_llm else None
    embedder = default_embedder_from_env() if use_embeddings else None
    data_dir = os.getenv("RAG_DATA_DIR", "").strip()
    index_dir = Path(data_dir) / "index" if data_dir else default_index_dir()  # where `ingest` writes
    return RAGDoctorAgent.from_records(
        load_standalone_records(), rules=rules, llm=llm, embedder=embedder, index_dir=index_dir
    )


def default_agent() -> RAGDoctorAgent:
    global _DEFAULT_AGENT
    with _DEFAULT_LOCK:
        if _DEFAULT_AGENT is None:
            _DEFAULT_AGENT = build_default_agent()
        return _DEFAULT_AGENT


def reset_default_agent() -> None:
    global _DEFAULT_AGENT
    with _DEFAULT_LOCK:
        _DEFAULT_AGENT = None


def build_and_run_agent(input_json: Mapping[str, Any], *, agent: RAGDoctorAgent | None = None) -> OutputSchema:
    """v1 entry point: JSON in, ``OutputSchema`` out. The graph is compiled once and reused."""
    return (agent or default_agent()).run_json(input_json)

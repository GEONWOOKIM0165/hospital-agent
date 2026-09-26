"""Doctor-card index: retrieval sanity on the sample hospital, RRF, dense channel, persistence."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rag_doctor_agent.main.agent.embeddings import HashingEmbedder
from rag_doctor_agent.main.agent.graph import RAGDoctorAgent
from rag_doctor_agent.main.agent.records import DoctorRecord, coerce_records, enrich_records, load_records_dir
from rag_doctor_agent.main.agent.retriever import INDEX_VERSION, DoctorIndex, load_index, save_index
from rag_doctor_agent.main.agent.selection import RecommendationQuery
from tests.rag.conftest import UNAVAILABLE_DOC_ID, StubRepository


def _picks(agent: RAGDoctorAgent, symptoms: list[str], **kwargs):
    return agent.run(RecommendationQuery(symptoms=symptoms, **kwargs)).picks


class CountingEmbedder(HashingEmbedder):
    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim=dim)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


# --- sanity on the sample hospital ------------------------------------------------------------------
def test_knee_pain_goes_to_orthopedics(agent):
    picks = _picks(agent, ["무릎 통증"])
    assert picks[0].name == "김도윤"
    assert "박지훈" in [p.name for p in picks]
    assert {p.department for p in picks} == {"정형외과"}


def test_back_pain_with_leg_numbness_goes_to_neurosurgery(agent):
    picks = _picks(agent, ["허리 통증", "다리 저림"])
    assert picks[0].name == "정민재"
    assert {p.department for p in picks} == {"신경외과"}


@pytest.mark.parametrize("symptoms", [["두통"], ["어지러워요"], ["두통", "어지럼"]])
def test_headache_and_dizziness_go_to_neurology(agent, symptoms):
    picks = _picks(agent, symptoms)
    assert (picks[0].name, picks[0].department) == ("한지우", "신경과")


def test_heartburn_goes_to_internal_medicine(agent):
    picks = _picks(agent, ["속쓰림"])
    assert picks[0].name == "서준호"
    assert {p.department for p in picks} == {"내과"}


def test_cards_without_profiles_still_rank_by_specialty(rules):
    # Repository doctors carry specialties only (no profile text).
    records = coerce_records(StubRepository.from_sample().doctors)
    agent = RAGDoctorAgent.from_records(records, rules=rules, top_k=3)
    picks = _picks(agent, ["무릎이 아파요"])
    assert picks[0].name == "김도윤"
    assert {p.department for p in picks} == {"정형외과"}
    assert _picks(agent, ["속이 쓰려요"])[0].name == "서준호"


def test_unmatched_symptom_recommends_nobody(agent):
    result = agent.run(RecommendationQuery(symptoms=["눈이 침침하고 아파요"]))
    assert result.picks == []
    assert result.departments == []
    assert result.fallback_reason == "no_candidates"


def test_hits_are_roster_doctors(agent, sample_records):
    ids = {r.doc_id for r in sample_records}
    hits = agent.index.search("무릎 허리 두통 속쓰림", dept_scores={"내과": 1.0})
    assert hits and {h.doc_id for h in hits} <= ids
    assert all(h.evidence_id == f"doctor:{h.doc_id}" for h in hits)


def test_department_only_request_orders_by_title_priority(agent):
    picks = _picks(agent, [], department="정형외과", top_k=4)
    # 센터장 > 교수 > 전문의 (ties by id)
    assert [p.name for p in picks] == ["김도윤", "이서연", "박지훈", "최하은"]


def test_unavailable_doctor_is_indexed_but_never_picked(agent):
    assert agent.index.card(UNAVAILABLE_DOC_ID) is not None
    for symptoms in (["손발이 저려요"], ["신경통"], ["찌릿한 신경통", "손발 저림"]):
        assert UNAVAILABLE_DOC_ID not in [p.doc_id for p in _picks(agent, symptoms, top_k=5)]


def test_terms_in_most_cards_carry_no_bm25_weight():
    records = [
        DoctorRecord(doc_id=i, name=f"의사{i}", department="내과", specialties=("통증", extra))
        for i, extra in enumerate(["기침", "가래", "두통"], start=1)
    ]
    index = DoctorIndex(records)
    assert index.idf("통증") == 0.0  # in 3/3 cards
    assert index.search("통증") == []
    assert [h.doc_id for h in index.search("통증 기침")] == [1]


# --- dense channel ------------------------------------------------------------------------------------
def test_hashing_embedder_is_deterministic_and_normalised():
    a, b = HashingEmbedder(dim=64), HashingEmbedder(dim=64)
    va, vb = a.embed(["무릎 통증"])[0], b.embed(["무릎 통증"])[0]
    assert va == vb
    assert np.linalg.norm(va) == pytest.approx(1.0)
    assert a.model == "hashing-char2-64"


def test_dense_channel_reranks_but_never_admits_alone(sample_records, rules):
    agent = RAGDoctorAgent.from_records(sample_records, rules=rules, embedder=HashingEmbedder(), top_k=3)
    hits = agent.index.search("무릎이 아파요", dept_scores={"정형외과": 3.0})
    assert any("dense" in h.ranks for h in hits)
    assert all({"bm25", "dept"} & set(h.ranks) for h in hits)
    assert agent.index.search("눈이 침침해요") == []
    assert _picks(agent, ["무릎 통증"])[0].name == "김도윤"


class FlakyEmbedder(HashingEmbedder):
    """Embeds the corpus at index build, then the endpoint "goes down" for queries."""

    def __init__(self) -> None:
        super().__init__(dim=64)
        self.down = False

    def embed(self, texts):
        if self.down:
            raise ConnectionError("embedding endpoint down")
        return super().embed(texts)


def test_query_embedding_failure_degrades_to_bm25_and_rules(sample_records, rules):
    embedder = FlakyEmbedder()
    agent = RAGDoctorAgent.from_records(sample_records, rules=rules, embedder=embedder, top_k=3)
    embedder.down = True
    errors: list[str] = []
    hits = agent.index.search("무릎이 아파요", dept_scores={"정형외과": 3.0}, errors=errors)
    assert hits and all("dense" not in h.ranks for h in hits)
    assert errors == ["embedding_error:ConnectionError"]
    result = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.picks[0].name == "김도윤"  # v2 before review: no candidates at all
    assert "embedding_error:ConnectionError" in result.errors


# --- persistence ----------------------------------------------------------------------------------------
def test_index_roundtrip_reuses_vectors(tmp_path, sample_records):
    embedder = CountingEmbedder()
    index = DoctorIndex(sample_records, embedder=embedder)
    save_index(index, tmp_path)
    meta = json.loads((tmp_path / "index_meta.json").read_text(encoding="utf-8"))
    assert meta == {
        "version": INDEX_VERSION,
        "tokenizer": "char2-josa",
        "embed_model": embedder.model,
        "dim": 64,
        "corpus_hash": index.corpus_hash,
        "n_docs": len(sample_records),
    }
    embedder.calls = 0
    loaded = load_index(tmp_path, embedder=embedder)
    assert embedder.calls == 0
    assert loaded.vectors is not None and index.vectors is not None
    assert np.allclose(loaded.vectors, index.vectors)


@pytest.mark.parametrize("change", ["corpus", "model"])
def test_stale_index_is_rebuilt(tmp_path, sample_records, change):
    save_index(DoctorIndex(sample_records, embedder=CountingEmbedder()), tmp_path)
    records = sample_records
    embedder = CountingEmbedder()
    if change == "corpus":
        records = [*sample_records[:-1], sample_records[-1].model_copy(update={"profile": "변경된 소개"})]
    else:
        embedder = CountingEmbedder(dim=32)
        embedder.model = "another-model"
    loaded = load_index(tmp_path, records=records, embedder=embedder)
    assert embedder.calls == 1  # re-embedded instead of mixing vector spaces
    assert loaded.corpus_hash != "" and loaded.vectors is not None
    assert loaded.vectors.shape[1] == embedder.dim


def test_enrichment_requires_matching_id_and_name(sample_records):
    roster = [r.model_copy(update={"profile": ""}) for r in sample_records[:2]]
    extras = [
        DoctorRecord(doc_id=roster[0].doc_id, name=roster[0].name, department="x", profile="추가 소개"),
        DoctorRecord(doc_id=roster[1].doc_id, name="다른사람", department="x", profile="남의 소개"),
    ]
    enriched = enrich_records(roster, extras)
    assert enriched[0].profile == "추가 소개"
    assert enriched[1].profile == ""


def test_v1_doc_records_and_korean_columns_are_accepted():
    records = coerce_records([
        {"id": "chunk-1", "text": "무릎 관절 전문", "meta": {"의료진명": "김철수|Kim", "진료과": "정형외과", "직함": "교수",
                                                     "DocID": "7"}},
        {"DocID": 8, "의료진명": "이영희", "진료과": "신경과", "예약가능": "N"},
        {"name": "id없음", "department": "내과"},
    ])
    assert [(r.doc_id, r.name, r.department, r.available) for r in records] == [
        (7, "김철수", "정형외과", True),
        (8, "이영희", "신경과", False),
    ]
    assert records[0].profile == "무릎 관절 전문"


def test_chunked_v1_corpus_is_merged_per_doctor(tmp_path):
    rows = [
        {"id": "c1", "text": "무릎 관절 수술", "meta": {"의료진명": "김철수", "진료과": "정형외과", "DocID": 7}},
        {"id": "c2", "text": "어깨 회전근개 파열", "meta": {"의료진명": "김철수", "진료과": "정형외과", "DocID": 7}},
        {"id": "c3", "text": "다른 사람", "meta": {"의료진명": "이영희", "진료과": "신경과", "DocID": 7}},  # id clash
    ]
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    (tmp_path / "docs.jsonl").write_text("\n".join(lines), encoding="utf-8")
    [record] = load_records_dir(tmp_path)
    assert record.name == "김철수" and "무릎 관절 수술" in record.profile and "회전근개" in record.profile


def test_roster_availability_is_not_overridden_by_extras(sample_records):
    roster = [sample_records[0].model_copy(update={"available": False})]
    extras = [sample_records[0].model_copy(update={"available": True, "profile": "추가"})]
    assert enrich_records(roster, extras)[0].available is False

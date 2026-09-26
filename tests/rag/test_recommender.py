"""DoctorRecommender: the application-facing service over the RAG doctor agent."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from main.services.recommender import DoctorRecommender, Recommendation
from rag_doctor_agent.main.agent.embeddings import HashingEmbedder
from rag_doctor_agent.main.agent.llm import DoctorSelection
from tests.rag.conftest import UNAVAILABLE_DOC_ID


def _rec(repo, **kwargs) -> DoctorRecommender:
    kwargs.setdefault("llm", None)
    kwargs.setdefault("embedder", None)
    return DoctorRecommender(repo, **kwargs)


def _no_invented_numbers(rec: Recommendation) -> bool:
    return not any(re.search(r"\d+\s*%|신뢰도", d.reason) for d in rec.doctors)


def test_rules_only_recommendation(stub_repo):
    rec = _rec(stub_repo).recommend(["무릎이 아파요"])
    assert rec.method == "rules" and rec.fallback_reason == "llm_disabled"
    assert rec.doctors[0].name == "김도윤" and rec.doctors[0].title == "센터장"
    assert len(rec.doctors) == 3 and {d.department for d in rec.doctors} == {"정형외과"}
    assert rec.departments[0] == "정형외과"
    assert rec.symptoms == ["무릎이 아파요"]
    assert "doctor:101" in rec.evidence and "rule:무릎 통증" in rec.evidence
    assert "무릎" in rec.doctors[0].reason and _no_invented_numbers(rec)


def test_index_is_built_lazily_and_once(stub_repo):
    recommender = _rec(stub_repo)
    assert stub_repo.roster_calls == 0
    recommender.recommend(["두통"])
    recommender.recommend(["무릎이 아파요"])
    assert stub_repo.roster_calls == 1  # the per-request live check uses a filtered query
    assert stub_repo.filtered_calls == 2


def test_alternatives_stay_inside_the_department(stub_repo):
    recommender = _rec(stub_repo)
    first = recommender.recommend(["무릎이 아파요"])
    shown = [d.doc_id for d in first.doctors]
    alt = recommender.recommend(["무릎이 아파요"], department=first.departments[0], exclude_doc_ids=shown)
    assert alt.doctors, "정형외과 has a fourth doctor"
    assert {d.department for d in alt.doctors} == {"정형외과"}
    assert not set(shown) & {d.doc_id for d in alt.doctors}
    assert alt.departments == ["정형외과"]


def test_preferred_doctor_is_honoured(stub_repo):
    rec = _rec(stub_repo).recommend(["무릎이 아파요"], preferred_doctor="박지훈")
    assert rec.doctors[0].name == "박지훈"
    assert rec.doctors[0].reason.startswith("요청하신 의료진이에요.")


def test_unavailable_preferred_doctor_is_explained_not_returned(stub_repo):
    rec = _rec(stub_repo).recommend(["손발이 저려요"], preferred_doctor="홍길동 선생님")
    assert UNAVAILABLE_DOC_ID not in [d.doc_id for d in rec.doctors]
    assert "preferred_unavailable" in rec.errors
    assert any("홍길동" in n for n in rec.notes)


def test_unknown_preferred_doctor_is_reported(stub_repo):
    rec = _rec(stub_repo).recommend(["무릎이 아파요"], preferred_doctor="정명화")
    assert "preferred_not_found" in rec.errors and rec.doctors[0].name == "김도윤"


def test_unmatched_symptom_invents_nothing(stub_repo):
    rec = _rec(stub_repo).recommend(["눈이 침침해요"])
    assert rec.doctors == [] and rec.departments == []
    assert rec.fallback_reason == "no_candidates"


def test_department_only_request(stub_repo):
    rec = _rec(stub_repo).recommend([], department="신경과")
    assert rec.doctors and {d.department for d in rec.doctors} == {"신경과"}
    assert UNAVAILABLE_DOC_ID not in [d.doc_id for d in rec.doctors]


def test_live_availability_check_refreshes_a_stale_index(stub_repo):
    recommender = _rec(stub_repo)
    assert recommender.recommend(["두통"]).doctors[0].name == "한지우"
    stub_repo.set_available(301, False)
    rec = recommender.recommend(["두통"])
    assert 301 not in [d.doc_id for d in rec.doctors]
    assert stub_repo.roster_calls == 2  # rebuilt once after the stale pick


def test_repository_error_degrades_gracefully(stub_repo):
    stub_repo.fail = True
    rec = _rec(stub_repo).recommend(["무릎이 아파요"])
    assert rec.doctors == [] and rec.fallback_reason == "repository_error" and rec.notes


def test_scripted_llm_selection_is_used(stub_repo, fake_llm):
    fake_llm.on(
        DoctorSelection,
        {"department": "정형외과", "suggestions": [
            {"doctor_id": 103, "reason": "관절내시경을 보는 정형외과 의료진이에요.", "matched_symptoms": ["무릎이 아파요"]},
        ]},
    )
    rec = _rec(stub_repo, llm=fake_llm).recommend(["무릎이 아파요"])
    assert rec.method == "rag" and rec.fallback_reason is None
    assert rec.doctors[0].doc_id == 103
    assert rec.doctors[0].reason == "관절내시경을 보는 정형외과 의료진이에요."
    assert len(rec.doctors) == 3 and len({d.doc_id for d in rec.doctors}) == 3


def test_scripted_llm_unknown_id_is_dropped(stub_repo, fake_llm):
    fake_llm.on(
        DoctorSelection,
        {"department": "정형외과", "suggestions": [{"doctor_id": 4242, "reason": "가상의 명의예요.", "matched_symptoms": []}]},
    )
    rec = _rec(stub_repo, llm=fake_llm).recommend(["무릎이 아파요"])
    roster = {d.doc_id for d in stub_repo.doctors}
    assert rec.method == "rules" and rec.fallback_reason == "llm_ungrounded"
    assert rec.doctors and {d.doc_id for d in rec.doctors} <= roster


def test_llm_failure_falls_back(stub_repo, fake_llm):
    rec = _rec(stub_repo, llm=fake_llm).recommend(["무릎이 아파요"])
    assert rec.method == "rules" and rec.fallback_reason == "llm_error:LLMResponseError" and rec.doctors


def test_prompt_never_contains_phone_numbers(stub_repo, fake_llm):
    fake_llm.on(DoctorSelection, {"department": "정형외과", "suggestions": []})
    _rec(stub_repo, llm=fake_llm).recommend(["무릎이 아파요"], text="제 번호는 010-1234-5678 이에요")
    sent = fake_llm.calls[0].text
    assert "010-1234-5678" not in sent and "1234" not in sent


def test_hashing_embedder_dense_channel(stub_repo):
    rec = _rec(stub_repo, embedder=HashingEmbedder()).recommend(["무릎이 아파요"])
    assert rec.doctors[0].name == "김도윤" and not rec.errors


class _BrokenEmbedder:
    model = "broken"

    def embed(self, texts):
        raise ConnectionError("no network")


def test_embedder_failure_degrades_to_bm25(stub_repo):
    rec = _rec(stub_repo, embedder=_BrokenEmbedder()).recommend(["무릎이 아파요"])
    assert rec.doctors[0].name == "김도윤"
    assert "embedding_error:ConnectionError" in rec.errors


def test_corpus_dir_enriches_cards(stub_repo, tmp_path):
    (tmp_path / "extra.jsonl").write_text(
        '{"doc_id": 103, "name": "박지훈", "department": "정형외과", "profile": "무릎 연골 손상 전문"}\n', encoding="utf-8"
    )
    symptoms = ["무릎 연골이 다친 것 같아요"]
    plain = [d.name for d in _rec(stub_repo).recommend(symptoms).doctors]
    enriched = [d.name for d in _rec(stub_repo, corpus_dir=tmp_path).recommend(symptoms).doctors]
    assert enriched.index("박지훈") < plain.index("박지훈")


@pytest.mark.parametrize("top_k", [1, 5])
def test_top_k(stub_repo, top_k):
    assert len(_rec(stub_repo, top_k=top_k).recommend(["허리가 아파요"]).doctors) == top_k


def test_query_time_embedder_outage_still_recommends(stub_repo):
    class Flaky(HashingEmbedder):
        down = False

        def embed(self, texts):
            if self.down:
                raise TimeoutError("embedding endpoint timed out")
            return super().embed(texts)

    embedder = Flaky()
    recommender = _rec(stub_repo, embedder=embedder)
    assert recommender.recommend(["무릎이 아파요"]).doctors  # index built with vectors
    embedder.down = True
    rec = recommender.recommend(["속이 쓰려요"])
    assert rec.doctors and rec.doctors[0].name == "서준호"
    assert "embedding_error:TimeoutError" in rec.errors


def test_other_doctor_flow_without_explicit_exclusion(stub_repo):
    # The caller forwards the user's words; a declined doctor is excluded even if not listed.
    rec = _rec(stub_repo).recommend(["허리 통증"], text="정민재 센터장님 말고 다른 선생님으로 보여주세요",
                                    department="신경외과")
    assert rec.doctors and 201 not in [d.doc_id for d in rec.doctors]
    assert {d.department for d in rec.doctors} == {"신경외과"}


def test_exhausted_department_is_explained(stub_repo):
    rec = _rec(stub_repo).recommend(["두통"], department="신경과", exclude_doc_ids=[301, 302])
    assert rec.doctors == [] and rec.departments == ["신경과"]  # 303 is unavailable
    assert rec.fallback_reason == "no_candidates" and rec.notes


def test_first_department_is_the_first_doctors(stub_repo):
    rec = _rec(stub_repo).recommend(["두통", "무릎이 아파요"])
    assert rec.departments[0] == rec.doctors[0].department


def test_concurrent_first_calls_build_the_index_once(stub_repo):
    recommender = _rec(stub_repo)
    symptoms = [["무릎이 아파요"], ["두통"], ["속이 쓰려요"], ["허리가 아파요"]] * 4
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(recommender.recommend, symptoms))
    assert stub_repo.roster_calls == 1
    assert [r.doctors[0].department for r in results[:4]] == ["정형외과", "신경과", "내과", "신경외과"]

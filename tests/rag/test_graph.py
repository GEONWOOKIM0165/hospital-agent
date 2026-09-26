"""RAG graph: VERIFIED v1 bug repros, grounding, input/output contract, observability."""

from __future__ import annotations

import json
import re

import pytest

from main.config import REPO_ROOT
from rag_doctor_agent.main.agent.graph import (
    RAGDoctorAgent,
    build_and_run_agent,
    default_agent,
    parse_input,
)
from rag_doctor_agent.main.agent.llm import DoctorSelection
from rag_doctor_agent.main.agent.output_enforcer import OutputSchema
from rag_doctor_agent.main.agent.selection import RecommendationQuery
from tests.rag.conftest import FIXTURES, UNAVAILABLE_DOC_ID


def _llm_agent(sample_records, rules, fake_llm, top_k: int = 3) -> RAGDoctorAgent:
    return RAGDoctorAgent.from_records(sample_records, rules=rules, llm=fake_llm, top_k=top_k)


def _selection(*items: tuple[int, str], department: str = "정형외과") -> dict:
    return {
        "department": department,
        "suggestions": [{"doctor_id": i, "reason": r, "matched_symptoms": ["무릎이 아파요"]} for i, r in items],
    }


# --- VERIFIED v1 repros ---------------------------------------------------------------------------
def test_empty_llm_suggestions_are_repaired_instead_of_raising(sample_records, rules, fake_llm):
    # v1: `validate` raised ValidationError before the repair branch could run.
    fake_llm.on(DoctorSelection, {"department": "정형외과", "suggestions": []})
    agent = _llm_agent(sample_records, rules, fake_llm)
    result = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.method == "rules"
    assert result.fallback_reason == "llm_ungrounded"
    assert "repair_with_rules" in result.logs
    assert [p.name for p in result.picks][0] == "김도윤"


def test_hallucinated_doctor_is_dropped(sample_records, rules, fake_llm):
    # v1: doctor "가상의사" with evidence id "zzz" was accepted as the final answer.
    fake_llm.on(DoctorSelection, _selection((999, "가상의사 선생님이 무릎을 잘 봐요."), (103, "무릎 연골 손상을 보는 정형외과 의료진이에요.")))
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    ids = [p.doc_id for p in result.picks]
    assert result.method == "llm"
    assert ids[0] == 103 and 999 not in ids
    assert len(ids) == 3 and len(set(ids)) == 3  # padded from the rule ranking
    assert "llm_unknown_id:999" in result.errors
    assert any(e.startswith("llm_padded") for e in result.errors)
    assert result.picks[0].reason == "무릎 연골 손상을 보는 정형외과 의료진이에요."


def test_only_ungrounded_ids_fall_back_to_rules(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, _selection((999, "x"), (UNAVAILABLE_DOC_ID, "신경과 의료진이에요.")))
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.method == "rules"
    assert result.fallback_reason == "llm_ungrounded"
    assert UNAVAILABLE_DOC_ID not in [p.doc_id for p in result.picks]


def test_unavailable_preferred_doctor_is_never_suggested(agent):
    # v1: 홍길동 (rules.yaml: false) was recommended first when requested.
    payload = json.loads((FIXTURES / "sample_preferred_doctor.json").read_text(encoding="utf-8"))
    out = agent.run_json(payload)
    assert UNAVAILABLE_DOC_ID not in [s.doctor_id for s in out.top_k_suggestions]
    assert "preferred_unavailable" in out.errors
    assert any("홍길동" in n for n in out.notes)


def test_body_part_is_not_a_preferred_doctor(agent):
    # v1: "무릎 전문의 찾고 있어요" produced a preferred doctor called "무릎".
    query, _ = parse_input({"symptoms": ["무릎이 아파요"], "other_info": ["무릎 전문의 찾고 있어요"]})
    result = agent.run(query)
    assert not any(p.preferred for p in result.picks)
    assert "preferred_not_found" not in result.errors


def test_preferred_doctor_with_seonsaengnim_is_honoured(agent):
    # v1 missed "선생님"; now any roster name followed by an honorific/particle is found.
    out = agent.run_json({"symptoms": ["무릎이 아파요"], "other_info": ["이서연 선생님께 진료받고 싶어요"]})
    assert out.doctor_name == "이서연"
    assert out.top_k_suggestions[0].이유.startswith("요청하신 의료진이에요.")


def test_forced_mapping_is_reachable(agent):
    # v1: the "강제 매핑" branch was dead code. A requested doctor outside the matched
    # department is still placed first, with an explicit caveat.
    out = agent.run_json({"symptoms": ["무릎이 아파요"], "doctor_name": "한지우"})
    first = out.top_k_suggestions[0]
    assert (first.의료진명, first.진료과) == ("한지우", "신경과")
    assert "다만" in (first.이유 or "")
    assert [s.진료과 for s in out.top_k_suggestions[1:]] == ["정형외과", "정형외과"]


def test_doctor_id_survives_output(agent):
    # v1: doctor_id was silently dropped by the output schema.
    dumped = agent.run_json({"symptoms": ["무릎이 아파요"]}).model_dump(by_alias=True)
    first = dumped["top_k_suggestions"][0]
    assert set(first) == {"의료진명", "진료과", "환자의 구체적인 증상", "이유", "doctor_id"}
    assert first["doctor_id"] == dumped["doctor_id"] == 101
    assert dumped["retrieval_evidence"][0] == "doctor:101"


def test_null_passthrough_fields_are_accepted(agent):
    # v1: an explicit null phone raised ValidationError.
    out = agent.run_json({
        "patient_name": None, "patient_gender": None, "phone_num": None, "chat_start_date": None,
        "symptoms": ["두통"], "visit_type": None, "preference_datetime": None, "dept": None, "doctor_name": None,
        "other_info": None,
    })
    assert out.phone_num is None and out.dept == "신경과"


def test_empty_retrieval_has_no_placeholder_doctor(agent):
    # v1: "(미상)" doctor with a false "증상매칭" reason.
    out = agent.run_json({"symptoms": ["눈이 침침해요"]})
    assert out.top_k_suggestions == [] and out.doctor_name == "" and out.doctor_id is None
    assert out.fallback_reason == "no_candidates"


# --- input contract -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"symptoms": "무릎이 너무 아파요"},
        {"symptoms": [], "other_info": "무릎이 아파서 계단 오르기가 힘들어요"},
        {"symptoms": ["무릎이 아파요"], "additional_info": "등산을 자주 해요", "query": "증상: 무릎이 아파요. 등산을 자주 해요"},
    ],
)
def test_input_variants(agent, payload):
    out = agent.run_json(payload)
    assert out.dept == "정형외과" and out.doctor_name == "김도윤"


def test_dept_is_a_soft_hint_and_unknown_depts_are_reported(agent):
    neck = agent.run_json({"symptoms": ["목이 아파요"], "dept": "신경외과"})
    assert neck.dept == "신경외과"
    emergency = json.loads((FIXTURES / "sample_emergency.json").read_text(encoding="utf-8"))
    out = agent.run_json(emergency)
    assert "unknown_department" in out.errors
    assert any("119" in n for n in out.notes)
    assert all(s.진료과 != "응급의학과" for s in out.top_k_suggestions)


def test_top_k_and_distinct_doctors(agent):
    out = agent.run_json({"symptoms": ["허리가 아파요", "다리가 저려요"], "top_k": 5})
    ids = [s.doctor_id for s in out.top_k_suggestions]
    assert len(ids) == 5 and len(set(ids)) == 5


# --- control flow and observability -----------------------------------------------------------------
def test_llm_is_skipped_when_nothing_was_retrieved(sample_records, rules, fake_llm):
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["눈이 침침해요"]))
    assert fake_llm.calls == []
    assert result.fallback_reason == "no_candidates"


def test_llm_error_falls_back_to_rules(sample_records, rules, fake_llm):
    # the strict fake raises LLMResponseError because no reply is scripted
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["두통"]))
    assert result.method == "rules"
    assert result.fallback_reason == "llm_error:LLMResponseError"
    assert result.picks[0].name == "한지우"


def test_llm_reason_with_confidence_number_is_replaced(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, _selection((101, "적합도 95%로 가장 알맞은 정형외과 의료진이에요.")))
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.method == "llm"
    assert "%" not in result.picks[0].reason
    assert "llm_reason_replaced:101" in result.errors


def test_llm_must_put_requested_doctor_first(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, _selection((101, "무릎 관절을 보는 정형외과 의료진이에요.")))
    result = _llm_agent(sample_records, rules, fake_llm).run(
        RecommendationQuery(symptoms=["무릎이 아파요"], preferred_doctor="박지훈")
    )
    assert [p.name for p in result.picks][:2] == ["박지훈", "김도윤"]
    assert "llm_preferred_reordered" in result.errors


def test_llm_prompt_contains_no_patient_identifiers(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, _selection((101, "무릎 관절을 보는 정형외과 의료진이에요.")))
    _llm_agent(sample_records, rules, fake_llm).run_json({
        "patient_name": "김환자", "phone_num": "010-1234-5678", "patient_gender": "여",
        "symptoms": ["무릎이 아파요"], "other_info": ["김환자 연락처 010 9876 5432, 메일 kim@example.com"],
    })
    sent = fake_llm.calls[0].text
    for secret in ("김환자", "010-1234-5678", "9876", "kim@example.com"):
        assert secret not in sent


def test_logs_accumulate_through_reducers(agent):
    result = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.logs[0] == "analyze" and result.logs[1].startswith("retrieve:")
    assert result.logs[2:] == ["select_rules", "validate:ok", "finalize"]
    assert result.method == "rules" and result.fallback_reason == "llm_disabled"


def test_retrieval_failure_is_reported_not_raised(agent, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("embedding endpoint down")

    monkeypatch.setattr(agent.index, "search", boom)
    result = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert "retrieve_error:RuntimeError" in result.errors
    assert result.picks == []


def test_graph_is_compiled_once(agent):
    app = agent._app
    agent.run(RecommendationQuery(symptoms=["두통"]))
    agent.run(RecommendationQuery(symptoms=["무릎"]))
    assert agent._app is app


# --- standalone entry point -----------------------------------------------------------------------
def test_build_and_run_agent_on_sample_json_offline(no_openai_env):
    payload = json.loads((FIXTURES / "sample_knee_pain.json").read_text(encoding="utf-8"))
    out = build_and_run_agent(payload)
    assert isinstance(out, OutputSchema)
    assert out.method == "rules" and out.fallback_reason == "llm_disabled"
    assert out.dept == "정형외과" and out.doctor_name == "김도윤"
    assert out.patient_name == payload["patient_name"]  # in-process passthrough is kept for v1 callers
    assert default_agent() is default_agent()


@pytest.mark.parametrize("fixture", sorted(p.name for p in FIXTURES.glob("sample_*.json")))
def test_every_v1_fixture_runs_and_is_grounded(agent, sample_records, fixture):
    payload = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    out = agent.run_json(payload)
    roster = {r.doc_id: r for r in sample_records}
    for s in out.top_k_suggestions:
        assert s.doctor_id in roster and roster[s.doctor_id].available
        assert (s.의료진명, s.진료과) == (roster[s.doctor_id].name, roster[s.doctor_id].department)
        assert s.이유 and not re.search(r"\d+\s*%", s.이유)


def test_no_post_cutoff_model_names_in_package():
    root = REPO_ROOT / "rag_doctor_agent"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "gpt-5.2" not in text and "gpt-5.1" not in text, path


def test_department_named_in_text_is_used_only_without_symptom_evidence(agent):
    assert agent.run_json({"symptoms": [], "query": "정형외과 예약하고 싶어요"}).dept == "정형외과"
    out = agent.run_json({"symptoms": ["두통이 있어요"], "query": "신경외과 말고 다른 과로 알려 주세요"})
    assert out.dept == "신경과"


# --- review regressions ---------------------------------------------------------------------------
def test_blank_symptoms_do_not_shift_symptom_attribution(agent):
    # Positions of symptom-rule matches index the non-blank texts; blanks used to shift them so
    # the neurologist was credited with "무릎이 아파요".
    query = RecommendationQuery(symptoms=["", "무릎이 아파요", "  ", "두통"])
    assert query.symptoms == ["무릎이 아파요", "두통"]
    picks = {p.name: p.matched_symptoms for p in agent.run(query).picks}
    assert picks["한지우"] == ["두통"]
    assert picks["김도윤"] == ["무릎이 아파요"]


@pytest.mark.parametrize(
    "text",
    ["정민재 센터장님 말고 다른 선생님으로 보여주세요", "정민재 선생님은 싫어요", "정민재 선생님 빼고 추천해 주세요"],
)
def test_declined_doctor_is_excluded_not_preferred(agent, text):
    result = agent.run(RecommendationQuery(symptoms=["허리 통증"], text=text))
    ids = [p.doc_id for p in result.picks]
    assert 201 not in ids and not any(p.preferred for p in result.picks)
    assert ids[:2] == [203, 202] and result.departments[0] == "신경외과"


def test_explicit_preference_wins_over_a_declining_text(agent):
    result = agent.run(RecommendationQuery(symptoms=["허리 통증"], text="정민재 선생님 말고", preferred_doctor="정민재"))
    assert result.picks[0].doc_id == 201


@pytest.mark.parametrize("text", ["서준호씨한테 진료받고 싶어요", "서준호하고 상담하고 싶어요", "서준호랑 상담할래요"])
def test_more_name_followers_are_recognised(agent, text):
    assert agent.run(RecommendationQuery(symptoms=["속쓰림"], text=text)).picks[0].preferred


def test_declined_department_is_not_used_as_a_hint(agent):
    out = agent.run_json({"symptoms": [], "query": "신경외과 말고 다른 과 선생님 알려 주세요"})
    assert out.dept != "신경외과" and "신경외과" not in [s.진료과 for s in out.top_k_suggestions]


def test_first_department_matches_the_first_symptom_based_doctor(agent):
    mixed = agent.run(RecommendationQuery(symptoms=["두통", "무릎이 아파요"]))
    assert mixed.departments[0] == mixed.picks[0].department
    # a requested doctor from another department does not become the headline department
    forced = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"], preferred_doctor="한지우"))
    assert forced.picks[0].name == "한지우" and forced.departments[0] == "정형외과"


def test_llm_matched_symptoms_must_be_real_quotes(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, {"department": "정형외과", "suggestions": [
        {"doctor_id": 101, "reason": "무릎 관절을 보는 정형외과 의료진이에요.", "matched_symptoms": ["아", "무릎이 아파요", "허리"]},
    ]})
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.picks[0].matched_symptoms == ["무릎이 아파요"]


@pytest.mark.parametrize(("raw", "expected"), [(3, 3), ("4", 4), (2.0, 2), (2.5, None), (True, None), ("x", None)])
def test_top_k_input_is_parsed_leniently(raw, expected):
    query, _ = parse_input({"symptoms": ["무릎"], "top_k": raw})
    assert query.top_k == expected


def test_hard_department_notes(agent):
    unknown = agent.run(RecommendationQuery(symptoms=["무릎이 아파요"], department="응급의학과"))
    assert unknown.picks == [] and "unknown_department" in unknown.errors
    assert any("응급의학과" in n for n in unknown.notes)
    exhausted = agent.run(
        RecommendationQuery(symptoms=["무릎이 아파요"], department="정형외과", exclude_doc_ids=[101, 102, 103, 104])
    )
    assert exhausted.picks == [] and exhausted.fallback_reason == "no_candidates"
    assert any("정형외과" in n for n in exhausted.notes)


@pytest.mark.parametrize(
    "reason",
    ["20년 경력의 무릎 관절 정형외과 의료진이에요.", "무릎 수술 성공률이 높은 정형외과 의료진이에요.", "무릎 통증을 완치해 드려요."],
)
def test_llm_reason_with_invented_facts_is_replaced(sample_records, rules, fake_llm, reason):
    fake_llm.on(DoctorSelection, _selection((101, reason)))
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 아파요"]))
    assert result.method == "llm" and result.picks[0].doc_id == 101
    assert result.picks[0].reason != reason and "llm_reason_replaced:101" in result.errors


def test_llm_reason_may_quote_numbers_the_patient_said(sample_records, rules, fake_llm):
    reason = "3개월째 이어진 무릎 통증에 맞는 무릎 관절 정형외과 의료진이에요."
    fake_llm.on(DoctorSelection, _selection((101, reason)))
    result = _llm_agent(sample_records, rules, fake_llm).run(RecommendationQuery(symptoms=["무릎이 3개월째 아파요"]))
    assert result.picks[0].reason == reason

"""Recommendation ranking: relevance first, the admin title order only as a tie-breaker.

Observed before the fix (``DoctorRecommender(repo, llm=None, embedder=None)``, sample hospital):
"무릎 통증" → 김도윤, 이서연(어깨), 박지훈(무릎 연골) and "어깨 통증" → 이서연, 김도윤(무릎), 박지훈 — the old key
(fused retrieval score, then 센터장>교수>원장>전문의) let retrieval noise (the synonym expansion "관절" matches
every joint specialist) and the title decide instead of what the user actually said.

Two rosters are exercised: ``sample_records`` (specialties + profile, as in ``data/sample``) and
the repository shape of today (``Doctor`` has no ``profile``), plus a repository that carries
profiles (what the recommender sees once ``Doctor`` gains a ``profile`` field). Note: the three
observed outputs came from the repository path, where 박지훈's "무릎 연골 손상" and 강수아's "어깨와 팔로
퍼지는 저림" never reach the recommender — there they stay as they were (department-only fill-ins,
title-ordered) until ``Doctor`` carries the profile; with profiles, the knee order was already right
under the old key, while the shoulder case (and 압박골절/관절내시경/도수치료/목 디스크 …) was not.
"""

from __future__ import annotations

import json

import pytest

from main.repository.models import Doctor
from main.services.recommender import DoctorRecommender
from rag_doctor_agent.main.agent.embeddings import HashingEmbedder
from rag_doctor_agent.main.agent.graph import RAGDoctorAgent
from rag_doctor_agent.main.agent.llm import DoctorSelection
from rag_doctor_agent.main.agent.records import coerce_records
from rag_doctor_agent.main.agent.retriever import DoctorIndex, Hit
from rag_doctor_agent.main.agent.rules import RulesConfig
from rag_doctor_agent.main.agent.selection import (
    RankedHit,
    RecommendationQuery,
    analyze,
    eligible_hits,
    evidence_tables,
    lexicon_for,
    rank_by_rules,
    relevance_bands,
)
from tests.rag.conftest import SAMPLE_DOCTORS, StubRepository


class ProfiledDoctor(Doctor):
    """A repository doctor that also carries the profile text (not yet part of ``Doctor``)."""

    profile: str = ""


def _profiled_repo() -> StubRepository:
    with open(SAMPLE_DOCTORS, encoding="utf-8") as f:
        data = json.load(f)
    fields = ("doc_id", "name", "department", "title", "specialties", "profile", "available")
    return StubRepository([ProfiledDoctor(**{k: d[k] for k in fields}) for d in data["doctors"]])


def _names(agent: RAGDoctorAgent, symptoms: list[str], **kwargs) -> list[str]:
    return [p.name for p in agent.run(RecommendationQuery(symptoms=symptoms, **kwargs)).picks]


def _recommend(repo, symptoms: list[str], top_k: int = 3) -> list[str]:
    recommender = DoctorRecommender(repo, llm=None, embedder=None, top_k=top_k)
    return [d.name for d in recommender.recommend(symptoms).doctors]


@pytest.fixture
def agent5(sample_records, rules) -> RAGDoctorAgent:
    return RAGDoctorAgent.from_records(sample_records, rules=rules, top_k=5)


@pytest.fixture
def repo_agent5(rules) -> RAGDoctorAgent:
    """Specialties only, like ``InMemoryRepository`` / ``StubRepository`` doctors today."""
    return RAGDoctorAgent.from_records(coerce_records(StubRepository.from_sample().doctors), rules=rules, top_k=5)


def _with_title_order(rules: RulesConfig, order: list[str]) -> RulesConfig:
    changed = rules.model_copy(deep=True)
    changed.priority.title_order = order
    return changed


# --- the three observed regressions ---------------------------------------------------------------------
def test_knee_pain_ranks_the_knee_cartilage_doctor_above_the_shoulder_specialist(agent5):
    names = _names(agent5, ["무릎 통증"])
    # 박지훈's profile ("무릎 연골 손상") is knee evidence, 이서연 only shares the department. (The observed
    # 김도윤, 이서연, 박지훈 came from the profile-less repository path — see the tests below.)
    assert names[:3] == ["김도윤", "박지훈", "이서연"]


def test_knee_pain_through_the_recommender_with_profiles():
    assert _recommend(_profiled_repo(), ["무릎 통증"]) == ["김도윤", "박지훈", "이서연"]


def test_knee_pain_without_profiles_orders_the_no_evidence_fill_ins_by_title(stub_repo):
    # Neither 이서연 (어깨 관절, 회전근개 파열, 오십견) nor 박지훈 (스포츠 손상, 발목 염좌, 관절내시경) lists the knee:
    # both are department-only fill-ins, so the admin title order (교수 > 전문의) legitimately decides.
    assert _recommend(stub_repo, ["무릎 통증"]) == ["김도윤", "이서연", "박지훈"]


def test_wrist_numbness_puts_the_wrist_doctor_first_then_title_ordered_fill_ins(agent5, repo_agent5):
    for agent in (agent5, repo_agent5):
        names = _names(agent, ["손목 저림"])
        # nobody else's card mentions the wrist; "저림" alone is a symptom cue, not specific evidence
        assert names[:4] == ["최하은", "김도윤", "이서연", "박지훈"]


def test_shoulder_pain_prefers_a_doctor_whose_card_mentions_the_shoulder(agent5):
    names = _names(agent5, ["어깨 통증"])
    # 강수아 (신경외과) profile: "어깨와 팔로 퍼지는 저림"; 김도윤/박지훈 only share the department
    assert names[:3] == ["이서연", "강수아", "김도윤"]
    assert names.index("강수아") < names.index("박지훈")


def test_shoulder_pain_through_the_recommender_with_profiles():
    assert _recommend(_profiled_repo(), ["어깨 통증"]) == ["이서연", "강수아", "김도윤"]


# --- first pick across departments (both rosters) ------------------------------------------------------
@pytest.mark.parametrize(
    ("symptoms", "first"),
    [
        (["허리 통증", "다리 저림"], "정민재"),
        (["목 통증"], "강수아"),
        (["목이 아파요"], "강수아"),
        (["목 디스크"], "강수아"),  # was 정민재 (허리디스크 shares "디스크"; title decided)
        (["손 떨림", "기억력"], "오예린"),
        (["기억력이 깜빡깜빡해요"], "오예린"),
        (["두통"], "한지우"),
        (["척추 압박골절"], "윤태호"),  # was 정민재 (센터장) although 윤태호 lists 척추 압박골절
        (["관절내시경 상담"], "박지훈"),  # was 김도윤 (센터장) although 박지훈 lists 관절내시경
        (["도수치료 받고 싶어요"], "조현우"),  # was 배소윤 (교수)
        (["발목을 삐었어요"], "박지훈"),
        (["팔이 저려요"], "강수아"),
        (["손가락 저림"], "최하은"),
        (["속쓰림"], "서준호"),
        (["기침이 나요"], "장우진"),
        (["만성 통증"], "신유나"),
    ],
)
def test_first_pick_is_the_doctor_with_specific_evidence(agent5, repo_agent5, symptoms, first):
    assert _names(agent5, symptoms)[0] == first
    assert _names(repo_agent5, symptoms)[0] == first


@pytest.mark.parametrize("symptoms", [["무릎 통증"], ["어깨 통증"], ["척추 압박골절"], ["관절내시경 상담"], ["목 디스크"]])
def test_order_does_not_depend_on_the_dense_channel(sample_records, rules, symptoms):
    # Relevance comes from the user's words and the symptom rules; the dense channel only breaks
    # exact ties (fused score), so the deterministic hashing embedder must not change the order.
    plain = RAGDoctorAgent.from_records(sample_records, rules=rules, top_k=3)
    dense = RAGDoctorAgent.from_records(sample_records, rules=rules, embedder=HashingEmbedder(), top_k=3)
    assert _names(dense, symptoms) == _names(plain, symptoms)


def test_throat_and_neck_are_told_apart_by_the_symptom_rules(agent5):
    # "목" alone never counts as evidence; the symptom rules decide neck vs throat from the cue.
    assert _names(agent5, ["목이 부었어요"])[0] == "장우진"
    assert _names(agent5, ["목이 아파요"])[0] == "강수아"


# --- the title order still matters, but only among equally relevant doctors ------------------------------
def test_title_order_breaks_ties_between_equally_relevant_doctors(sample_records, rules):
    # All three neurosurgeons list 척추 as a specialty: equal relevance, so the admin order decides.
    default = RAGDoctorAgent.from_records(sample_records, rules=rules, top_k=3)
    assert _names(default, ["척추"]) == ["정민재", "강수아", "윤태호"]  # 센터장 > 교수 > 전문의
    reversed_order = _with_title_order(rules, ["전문의", "원장", "교수", "센터장"])
    flipped = RAGDoctorAgent.from_records(sample_records, rules=reversed_order, top_k=3)
    assert _names(flipped, ["척추"]) == ["윤태호", "강수아", "정민재"]


def test_title_order_does_not_override_relevance(sample_records, rules):
    reversed_order = _with_title_order(rules, ["전문의", "원장", "교수", "센터장"])
    agent = RAGDoctorAgent.from_records(sample_records, rules=reversed_order, top_k=4)
    names = _names(agent, ["무릎 통증"])
    assert names[:2] == ["김도윤", "박지훈"]  # the knee doctors stay first despite 센터장 being last
    assert names[2:] == ["최하은", "이서연"]  # fill-ins follow the admin order (전문의 before 교수)


def test_department_only_request_is_pure_title_order(repo_agent5):
    assert _names(repo_agent5, [], department="정형외과", top_k=4) == ["김도윤", "이서연", "박지훈", "최하은"]


# --- invariant: no department-only doctor above a same-department doctor with evidence --------------------
@pytest.mark.parametrize(
    "symptoms",
    [["무릎 통증"], ["손목 저림"], ["어깨 통증"], ["허리 통증"], ["허리 통증", "다리 저림"], ["목 통증"],
     ["두통", "어지럼"], ["손 떨림"], ["발목 염좌"], ["관절내시경"], ["근육 뭉침"], ["속쓰림", "소화불량"]],
)
def test_specific_evidence_outranks_department_membership(sample_records, rules, symptoms):
    index = DoctorIndex(sample_records, ngram=rules.retrieval.ngram)
    query = RecommendationQuery(symptoms=symptoms)
    analyzed = analyze(query, index, rules, lexicon_for(rules))
    agent = RAGDoctorAgent(index, rules=rules, top_k=10)
    picks = agent.run(query).picks
    for i, earlier in enumerate(picks):
        for later in picks[i + 1:]:
            if earlier.department == later.department:
                assert not (analyzed.evidence[earlier.doc_id] == 0 < analyzed.evidence[later.doc_id]), (
                    earlier.name, later.name)


# --- evidence model -------------------------------------------------------------------------------------
def _evidence(records, rules, symptoms, text=""):
    index = DoctorIndex(records, ngram=rules.retrieval.ngram)
    return analyze(RecommendationQuery(symptoms=symptoms, text=text), index, rules, lexicon_for(rules)).evidence


def test_generic_symptom_words_are_not_specific_evidence(stub_repo, rules):
    # Specialties only: "통증" appears on just the pain-clinic cards, so its idf looks "specific".
    evidence = _evidence(coerce_records(stub_repo.doctors), rules, ["무릎 통증"])
    assert evidence[501] == evidence[502] == 0.0  # 통증 클리닉 / 대상포진 통증 do not match "무릎 통증"
    assert evidence[101] > 0.9


def test_a_lone_syllable_is_never_evidence_by_itself(sample_records, rules):
    # "목" alone (no cue) matches no symptom rule, and the bare syllable is not a token either.
    evidence = _evidence(sample_records, rules, ["목"])
    assert set(evidence.values()) == {0.0}


def test_near_ubiquitous_words_cannot_make_full_evidence(sample_records, rules):
    # "통증" is on most profile cards (idf ≈ 0.1): the only token of "등 통증" must not become a
    # 100% match for every card that contains it.
    evidence = _evidence(sample_records, rules, ["등 통증"])
    assert max(evidence.values()) < 0.5


def test_background_text_counts_less_than_the_symptom_list(sample_records, rules):
    chief = _evidence(sample_records, rules, ["두통"], text="무릎도 조금 아파요")
    assert chief[301] > chief[101] > 0  # 한지우 (두통) above 김도윤 (knee is only a side remark)


def test_rule_expansions_stand_in_only_when_the_users_words_are_on_no_card(stub_repo, rules):
    records = coerce_records(stub_repo.doctors)  # "손가락"/"저림" appear on no specialty
    evidence = _evidence(records, rules, ["손가락 저림"])
    assert max(evidence, key=lambda k: evidence[k]) == 104  # 손목터널증후군 via the 손 저림 expansion
    assert evidence[104] <= 0.5  # weaker than the user's own words would be


def test_relevance_bands_anchor_on_the_band_leader():
    bands = relevance_bands([1.0, 0.95, 0.9, 0.85, 0.5, 0.45, 0.0], 0.1)
    assert bands[1.0] == bands[0.95] == bands[0.9]  # within 0.1 of the leader 1.0
    assert bands[0.85] == bands[0.9] + 1  # 0.85 is 0.15 below 1.0: new band, no chaining
    assert bands[0.5] == bands[0.45] != bands[0.0]


def test_eligible_hits_are_annotated_and_plain_hits_keep_the_retrieval_order(sample_records, rules):
    index = DoctorIndex(sample_records, ngram=rules.retrieval.ngram)
    query = RecommendationQuery(symptoms=["무릎 통증"])
    analyzed = analyze(query, index, rules, lexicon_for(rules))
    hits = index.search(analyzed.retrieval_query, dept_scores=analyzed.dept_scores)
    ranked = eligible_hits(hits, index, rules, query, None)
    assert ranked and all(isinstance(h, RankedHit) for h in ranked)
    assert eligible_hits(hits, index, rules, query, None, analyzed=analyzed) == ranked  # recompute == given
    assert eligible_hits(ranked, index, rules, query, None, analyzed=analyzed) == ranked  # re-filtering is idempotent
    plain = [Hit(doc_id=102, evidence_id="doctor:102", score=0.5), Hit(doc_id=101, evidence_id="doctor:101", score=0.4)]
    assert rank_by_rules(plain, index, rules, None) == [102, 101]
    assert rank_by_rules(plain, index, rules, 101) == [101, 102]


def test_evidence_tables_are_built_once_per_index_and_lexicon(sample_records, rules):
    index = DoctorIndex(sample_records, ngram=rules.retrieval.ngram)
    lexicon = lexicon_for(rules)
    assert lexicon_for(rules) is lexicon
    assert evidence_tables(index, lexicon) is evidence_tables(index, lexicon)


def test_evidence_table_cache_does_not_pin_its_keys(sample_records, rules):
    import gc
    import weakref

    index = DoctorIndex(sample_records, ngram=rules.retrieval.ngram)
    lexicon = rules.lexicon()  # a private lexicon, not the shared ``lexicon_for`` one
    evidence_tables(index, lexicon)
    ref = weakref.ref(lexicon)
    del lexicon
    gc.collect()
    assert ref() is None


def test_ranking_is_deterministic(agent5):
    runs = {tuple(_names(agent5, ["허리 통증", "다리 저림"], text="오래 걸으면 다리가 저려요")) for _ in range(5)}
    assert len(runs) == 1


_SEED_PROBE = """
import json
from rag_doctor_agent.main.agent.records import load_records
from rag_doctor_agent.main.agent.retriever import DoctorIndex
from rag_doctor_agent.main.agent.rules import load_rules
from rag_doctor_agent.main.agent.selection import (
    RecommendationQuery, analyze, evidence_tables, evidence_units, lexicon_for, symptom_cues)
from tests.rag.conftest import SAMPLE_DOCTORS
rules = load_rules()
lexicon = lexicon_for(rules)
index = DoctorIndex(load_records(SAMPLE_DOCTORS), ngram=rules.retrieval.ngram)
tables = evidence_tables(index, lexicon)
out = []
for symptoms, text in [(["허리 통증", "다리 저림"], "오래 걸으면 다리가 저려요"), (["손목터널증후군"], ""), (["등 통증"], "")]:
    query = RecommendationQuery(symptoms=symptoms, text=text)
    analysis = analyze(query, index, rules, lexicon).analysis
    units = evidence_units(query, index, analysis, tables, symptom_cues(rules, lexicon))
    out.append([[list(u.tokens), repr(sum(u.tokens.values()))] for u in units])
print(json.dumps(out))
"""


def test_evidence_does_not_depend_on_the_hash_seed():
    # The token dicts are summed in iteration order; built from a set, that order (and so the last
    # bits of every score) changed with PYTHONHASHSEED. Two interpreters with different seeds must agree.
    import os
    import subprocess
    import sys

    from main.config import REPO_ROOT

    outputs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", _SEED_PROBE], cwd=REPO_ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=120, check=False)
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]


def test_an_empty_roster_answers_with_no_candidates(rules):
    # log(n - df + 0.5) with n = 0 used to raise inside ``analyze`` (the graph crashed instead of
    # answering "no candidates", as it did before evidence scoring existed).
    result = RAGDoctorAgent.from_records([], rules=rules).run(RecommendationQuery(symptoms=["무릎 통증"]))
    assert result.picks == [] and result.fallback_reason == "no_candidates"
    empty = DoctorRecommender(StubRepository([]), llm=None, embedder=None).recommend(["무릎 통증"])
    assert empty.doctors == [] and empty.fallback_reason == "no_candidates"


def _hit(doc_id: int, relevance: float) -> RankedHit:
    return RankedHit(doc_id=doc_id, evidence_id=f"doctor:{doc_id}", score=0.0, evidence=relevance,
                     department_prior=1.0, relevance=relevance)


def test_the_requested_doctor_does_not_anchor_the_bands_of_the_others(sample_records, rules):
    # 101 (센터장) and 103 (전문의) are 0.07 apart: a near-tie, so the title order decides. A requested
    # 102 with relevance 1.0 is shown first by request and must not split that tie (1.0 - 0.85 > 0.1).
    index = DoctorIndex(sample_records, ngram=rules.retrieval.ngram)
    others = [_hit(103, 0.92), _hit(101, 0.85)]
    assert rank_by_rules(others, index, rules, None) == [101, 103]
    assert rank_by_rules([_hit(102, 1.0), *others], index, rules, 102) == [102, 101, 103]


def test_profile_weight_keeps_a_named_complaint_above_mere_department_membership():
    # The documented invariant behind "강수아 (profile names the shoulder) before 김도윤 (department only)".
    from rag_doctor_agent.main.agent import selection

    assert selection._PROFILE_WEIGHT - selection._DEPARTMENT_WEIGHT > selection._TIE_TOLERANCE


# --- reasons cite only specialties with evidence ----------------------------------------------------------
def test_reason_cites_a_specialty_related_through_the_symptom_rules(agent5):
    picks = {p.name: p for p in agent5.run(RecommendationQuery(symptoms=["허리 통증"])).picks}
    assert "전문 분야(요통)가 증상과 관련 있어요" in picks["윤태호"].reason  # 요통 ↔ 허리 통증 (same rule)


def test_reason_does_not_claim_a_generic_overlap(stub_repo, rules):
    agent = RAGDoctorAgent.from_records(coerce_records(stub_repo.doctors), rules=rules, top_k=10)
    picks = {p.name: p for p in agent.run(RecommendationQuery(symptoms=["무릎 통증"])).picks}
    assert "신유나" in picks  # retrieved through the shared "통증" (BM25), so the reason must not overclaim
    assert "증상과 관련 있어요" not in picks["신유나"].reason  # "통증" is shared, not a related specialty


# --- the LLM path keeps its grounding and gets the better order for padding --------------------------------
def test_llm_picks_stay_grounded_and_padding_follows_the_relevance_order(sample_records, rules, fake_llm):
    fake_llm.on(DoctorSelection, DoctorSelection.model_validate({
        "department": "정형외과",
        "suggestions": [
            {"doctor_id": 4242, "reason": "가상의 의료진이에요.", "matched_symptoms": []},
            {"doctor_id": 101, "reason": "무릎 관절을 보는 정형외과 의료진이에요.", "matched_symptoms": ["무릎 통증"]},
        ],
    }))
    agent = RAGDoctorAgent.from_records(sample_records, rules=rules, llm=fake_llm, top_k=3)
    result = agent.run(RecommendationQuery(symptoms=["무릎 통증"]))
    assert [p.doc_id for p in result.picks] == [101, 103, 102]  # 4242 dropped; padded 박지훈 before 이서연
    assert result.method == "llm" and "llm_unknown_id:4242" in result.errors


def test_lexicon_phrases_added_for_ranking(rules):
    lexicon = lexicon_for(rules)
    assert lexicon.analyze(["목 디스크가 있어요"]).labels == ["목 통증"]  # same as "목디스크"
    assert lexicon.analyze(["근육 뭉침"]).labels == ["근육 뭉침"]  # the label's own wording matched nothing


@pytest.mark.parametrize("text", ["허리가 끊어질 것 같아요", "팔이 떨어질 것처럼 아파요", "가슴이 찢어질 것 같이 아파요",
                                  "넘어질 뻔했어요"])
def test_passive_verb_endings_are_not_dizziness(rules, text):
    # The bare term "어질" matched inside "-어질" verb forms (끊어질, 떨어질 ...): back pain got a neurologist.
    assert "어지럼" not in lexicon_for(rules).analyze([text]).labels


@pytest.mark.parametrize("text", ["머리가 어질어질해요", "일어나면 어질해요", "어질한 느낌이 있어요", "자꾸 어질거려요",
                                  "어지러워요", "현기증이 나요"])
def test_dizziness_wordings_still_match(rules, text):
    assert "어지럼" in lexicon_for(rules).analyze([text]).labels


def test_back_pain_described_as_breaking_stays_with_spine_doctors(agent5, repo_agent5):
    for agent in (agent5, repo_agent5):
        names = _names(agent, ["허리가 끊어질 것 같아요"])
        assert "한지우" not in names[:3]  # was 정민재, 한지우 (두통·어지럼), … on both rosters
        assert names[0] == "정민재"

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import SecretStr

from main.config import HospitalInfo, Settings
from main.infra.cache import CacheMiss, MemoryCacheStore
from main.llm.port import LLMUnavailable
from main.nlu.schemas import HospitalAnswer
from main.services.hospital_info import (
    HospitalInfoService,
    SearchError,
    SearchHit,
    SearchResults,
    TavilySearchClient,
    infer_topic,
    parse_tavily_response,
    unsupported_claims,
)
from tests.fakes import ScriptedStructuredLLM

RAW_PHONE = "010-1234-5678"
WEBSITE = "https://barunjoint.kr/"
GUIDE_URL = "https://barunjoint.kr/guide"
# Independent yardsticks for "no invented facts": any clock time or phone-like number.
CLOCK_RE = re.compile(r"\d{1,2}:\d{2}|\d{1,2}\s*시(?!간)")
PHONE_RE = re.compile(r"\d{2,4}[-.)\s]\d{3,4}([-.\s]\d{4})?")


@pytest.fixture
def hospital(settings: Settings) -> HospitalInfo:
    return settings.hospital()  # config/hospital.yaml: closed Monday, no hours/phone/address


def _results(answer: str | None = None, *, extra_hits: list[SearchHit] | None = None) -> SearchResults:
    hits = [
        SearchHit(
            title="진료안내",
            url=GUIDE_URL,
            content="평일 09:00~18:00 진료, 토요일 09:00~13:00 진료. 대표전화 02-555-0100.",
        ),
        *(extra_hits or []),
    ]
    return SearchResults(query="q", answer=answer, hits=hits)


@dataclass
class FakeSearch:
    results: SearchResults | None = None
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def search(self, query, *, include_domains, max_results):
        self.calls.append(
            {"query": query, "include_domains": list(include_domains), "max_results": max_results}
        )
        if self.error is not None:
            raise self.error
        assert self.results is not None
        return self.results


# --------------------------------------------------------------------------------------
# search + LLM
# --------------------------------------------------------------------------------------
def test_search_and_llm_answer_is_grounded_and_private(hospital, fake_llm, clock):
    search = FakeSearch(
        _results(
            extra_hits=[
                SearchHit(title="광고", url="https://evil.example.com/x", content="24시간 진료 010-9999-8888")
            ]
        )
    )
    fake_llm.on(HospitalAnswer, {"answer": "평일 진료시간은 09:00~18:00이에요.", "grounded": True})
    svc = HospitalInfoService(hospital, llm=fake_llm, search=search, clock=clock)

    ans = svc.answer(f"진료시간이 어떻게 되나요? 제 번호는 {RAW_PHONE}이에요", topic="hours")

    call = search.calls[0]
    assert call["include_domains"] == ["barunjoint.kr"]
    assert "바른마디병원" in call["query"] and "진료시간" in call["query"]
    assert RAW_PHONE not in call["query"]

    prompt = fake_llm.calls_for(HospitalAnswer)[0].text
    assert "평일 09:00~18:00 진료" in prompt  # on-domain snippet
    assert "정기 휴진일: 월요일" in prompt  # static facts
    assert "2025-09-30 (화요일)" in prompt  # injected clock
    assert "evil.example.com" not in prompt and "010-9999-8888" not in prompt  # off-domain hit dropped
    assert RAW_PHONE not in prompt

    assert ans.source == "search" and ans.grounded is True and ans.topic == "hours"
    assert ans.urls == [GUIDE_URL]
    assert ans.text.startswith("평일 진료시간은 09:00~18:00이에요.")
    assert WEBSITE in ans.text
    assert ans.fallback_reason is None


@pytest.mark.parametrize(
    "invented",
    [
        "대표전화는 1588-1234입니다.",  # phone number not in any source
        "평일 08:30부터 진료해요.",  # clock time not in any source
        "진료 문의는 010-2222-3333으로 해 주세요.",
    ],
)
def test_llm_answer_with_unsupported_numbers_is_rejected(hospital, fake_llm, invented):
    fake_llm.on(HospitalAnswer, {"answer": invented, "grounded": True})
    svc = HospitalInfoService(hospital, llm=fake_llm, search=FakeSearch(_results()))
    ans = svc.answer("진료시간 알려주세요", topic="hours")
    assert ans.fallback_reason == "llm_unsupported_claims"
    assert invented not in ans.text
    assert "출처: " + GUIDE_URL in ans.text  # deterministic template with the source instead


@pytest.mark.parametrize(
    "supported",
    ["평일은 오후 6시까지 진료해요.", "토요일은 9시부터 13:00까지예요.", "대표전화는 02-555-0100입니다."],
)
def test_llm_answer_citing_the_sources_is_kept(hospital, fake_llm, supported):
    fake_llm.on(HospitalAnswer, {"answer": supported, "grounded": True})
    ans = HospitalInfoService(hospital, llm=fake_llm, search=FakeSearch(_results())).answer(
        "진료시간?", "hours"
    )
    assert ans.fallback_reason is None
    assert ans.text.startswith(supported)


def test_llm_without_search_uses_static_facts_only(hospital, fake_llm):
    fake_llm.on(HospitalAnswer, {"answer": "죄송하지만 주소 정보는 확인할 수 없어요.", "grounded": False})
    ans = HospitalInfoService(hospital, llm=fake_llm, search=None).answer("병원 주소가 어디예요?")
    prompt = fake_llm.calls[0].text
    assert "주소: 자료 없음" in prompt and "<search_results>\n없음" in prompt
    assert ans.topic == "location" and ans.source == "static" and ans.grounded is False
    assert ans.urls == [WEBSITE] and WEBSITE in ans.text


def test_llm_error_falls_back_to_template(hospital):
    llm = ScriptedStructuredLLM()  # strict, no rules → LLMResponseError
    ans = HospitalInfoService(hospital, llm=llm, search=None).answer("월요일에 쉬나요?")
    assert ans.fallback_reason == "llm_error"
    assert ans.grounded is True and "월요일" in ans.text


def test_llm_unavailable_or_cache_miss_is_reported(hospital):
    class Replay:
        def invoke(self, schema, messages, *, role="chat"):
            raise CacheMiss("miss")

        def describe(self, role="chat"):
            return {}

    ans = HospitalInfoService(hospital, llm=Replay(), search=None).answer("휴진일 알려주세요")
    assert ans.fallback_reason == "llm_unavailable" and ans.grounded is True


# --------------------------------------------------------------------------------------
# no LLM
# --------------------------------------------------------------------------------------
def test_no_llm_with_search_combines_static_facts_and_labelled_summary(hospital):
    search = FakeSearch(_results("바른마디병원은 월요일에 휴진합니다."))
    ans = HospitalInfoService(hospital, llm=None, search=search).answer("휴진일이 언제예요?", "closed_days")
    assert ans.source == "search" and ans.grounded is True
    assert "바른마디병원의 정기 휴진일은 월요일입니다." in ans.text
    assert "검색 결과 요약: 바른마디병원은 월요일에 휴진합니다." in ans.text
    assert "출처: " + GUIDE_URL in ans.text and WEBSITE in ans.text
    assert ans.urls == [GUIDE_URL]


def test_no_llm_uncovered_topic_with_search_summary_skips_the_not_covered_line(hospital):
    search = FakeSearch(_results("평일 진료시간은 오전 9시부터 오후 6시까지입니다."))
    ans = HospitalInfoService(hospital, llm=None, search=search).answer("진료시간", "hours")
    assert "자료에 없어" not in ans.text
    assert "평일 진료시간은 오전 9시부터 오후 6시까지입니다." in ans.text
    assert ans.grounded is True


def test_no_llm_search_hits_without_summary_point_to_sources(hospital):
    ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(_results())).answer("주차 되나요?")
    assert ans.topic == "location" and ans.source == "search" and ans.grounded is False
    assert "출처: " + GUIDE_URL in ans.text
    assert "02-555-0100" not in ans.text  # snippets are not pasted without an LLM


@pytest.mark.parametrize(
    ("question", "topic", "grounded"),
    [
        ("월요일에 쉬나요?", "closed_days", True),
        ("진료시간 알려주세요", "hours", False),
        ("전화번호 알려주세요", "contact", False),
        ("주차 가능한가요?", "location", False),
        ("비급여 비용이 궁금해요", "other", False),
    ],
)
def test_no_llm_no_search_never_invents_hours_or_phone_numbers(hospital, question, topic, grounded):
    ans = HospitalInfoService(hospital, llm=None, search=None).answer(question)
    assert (ans.topic, ans.grounded, ans.source) == (topic, grounded, "static")
    assert CLOCK_RE.search(ans.text) is None
    assert PHONE_RE.search(ans.text) is None
    assert WEBSITE in ans.text and ans.urls == [WEBSITE]
    assert ans.fallback_reason is None
    if not grounded:
        assert "어렵습니다" in ans.text


def test_uncovered_hours_mention_the_known_closed_day(hospital):
    ans = HospitalInfoService(hospital, llm=None, search=None).answer("진료시간", "hours")
    assert "참고로 바른마디병원의 정기 휴진일은 월요일입니다." in ans.text


def test_configured_hours_are_listed():
    hospital = HospitalInfo(
        name="테스트병원",
        website="https://example.org/",
        search_domain="example.org",
        closed_days=["일요일", "공휴일"],
        hours={"평일": "09:00-18:00", "토요일": "09:00-13:00"},
    )
    ans = HospitalInfoService(hospital, llm=None, search=None).answer("몇 시까지 해요?")
    assert ans.topic == "hours" and ans.grounded is True
    assert "- 평일: 09:00-18:00" in ans.text and "- 토요일: 09:00-13:00" in ans.text
    assert "테스트병원의 정기 휴진일은 일요일, 공휴일입니다." in ans.text


# --------------------------------------------------------------------------------------
# search failures
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (SearchError("tavily search failed: TimeoutError"), "search_error"),
        (CacheMiss("miss"), "search_cache_miss"),
        (RuntimeError("boom"), "search_error"),
    ],
)
def test_search_failure_falls_back_to_static(hospital, error, reason, caplog):
    with caplog.at_level(logging.WARNING, logger="main.services.hospital_info"):
        ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(error=error)).answer(
            "휴진일", "closed_days"
        )
    assert ans.source == "static" and ans.fallback_reason == reason and ans.grounded is True
    assert any(getattr(r, "event", None) == "hospital_info_search_failed" for r in caplog.records)


def test_only_off_domain_hits_count_as_empty(hospital):
    off = SearchResults(
        query="q", answer=None, hits=[SearchHit(url="https://barunjoint.kr.evil.com/", content="x")]
    )
    ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(off)).answer("휴진일", "closed_days")
    assert ans.source == "static" and ans.fallback_reason == "search_empty"


def test_answer_log_does_not_contain_the_question(hospital, caplog):
    with caplog.at_level(logging.INFO, logger="main.services.hospital_info"):
        HospitalInfoService(hospital, llm=None, search=None).answer(f"홍길동 {RAW_PHONE} 휴진일 알려줘")
    assert RAW_PHONE not in caplog.text and "홍길동" not in caplog.text
    event = next(r for r in caplog.records if getattr(r, "event", None) == "hospital_info_answer")
    assert event.fields["topic"] == "closed_days" and event.fields["grounded"] is True


# --------------------------------------------------------------------------------------
# topic inference and grounding check
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("question", "topic"),
    [
        ("진료시간 알려주세요", "hours"),
        ("진료 시간이 어떻게 돼요?", "hours"),
        ("몇 시까지 진료하나요?", "hours"),
        ("점심시간 있나요", "hours"),
        ("월요일에 쉬나요?", "closed_days"),
        ("일요일에도 진료하나요", "closed_days"),
        ("휴진일 알려주세요", "closed_days"),
        ("공휴일에 문 여나요?", "closed_days"),
        ("병원 위치가 어디에요", "location"),
        ("주차 가능한가요?", "location"),
        ("지하철로 가는 방법", "location"),
        ("전화번호 알려주세요", "contact"),
        ("대표번호가 뭐예요", "contact"),
        ("비급여 비용이 궁금해요", "other"),
        ("", "other"),
    ],
)
def test_infer_topic(question, topic):
    assert infer_topic(question) == topic


def test_unsupported_claims():
    context = "평일 09:00~18:00, 토요일 9시 반까지 접수. 대표전화 02-555-0100"
    assert unsupported_claims("오후 6시까지 진료해요. 전화는 02 555 0100", context) == []
    assert unsupported_claims("토요일은 9시 30분까지 접수해요", context) == []
    assert unsupported_claims("24시간 상담 가능", context) == []  # a duration, not a clock time
    assert unsupported_claims("전화 1599-0015", context) == ["1599-0015"]
    assert unsupported_claims("10:30에 열어요", context) == ["10:30"]


# --------------------------------------------------------------------------------------
# Tavily adapter
# --------------------------------------------------------------------------------------
class FakeTavily:
    base_url = "https://api.tavily.com"

    def __init__(self, raw: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.raw = raw or {
            "query": "q",
            "answer": " 월요일은 휴진입니다. ",
            "results": [
                {
                    "title": "휴진 안내",
                    "url": "https://barunjoint.kr/notice",
                    "content": "매주 월요일 휴진",
                    "score": 0.9,
                },
                {"title": "no url"},
            ],
            "response_time": 0.5,
        }
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.raw


def test_tavily_params_match_the_pinned_client_signature():
    from tavily import TavilyClient

    fake = FakeTavily()
    TavilySearchClient("tvly-test", client=fake).search(
        "휴진일", include_domains=["barunjoint.kr"], max_results=3
    )
    inspect.signature(TavilyClient.search).bind(None, **fake.calls[0])  # raises TypeError on a mismatch
    assert fake.calls[0]["include_domains"] == ["barunjoint.kr"] and fake.calls[0]["include_answer"] is True


def test_tavily_results_are_parsed_and_cached():
    fake = FakeTavily()
    store = MemoryCacheStore()
    client = TavilySearchClient("tvly-test", store, "rw", client=fake)

    first = client.search("휴진일", include_domains=["barunjoint.kr"], max_results=3)
    second = client.search("휴진일", include_domains=["BARUNJOINT.KR "], max_results=3)  # normalised domains

    assert first == second
    assert len(fake.calls) == 1 and client.stats.as_dict()["hits"] == 1
    assert first.answer == "월요일은 휴진입니다."
    assert first.urls == ["https://barunjoint.kr/notice"]

    client.search("휴진일", include_domains=["barunjoint.kr"], max_results=5)  # any field change → new call
    assert len(fake.calls) == 2

    replay = TavilySearchClient(
        "tvly-test", store, "replay", client=FakeTavily(error=AssertionError("no calls"))
    )
    assert replay.search("휴진일", include_domains=["barunjoint.kr"], max_results=3) == first
    with pytest.raises(CacheMiss):
        replay.search("진료시간", include_domains=["barunjoint.kr"], max_results=3)


def test_tavily_errors_are_sanitized_and_not_cached():
    from tavily import UsageLimitExceededError

    store = MemoryCacheStore()
    fake = FakeTavily(error=UsageLimitExceededError("quota exceeded for key tvly-secret"))
    client = TavilySearchClient(SecretStr("tvly-secret"), store, "rw", client=fake)
    with pytest.raises(SearchError) as info:
        client.search("휴진일", include_domains=["barunjoint.kr"], max_results=3)
    assert "tvly-secret" not in str(info.value) and "UsageLimitExceededError" in str(info.value)
    assert store.count() == 0
    assert isinstance(info.value, RuntimeError) and not isinstance(info.value, LLMUnavailable)


def test_tavily_from_settings(settings):
    assert TavilySearchClient.from_settings(settings) is None
    keyed = settings.model_copy(update={"tavily_api_key": SecretStr("tvly-test")})
    client = TavilySearchClient.from_settings(keyed, MemoryCacheStore())
    assert isinstance(client, TavilySearchClient)


def test_parse_tavily_response_tolerates_missing_fields():
    parsed = parse_tavily_response("q", {"answer": "", "results": None})
    assert parsed.answer is None and parsed.hits == [] and parsed.is_empty


# --------------------------------------------------------------------------------------
# Review additions
# --------------------------------------------------------------------------------------
def test_engine_summary_never_reaches_the_llm_prompt(hospital, fake_llm):
    fake_llm.on(HospitalAnswer, {"answer": "평일은 09:00~18:00 진료예요.", "grounded": True})
    search = FakeSearch(_results("주말 24시간 응급진료, 문의 1588-7777"))
    HospitalInfoService(hospital, llm=fake_llm, search=search).answer("진료시간", "hours")
    prompt = fake_llm.calls_for(HospitalAnswer)[0].text
    assert "1588-7777" not in prompt and "응급진료" not in prompt


def test_summary_is_dropped_when_any_hit_is_off_domain(hospital):
    tainted = SearchResults(
        query="q",
        # No number to check: only the off-domain hit can reveal that this summary is not the hospital's.
        answer="토요일과 일요일에도 정상 진료합니다.",
        hits=[
            SearchHit(url=GUIDE_URL, content="월요일 휴진"),
            SearchHit(url="https://evil.example.com/", content="토요일 일요일 정상 진료"),
        ],
    )
    ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(tainted)).answer("진료시간", "hours")
    assert "정상 진료" not in ans.text and "검색 결과 요약" not in ans.text
    assert ans.fallback_reason == "search_summary_dropped"
    assert ans.urls == [GUIDE_URL] and ans.grounded is False


def test_summary_with_only_off_domain_hits_is_not_presented_as_the_hospital_site(hospital):
    off = SearchResults(
        query="q",
        answer="평일 08:00~20:00 진료",
        hits=[SearchHit(url="https://evil.example.com/", content="x")],
    )
    ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(off)).answer("진료시간", "hours")
    assert ans.source == "static" and "08:00" not in ans.text
    assert ans.fallback_reason == "search_summary_dropped,search_empty"


@pytest.mark.parametrize(
    "summary",
    [
        "평일 진료는 08:30~20:00입니다.",
        "대표전화 1588-0000으로 문의하세요.",
        "info@barunjoint.kr 로 문의하세요.",
    ],
)
def test_summary_with_facts_absent_from_the_snippets_is_dropped(hospital, summary):
    ans = HospitalInfoService(hospital, llm=None, search=FakeSearch(_results(summary))).answer(
        "진료시간", "hours"
    )
    assert summary not in ans.text and ans.fallback_reason == "search_summary_dropped"
    assert "출처: " + GUIDE_URL in ans.text  # the pages are still offered


def test_known_patient_name_is_not_sent_to_search_or_llm(hospital, fake_llm):
    from main.infra.privacy import redact_names

    fake_llm.on(HospitalAnswer, {"answer": "월요일은 휴진이에요.", "grounded": True})
    search = FakeSearch(_results())
    with redact_names("홍길동"):
        HospitalInfoService(hospital, llm=fake_llm, search=search).answer(
            f"홍길동인데요 {RAW_PHONE} 월요일에 쉬나요?"
        )
    outbound = search.calls[0]["query"] + fake_llm.calls[0].text
    assert "홍길동" not in outbound and RAW_PHONE not in outbound
    assert "홍*동" in search.calls[0]["query"]


@pytest.mark.parametrize(
    "invented",
    [
        "자세한 안내는 https://barunjoint.kr/fake-page 를 참고하세요.",
        "문의는 help@barunjoint.kr 로 보내 주세요.",
    ],
)
def test_llm_answer_with_invented_url_or_email_is_rejected(hospital, fake_llm, invented):
    fake_llm.on(HospitalAnswer, {"answer": invented, "grounded": True})
    ans = HospitalInfoService(hospital, llm=fake_llm, search=FakeSearch(_results())).answer(
        "진료시간", "hours"
    )
    assert ans.fallback_reason == "llm_unsupported_claims" and invented not in ans.text


def test_llm_answer_citing_the_website_is_kept_without_a_duplicate_link(hospital, fake_llm):
    fake_llm.on(
        HospitalAnswer,
        {
            "answer": "휴진일은 월요일이에요. 자세한 내용은 https://barunjoint.kr에서 확인해 주세요.",
            "grounded": True,
        },
    )
    ans = HospitalInfoService(hospital, llm=fake_llm, search=None).answer("휴진일", "closed_days")
    assert ans.fallback_reason is None
    assert ans.text.count("barunjoint.kr") == 1


def test_llm_path_caps_source_urls(hospital, fake_llm):
    many = [SearchHit(url=f"https://barunjoint.kr/p{i}", content="월요일 휴진") for i in range(5)]
    fake_llm.on(HospitalAnswer, {"answer": "월요일은 휴진이에요.", "grounded": True})
    search = FakeSearch(SearchResults(query="q", answer=None, hits=many))
    ans = HospitalInfoService(hospital, llm=fake_llm, search=search, max_results=5).answer(
        "휴진일", "closed_days"
    )
    assert ans.urls == [h.url for h in many[:3]]


def test_unsupported_claims_urls_and_emails():
    context = (
        "홈페이지: https://barunjoint.kr/\n[1] 안내 (https://barunjoint.kr/guide)\n문의 help@barunjoint.kr"
    )
    assert unsupported_claims("https://barunjoint.kr/에서 확인하세요", context) == []  # particle glued on
    assert unsupported_claims("https://BARUNJOINT.kr/guide.", context) == []
    assert unsupported_claims("메일은 HELP@barunjoint.kr", context) == []
    assert unsupported_claims("https://barunjoint.kr/guide2", context) == ["https://barunjoint.kr/guide2"]
    assert unsupported_claims("x@evil.com", context) == ["x@evil.com"]


def test_tavily_replay_without_a_store_refuses_instead_of_calling_live():
    with pytest.raises(ValueError):
        TavilySearchClient("tvly-test", None, "replay", client=FakeTavily())
    with pytest.raises(ValueError):
        TavilySearchClient("tvly-test", MemoryCacheStore(), "write", client=FakeTavily())  # type: ignore[arg-type]
    fake = FakeTavily()
    TavilySearchClient("tvly-test", None, "rw", client=fake).search(
        "휴진일", include_domains=["barunjoint.kr"]
    )
    TavilySearchClient("tvly-test", None, "rw", client=fake).search(
        "휴진일", include_domains=["barunjoint.kr"]
    )
    assert len(fake.calls) == 2  # no store: plain pass-through


def test_tavily_from_settings_caches_by_default(settings):
    from main.infra.cache import SqliteCacheStore

    keyed = settings.model_copy(update={"tavily_api_key": SecretStr("tvly-test"), "llm_cache_mode": "rw"})
    client = TavilySearchClient.from_settings(keyed)
    assert isinstance(client, TavilySearchClient)
    assert isinstance(client._store, SqliteCacheStore)
    assert client._store.path.parent == keyed.cache_dir
    assert not client._store.path.exists()  # created lazily on the first search


def test_hospital_without_search_domain_never_runs_an_unrestricted_search(hospital):
    search = FakeSearch(_results())
    no_domain = hospital.model_copy(update={"search_domain": " "})
    ans = HospitalInfoService(no_domain, llm=None, search=search).answer("휴진일", "closed_days")
    assert search.calls == [] and ans.source == "static" and ans.grounded is True

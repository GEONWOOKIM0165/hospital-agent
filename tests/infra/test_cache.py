from __future__ import annotations

import copy
import hashlib
import sqlite3
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from main.infra.cache import (
    CachedEmbedder,
    CachedStructuredLLM,
    CacheMiss,
    CacheStats,
    MemoryCacheStore,
    SqliteCacheStore,
    cache_key,
    cached_call,
)
from main.llm.port import LLMResponseError, LLMUnavailable
from main.nlu.schemas import HospitalAnswer, RouteDecision
from tests.fakes import ScriptedStructuredLLM

ROUTE = {
    "intent": "reservation",
    "action": "create",
    "symptoms": [],
    "info_topic": None,
    "continues_current_step": False,
    "confidence": 0.9,
}
MESSAGES = [SystemMessage("route the message"), HumanMessage("예약하고 싶어요")]


@pytest.fixture
def store(tmp_path):
    s = SqliteCacheStore(tmp_path / "cache" / "api.sqlite3")
    yield s
    s.close()


# --------------------------------------------------------------------------------------
# cache_key
# --------------------------------------------------------------------------------------
BASE_PAYLOAD = {
    "llm": {
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "params": {"temperature": 0.0},
    },
    "schema": "RouteDecision",
    "json_schema": {"type": "object", "properties": {"intent": {"type": "string"}}},
    "messages": [{"type": "system", "content": "route"}, {"type": "human", "content": "무릎이 아파요"}],
    "cache_version": "v1",
}


def test_cache_key_matches_the_documented_canonical_encoding():
    # Independent yardstick: hand-written canonical JSON, not the implementation's json.dumps call.
    assert cache_key({}) == hashlib.sha256(b"{}").hexdigest()
    expected = hashlib.sha256('{"a":1,"b":"무릎"}'.encode()).hexdigest()
    assert cache_key({"b": "무릎", "a": 1}) == expected


def test_cache_key_ignores_dict_ordering_at_every_level():
    reordered = {
        "cache_version": "v1",
        "messages": BASE_PAYLOAD["messages"],
        "json_schema": {"properties": {"intent": {"type": "string"}}, "type": "object"},
        "schema": "RouteDecision",
        "llm": {
            "params": {"temperature": 0.0},
            "model": "gpt-4.1-mini",
            "base_url": "https://api.openai.com/v1",
            "provider": "openai",
        },
    }
    assert cache_key(reordered) == cache_key(BASE_PAYLOAD)
    assert cache_key(copy.deepcopy(BASE_PAYLOAD)) == cache_key(BASE_PAYLOAD)


def _set(payload: dict, path: tuple, value) -> dict:
    out = copy.deepcopy(payload)
    target = out
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    return out


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("llm", "provider"), "azure"),
        (("llm", "base_url"), "http://localhost:8080/v1"),
        (("llm", "model"), "gpt-4.1"),
        (("llm", "params", "temperature"), 0.2),
        (("schema",), "PatientSlots"),
        (("json_schema", "properties", "intent", "type"), "integer"),
        (("messages", 0, "content"), "route!"),
        (("messages", 1, "type"), "ai"),
        (("messages", 1, "content"), "무릎이 아파요."),
        (("cache_version",), "v2"),
    ],
)
def test_cache_key_changes_when_any_single_field_changes(path, value):
    assert cache_key(_set(BASE_PAYLOAD, path, value)) != cache_key(BASE_PAYLOAD)


def test_cache_key_distinguishes_value_types():
    assert cache_key({"a": 1}) != cache_key({"a": "1"})
    assert cache_key({"a": None}) != cache_key({})


# --------------------------------------------------------------------------------------
# SqliteCacheStore
# --------------------------------------------------------------------------------------
def test_store_is_created_lazily_in_wal_mode_and_persists(tmp_path):
    path = tmp_path / "nested" / "api.sqlite3"
    s = SqliteCacheStore(path)
    assert not path.exists()
    assert s.get("ns", "k") is None
    assert path.exists()
    s.put("ns", "k", {"text": "무릎 통증", "n": [1, 2.5], "none": None})
    s.close()

    reopened = SqliteCacheStore(path)
    assert reopened.get("ns", "k") == {"text": "무릎 통증", "n": [1, 2.5], "none": None}
    assert reopened.get("other-ns", "k") is None  # namespaces are separate
    assert reopened.count() == 1 and reopened.count("ns") == 1
    reopened.close()

    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_store_distinguishes_stored_none_from_miss(store):
    sentinel = object()
    assert store.get("ns", "k", sentinel) is sentinel
    store.put("ns", "k", None)
    assert store.get("ns", "k", sentinel) is None


def test_store_is_thread_safe(store):
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(40):
                store.put("ns", f"{n}-{i}", {"n": n, "i": i})
                assert store.get("ns", f"{n}-{i}") == {"n": n, "i": i}
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert store.count("ns") == 8 * 40


# --------------------------------------------------------------------------------------
# CachedStructuredLLM
# --------------------------------------------------------------------------------------
def test_rw_mode_counts_hits_and_misses_and_calls_inner_once(store, fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    llm = CachedStructuredLLM(fake_llm, store, mode="rw")

    first = llm.invoke(RouteDecision, MESSAGES, role="router")
    second = llm.invoke(RouteDecision, MESSAGES, role="router")

    assert first == second == RouteDecision.model_validate(ROUTE)
    assert len(fake_llm.calls) == 1
    assert (llm.hits, llm.misses) == (1, 1)
    assert llm.stats() == {"mode": "rw", "hits": 1, "misses": 1, "hit_rate": 0.5}
    assert llm.describe("router") == fake_llm.describe("router")


def test_rw_entries_survive_a_new_wrapper_and_replay_reads_them(tmp_path, fake_llm):
    path = tmp_path / "api.sqlite3"
    fake_llm.on(RouteDecision, ROUTE)
    writer_store = SqliteCacheStore(path)
    CachedStructuredLLM(fake_llm, writer_store, mode="rw").invoke(RouteDecision, MESSAGES, role="router")
    writer_store.close()

    empty = ScriptedStructuredLLM()  # would raise if it were called
    reader_store = SqliteCacheStore(path)
    replay = CachedStructuredLLM(empty, reader_store, mode="replay")
    assert replay.invoke(RouteDecision, MESSAGES, role="router").intent == "reservation"
    assert empty.calls == [] and (replay.hits, replay.misses) == (1, 0)
    reader_store.close()


def test_replay_miss_raises_cache_miss_which_is_llm_unavailable(store, fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    llm = CachedStructuredLLM(fake_llm, store, mode="replay")
    with pytest.raises(CacheMiss) as info:
        llm.invoke(RouteDecision, MESSAGES)
    assert isinstance(info.value, LLMUnavailable)
    assert fake_llm.calls == []
    assert (llm.hits, llm.misses) == (0, 1)


def test_off_mode_never_touches_the_store(fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    mem = MemoryCacheStore()
    llm = CachedStructuredLLM(fake_llm, mem, mode="off")
    llm.invoke(RouteDecision, MESSAGES)
    llm.invoke(RouteDecision, MESSAGES)
    assert len(fake_llm.calls) == 2
    assert mem.count() == 0
    assert (llm.hits, llm.misses) == (0, 0)


class _DescribedFake(ScriptedStructuredLLM):
    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model

    def describe(self, role="chat"):
        return {"provider": "scripted", "model": self.model, "role": role}


def test_key_covers_model_role_schema_messages_and_version():
    llm = CachedStructuredLLM(_DescribedFake("m1"), MemoryCacheStore(), mode="rw")
    base = llm.key_for(RouteDecision, MESSAGES, role="router")
    other_model = CachedStructuredLLM(_DescribedFake("m2"), MemoryCacheStore(), mode="rw")
    other_version = CachedStructuredLLM(
        _DescribedFake("m1"), MemoryCacheStore(), mode="rw", cache_version="v2"
    )
    variants = [
        other_model.key_for(RouteDecision, MESSAGES, role="router"),
        other_version.key_for(RouteDecision, MESSAGES, role="router"),
        llm.key_for(RouteDecision, MESSAGES, role="chat"),
        llm.key_for(HospitalAnswer, MESSAGES, role="router"),
        llm.key_for(
            RouteDecision,
            [SystemMessage("route the message"), HumanMessage("예약하고 싶어요!")],
            role="router",
        ),
        # same text, different speaker
        llm.key_for(
            RouteDecision, [SystemMessage("route the message"), AIMessage("예약하고 싶어요")], role="router"
        ),
    ]
    assert base not in variants
    assert len(set(variants)) == len(variants)
    assert llm.key_for(RouteDecision, list(MESSAGES), role="router") == base


def test_schema_change_with_same_name_is_a_new_key():
    class Answer(BaseModel):
        text: str

    first = Answer

    class Answer(BaseModel):  # noqa: F811 - same class name, different JSON schema
        text: str
        grounded: bool

    llm = CachedStructuredLLM(_DescribedFake("m1"), MemoryCacheStore(), mode="rw")
    assert llm.key_for(first, MESSAGES) != llm.key_for(Answer, MESSAGES)


def test_errors_are_not_cached(fake_llm):
    fake_llm.on(RouteDecision, ROUTE, when="예약", times=None)
    fake_llm.strict = True
    mem = MemoryCacheStore()
    llm = CachedStructuredLLM(fake_llm, mem, mode="rw")
    with pytest.raises(LLMResponseError):
        llm.invoke(RouteDecision, [HumanMessage("안녕")])  # no rule → error
    assert mem.count() == 0
    fake_llm.on(RouteDecision, {**ROUTE, "intent": "greeting", "action": "none"}, when="안녕")
    assert llm.invoke(RouteDecision, [HumanMessage("안녕")]).intent == "greeting"
    assert mem.count() == 1


def test_invalid_cached_entry_is_recomputed_in_rw_and_a_miss_in_replay(fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    mem = MemoryCacheStore()
    llm = CachedStructuredLLM(fake_llm, mem, mode="rw")
    key = llm.key_for(RouteDecision, MESSAGES)
    mem.put("llm", key, {"intent": "not-a-valid-intent"})

    assert llm.invoke(RouteDecision, MESSAGES).intent == "reservation"
    assert len(fake_llm.calls) == 1
    assert mem.get("llm", key)["intent"] == "reservation"  # overwritten with the valid answer

    mem.put("llm", key, {"intent": "broken"})
    with pytest.raises(CacheMiss):
        CachedStructuredLLM(fake_llm, mem, mode="replay").invoke(RouteDecision, MESSAGES)


def test_stored_value_is_json_model_dump(fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    mem = MemoryCacheStore()
    llm = CachedStructuredLLM(fake_llm, mem, mode="rw")
    llm.invoke(RouteDecision, MESSAGES)
    assert mem.get("llm", llm.key_for(RouteDecision, MESSAGES)) == RouteDecision.model_validate(
        ROUTE
    ).model_dump(mode="json")


def test_invalid_mode_and_missing_store_are_rejected(fake_llm):
    with pytest.raises(ValueError):
        CachedStructuredLLM(fake_llm, MemoryCacheStore(), mode="write")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CachedStructuredLLM(fake_llm, None, mode="rw")
    assert CachedStructuredLLM(fake_llm, None, mode="off").mode == "off"


# --------------------------------------------------------------------------------------
# CachedEmbedder
# --------------------------------------------------------------------------------------
class CountingEmbedder:
    def __init__(self, model: str = "embed-test") -> None:
        self.model = model
        self.batches: list[list[str]] = []

    def embed(self, texts):
        batch = list(texts)
        self.batches.append(batch)
        return [[float(len(t)), float(sum(map(ord, t)) % 97) / 7.0] for t in batch]


def test_embedder_only_sends_missing_texts_and_keeps_order(store):
    inner = CountingEmbedder()
    emb = CachedEmbedder(inner, store, mode="rw")
    assert emb.model == "embed-test"

    first = emb.embed(["무릎 통증", "허리 통증"])
    second = emb.embed(["허리 통증", "두통", "무릎 통증", "두통"])

    assert inner.batches == [["무릎 통증", "허리 통증"], ["두통"]]
    reference = CountingEmbedder().embed(["허리 통증", "두통", "무릎 통증", "두통"])
    assert second == reference
    assert first == reference[2:3] + reference[0:1]
    assert (emb.hits, emb.misses) == (2, 3)


def test_embedder_key_includes_model(store):
    CachedEmbedder(CountingEmbedder("model-a"), store, mode="rw").embed(["두통"])
    inner_b = CountingEmbedder("model-b")
    CachedEmbedder(inner_b, store, mode="rw").embed(["두통"])
    assert inner_b.batches == [["두통"]]


def test_embedder_replay_miss_raises_and_hits_need_no_inner(store):
    CachedEmbedder(CountingEmbedder(), store, mode="rw").embed(["어지럼"])
    inner = CountingEmbedder()
    replay = CachedEmbedder(inner, store, mode="replay")
    assert replay.embed(["어지럼"]) == CountingEmbedder().embed(["어지럼"])
    with pytest.raises(CacheMiss):
        replay.embed(["어지럼", "속쓰림"])
    assert inner.batches == []


def test_embedder_off_mode_delegates(store):
    inner = CountingEmbedder()
    emb = CachedEmbedder(inner, store, mode="off")
    emb.embed(["a"])
    emb.embed(["a"])
    assert inner.batches == [["a"], ["a"]]
    assert store.count() == 0


def test_embedder_wrong_vector_count_is_an_error(store):
    class Broken(CountingEmbedder):
        def embed(self, texts):
            return []

    with pytest.raises(LLMResponseError):
        CachedEmbedder(Broken(), store, mode="rw").embed(["a"])
    assert store.count() == 0


# --------------------------------------------------------------------------------------
# cached_call
# --------------------------------------------------------------------------------------
def test_cached_call_rw_replay_off(store):
    calls: list[int] = []

    def fn():
        calls.append(1)
        return {"answer": "월요일 휴진", "results": [{"url": "https://barunjoint.kr/"}]}

    payload = {"query": "휴진일", "include_domains": ["barunjoint.kr"], "max_results": 3}
    stats = CacheStats()
    a = cached_call(store, "tavily", payload, fn, mode="rw", stats=stats)
    b = cached_call(store, "tavily", dict(reversed(list(payload.items()))), fn, mode="rw", stats=stats)
    assert a == b and len(calls) == 1
    assert stats.as_dict() == {"hits": 1, "misses": 1, "hit_rate": 0.5}

    assert cached_call(store, "tavily", payload, fn, mode="replay") == a
    with pytest.raises(CacheMiss):
        cached_call(store, "tavily", {**payload, "max_results": 5}, fn, mode="replay")
    with pytest.raises(CacheMiss):
        cached_call(store, "other-namespace", payload, fn, mode="replay")
    assert len(calls) == 1

    cached_call(store, "tavily", payload, fn, mode="off")
    assert len(calls) == 2


def test_cached_call_caches_none_results(store):
    calls: list[int] = []

    def fn():
        calls.append(1)

    assert cached_call(store, "ns", {"q": 1}, fn, mode="rw") is None
    assert cached_call(store, "ns", {"q": 1}, fn, mode="rw") is None
    assert len(calls) == 1


def test_cached_call_does_not_store_failures(store):
    def boom():
        raise RuntimeError("upstream down")

    with pytest.raises(RuntimeError):
        cached_call(store, "ns", {"q": 1}, boom, mode="rw")
    assert store.count() == 0


def test_cached_call_needs_a_store_unless_off():
    with pytest.raises(ValueError):
        cached_call(None, "ns", {}, lambda: 1, mode="rw")
    assert cached_call(None, "ns", {}, lambda: 1, mode="off") == 1


# --------------------------------------------------------------------------------------
# Review additions
# --------------------------------------------------------------------------------------
class BrokenStore:
    """A store whose disk is gone: every read and write fails."""

    def get(self, namespace, key, default=None):
        raise sqlite3.OperationalError("database is locked")

    def put(self, namespace, key, value):
        raise sqlite3.OperationalError("disk I/O error")


def test_broken_store_never_fails_the_request(fake_llm, caplog):
    fake_llm.on(RouteDecision, ROUTE)
    with caplog.at_level("WARNING", logger="main.infra.cache"):
        llm = CachedStructuredLLM(fake_llm, BrokenStore(), mode="rw")
        assert llm.invoke(RouteDecision, MESSAGES).intent == "reservation"  # paid answer is returned
        emb = CachedEmbedder(CountingEmbedder(), BrokenStore(), mode="rw")
        assert len(emb.embed(["두통", "두통"])) == 2
        assert cached_call(BrokenStore(), "tavily", {"q": 1}, lambda: {"a": 1}, mode="rw") == {"a": 1}
    assert (llm.hits, llm.misses) == (0, 1)
    assert any("cache_write_failed" in r.getMessage() for r in caplog.records)
    assert any("cache_read_failed" in r.getMessage() for r in caplog.records)
    # replay cannot answer without a readable store: an honest CacheMiss (callers degrade on LLMUnavailable)
    with pytest.raises(CacheMiss):
        CachedStructuredLLM(fake_llm, BrokenStore(), mode="replay").invoke(RouteDecision, MESSAGES)


def test_cached_call_returns_the_same_structure_on_miss_and_hit(store):
    def fn():
        return {"pair": (1, 2), 3: "int key"}

    miss = cached_call(store, "ns", {"q": "x"}, fn, mode="rw")
    hit = cached_call(store, "ns", {"q": "x"}, fn, mode="rw")
    assert miss == hit == {"pair": [1, 2], "3": "int key"}


def test_store_instances_on_one_new_file_write_concurrently(tmp_path):
    # One connection per worker (as separate processes would have) racing to create the same new file:
    # the WAL switch ignores the busy timeout, so this failed with "database is locked" before the retry.
    path = tmp_path / "shared.sqlite3"
    stores = [SqliteCacheStore(path) for _ in range(4)]
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(30):
                stores[n].put("ns", f"{n}-{i}", i)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert {s.count("ns") for s in stores} == {4 * 30}
    for s in stores:
        s.close()


def test_concurrent_invocations_keep_consistent_counters(fake_llm):
    fake_llm.on(RouteDecision, ROUTE)
    llm = CachedStructuredLLM(fake_llm, MemoryCacheStore(), mode="rw")
    threads = [
        threading.Thread(target=lambda: [llm.invoke(RouteDecision, MESSAGES) for _ in range(10)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert llm.hits + llm.misses == 40
    assert llm.misses == len(fake_llm.calls) >= 1  # every miss (and only a miss) reached the model

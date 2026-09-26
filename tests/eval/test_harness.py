"""Backends per mode: pinned settings, replay never reaches a client, quantised embeddings, single flight."""

from __future__ import annotations

import threading
import time

import pytest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from dev.eval.harness import (
    PINNED_SETTINGS,
    Backends,
    QuantizingEmbedder,
    build_context,
    eval_settings,
    make_backends,
)
from dev.eval.store import JsonlCacheStore
from main.config import Settings
from main.infra.cache import CacheMiss
from main.llm.port import LLMUnavailable
from main.nlu.schemas import HospitalAnswer, RouteDecision


def test_settings_are_pinned_and_ignore_the_environment(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "some-other-model")
    monkeypatch.setenv("DATA_BACKEND", "supabase")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-read")
    s = eval_settings("replay")
    assert s.chat_model == PINNED_SETTINGS["chat_model"] == "gpt-4.1-mini"
    assert s.embed_model == "text-embedding-3-small"
    assert s.resolved_data_backend == "memory"
    assert s.openai_api_key is None and not s.llm_enabled
    assert s.tavily_api_key is None and s.llm_cache_mode == "off"


def test_settings_ignore_unrelated_malformed_variables(monkeypatch):
    """pydantic-settings used to parse every variable: one malformed unrelated value crashed every
    mode with exit 1 (read by --check as a regression)."""
    monkeypatch.setenv("CORS_ORIGINS", "http://x")  # not a JSON list
    monkeypatch.setenv("LLM_TIMEOUT_S", "abc")
    s = eval_settings("replay")
    assert s.llm_timeout_s == Settings.model_fields["llm_timeout_s"].default
    assert s.cors_origins == Settings.model_fields["cors_origins"].default_factory()


def test_live_with_a_malformed_environment_is_a_setup_error_that_hides_values(monkeypatch):
    import dev.eval.harness as harness

    monkeypatch.setenv("LLM_TIMEOUT_S", "abc-SECRETISH")
    monkeypatch.setattr(harness, "get_settings", lambda: Settings())  # environment only, no .env
    with pytest.raises(LLMUnavailable) as exc:
        eval_settings("live")
    assert "llm_timeout_s" in str(exc.value) and "SECRETISH" not in str(exc.value)


def test_rules_mode_has_no_llm_and_one_variant(tmp_path):
    ctx = build_context("rules", cache_dir=tmp_path)
    assert ctx.variants == ("rules",)
    assert ctx.store is None
    b = ctx.backends("rules")
    assert b.llm is None and b.embedder is None and b.stats() == {}
    assert ctx.deps(b).degraded
    assert ctx.clock.now().isoformat() == "2025-09-30T10:00:00+09:00"


def test_replay_miss_is_counted_and_never_calls_a_client(tmp_path, fake_inner_llm, fake_inner_embedder):
    store = JsonlCacheStore(tmp_path)
    b = make_backends(
        "replay",
        "llm",
        settings=eval_settings("replay"),
        store=store,
        inner_llm=fake_inner_llm,
        inner_embedder=fake_inner_embedder,
    )
    with pytest.raises(CacheMiss):
        b.llm.invoke(RouteDecision, [HumanMessage(content="예약할래요")], role="router")  # type: ignore[union-attr]
    with pytest.raises(CacheMiss):
        b.embedder.embed(["무릎 통증"])  # type: ignore[union-attr]
    assert fake_inner_llm.calls == 0
    assert b.stats()["llm"] == {"hits": 0, "misses": 1}
    assert b.stats()["embed"] == {"hits": 0, "misses": 1}
    assert b.misses == 2


def test_replay_uses_the_live_clients_describe_by_default(tmp_path):
    """Keys recorded by OpenAIStructuredLLM must be found by replay without an API key."""
    from main.llm.openai_llm import OpenAIStructuredLLM

    settings = eval_settings("replay")
    b = make_backends("replay", "llm", settings=settings, store=JsonlCacheStore(tmp_path))
    live = OpenAIStructuredLLM(settings.model_copy(update={"openai_api_key": SecretStr("sk-test")}))
    assert b.llm.describe("router") == live.describe("router")  # type: ignore[union-attr]
    assert b.llm.describe("chat")["model"] == "gpt-4.1-mini"  # type: ignore[union-attr]


def test_live_records_then_replay_hits(tmp_path, fake_inner_llm, fake_inner_embedder):
    settings = eval_settings("replay")
    store = JsonlCacheStore(tmp_path)
    live = make_backends(
        "live",
        "llm",
        settings=settings,
        store=store,
        inner_llm=fake_inner_llm,
        inner_embedder=fake_inner_embedder,
    )
    msgs = [HumanMessage(content="진료시간 알려주세요")]
    answer = live.llm.invoke(HospitalAnswer, msgs)  # type: ignore[union-attr]
    vec = live.embedder.embed(["허리 통증"])  # type: ignore[union-attr]
    store.flush()
    replay = make_backends(
        "replay",
        "llm",
        settings=settings,
        store=JsonlCacheStore(tmp_path),
        inner_llm=fake_inner_llm,
        inner_embedder=fake_inner_embedder,
    )
    assert replay.llm.invoke(HospitalAnswer, msgs) == answer  # type: ignore[union-attr]
    assert replay.embedder.embed(["허리 통증"]) == vec  # type: ignore[union-attr]
    assert replay.misses == 0 and fake_inner_llm.calls == 1


def test_quantizing_embedder_rounds_and_counts_errors():
    from dev.eval.harness import ErrorCounter

    class Inner:
        model = "m"

        def embed(self, texts):
            if texts == ["boom"]:
                raise RuntimeError("down")
            return [[0.123456789, -0.5]]

    errors = ErrorCounter()
    q = QuantizingEmbedder(Inner(), errors)
    assert q.model == "m"
    assert q.embed(["x"]) == [[0.123457, -0.5]]
    with pytest.raises(RuntimeError):
        q.embed(["boom"])
    assert errors.count == 1 and errors.kinds == {"RuntimeError": 1}


def test_single_flight_records_one_answer_per_key_under_concurrency(tmp_path):
    """Two workers asking the same question must both get the one recorded answer."""

    class SlowCounting:
        def __init__(self):
            self.calls = 0
            self._lock = threading.Lock()

        def describe(self, role="chat"):
            return {"model": "slow"}

        def invoke(self, schema, messages, *, role="chat"):
            with self._lock:
                self.calls += 1
                n = self.calls
            time.sleep(0.05)
            return schema.model_validate({"answer": f"answer-{n}", "grounded": True})

    inner = SlowCounting()
    b = make_backends(
        "live",
        "llm",
        settings=eval_settings("replay"),
        store=JsonlCacheStore(tmp_path),
        inner_llm=inner,
        inner_embedder=type("E", (), {"model": "e", "embed": lambda self, t: [[0.0]]})(),
    )
    results: list[str] = []

    def ask():
        results.append(b.llm.invoke(HospitalAnswer, [HumanMessage(content="같은 질문")]).answer)  # type: ignore[union-attr]

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inner.calls == 1
    assert results == ["answer-1"] * 6


class _SlowEmbedder:
    model = "slow-embed"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def embed(self, texts):
        with self._lock:
            self.calls += 1
            n = self.calls
        time.sleep(0.05)
        return [[float(n)] for _ in texts]


def test_single_flight_is_shared_by_every_backend_of_a_context(tmp_path):
    """The dialogs stage builds one backend per dialog and runs dialogs in parallel; dialogs that
    open with the same message must still get (and record) one answer per key."""

    class SlowCounting:
        def __init__(self):
            self.calls = 0
            self._lock = threading.Lock()

        def describe(self, role="chat"):
            return {"model": "slow"}

        def invoke(self, schema, messages, *, role="chat"):
            with self._lock:
                self.calls += 1
                n = self.calls
            time.sleep(0.05)
            return schema.model_validate({"answer": f"answer-{n}", "grounded": True})

    inner, emb = SlowCounting(), _SlowEmbedder()
    ctx = build_context(
        "live", store=JsonlCacheStore(tmp_path), inner_llm=inner, inner_embedder=emb, workers=6
    )
    backends = [ctx.backends("llm") for _ in range(6)]  # one per "dialog"

    def dialog(b):
        answer = b.llm.invoke(HospitalAnswer, [HumanMessage(content="예약하고 싶어요")]).answer
        return answer, b.embedder.embed(["무릎 통증"])[0][0]

    results = ctx.map(dialog, backends)
    assert inner.calls == 1 and emb.calls == 1
    assert results == [("answer-1", 1.0)] * 6


def test_context_map_keeps_order_with_workers():
    ctx = build_context("rules", workers=4)
    assert ctx.map(lambda x: x * 2, range(20)) == [x * 2 for x in range(20)]
    assert ctx.rows(list(range(10))) == list(range(10))
    assert build_context("rules", limit=3).rows(list(range(10))) == [0, 1, 2]


def test_backends_stats_empty_for_rules():
    assert Backends().stats() == {} and Backends().misses == 0

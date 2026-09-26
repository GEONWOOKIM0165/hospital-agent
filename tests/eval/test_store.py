"""JsonlCacheStore: SqliteCacheStore-compatible get/put, sorted & stable files, crash-safe journal."""

from __future__ import annotations

import json
import threading

import pytest

from dev.eval.store import JsonlCacheStore
from main.infra.cache import CachedStructuredLLM, CacheMiss
from main.nlu.schemas import HospitalAnswer


def test_get_put_roundtrip_and_default(tmp_path):
    store = JsonlCacheStore(tmp_path)
    missing = object()
    assert store.get("llm", "k", missing) is missing
    store.put("llm", "k", {"b": 1, "a": [1, 2]})
    store.put("llm", "none", None)
    assert store.get("llm", "k") == {"a": [1, 2], "b": 1}
    assert store.get("llm", "none", missing) is None  # a stored None is not a miss
    assert store.count() == 2 and store.count("llm") == 2 and store.count("embed") == 0


def test_get_returns_a_fresh_copy(tmp_path):
    store = JsonlCacheStore(tmp_path)
    store.put("llm", "k", {"a": [1]})
    store.get("llm", "k")["a"].append(2)
    assert store.get("llm", "k") == {"a": [1]}


def test_flush_writes_sorted_unique_lines_one_file_per_namespace(tmp_path):
    store = JsonlCacheStore(tmp_path)
    store.put("llm", "b", {"x": 1})
    store.put("llm", "a", {"x": 2})
    store.put("llm", "b", {"x": 3})  # overwrite -> journal has a duplicate until flush
    store.put("embed", "z", [0.1, 0.2])
    raw = (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw) == 3  # appended immediately (crash-safe)
    store.flush()
    lines = (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines == ['{"key":"a","value":{"x":2}}', '{"key":"b","value":{"x":3}}']
    assert (tmp_path / "embed.jsonl").read_text(encoding="utf-8") == '{"key":"z","value":[0.1,0.2]}\n'
    assert b"\r\n" not in (tmp_path / "llm.jsonl").read_bytes()


def test_reload_and_rerun_without_new_entries_is_byte_identical(tmp_path):
    first = JsonlCacheStore(tmp_path)
    first.put("llm", "k2", {"한글": "값"})
    first.put("llm", "k1", {"v": 1})
    first.flush()
    before = (tmp_path / "llm.jsonl").read_bytes()

    again = JsonlCacheStore(tmp_path)
    assert again.get("llm", "k2") == {"한글": "값"}
    again.put("llm", "k1", {"v": 1})  # identical value: not dirty, nothing appended
    assert again.flush() == []
    assert (tmp_path / "llm.jsonl").read_bytes() == before
    assert "한글" in before.decode("utf-8")  # ensure_ascii=False keeps the diff readable


def test_unflushed_journal_is_recovered_and_compacted(tmp_path):
    crashed = JsonlCacheStore(tmp_path)
    crashed.put("llm", "b", 1)
    crashed.put("llm", "a", 2)
    crashed.put("llm", "b", 3)  # process "dies" here without flush()
    recovered = JsonlCacheStore(tmp_path)
    assert recovered.get("llm", "b") == 3  # the last journal line wins
    assert recovered.flush()  # duplicates found on load -> rewritten
    assert (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines() == [
        '{"key":"a","value":2}',
        '{"key":"b","value":3}',
    ]


def test_unsorted_journal_without_duplicates_is_rewritten_on_the_next_flush(tmp_path):
    crashed = JsonlCacheStore(tmp_path)
    crashed.put("llm", "b", 1)
    crashed.put("llm", "a", 2)  # dies before flush(): unsorted, but no duplicate key
    recovered = JsonlCacheStore(tmp_path)
    assert recovered.get("llm", "a") == 2
    assert recovered.flush() == [tmp_path / "llm.jsonl"]  # a later run leaves a sorted file
    assert (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines() == [
        '{"key":"a","value":2}',
        '{"key":"b","value":1}',
    ]
    assert JsonlCacheStore(tmp_path).flush() == []  # sorted now: nothing to rewrite


def test_malformed_line_is_reported_with_its_location(tmp_path):
    (tmp_path / "llm.jsonl").write_text('{"key":"a","value":1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="llm.jsonl:2"):
        JsonlCacheStore(tmp_path).get("llm", "a")


def test_invalid_namespace_rejected(tmp_path):
    with pytest.raises(ValueError):
        JsonlCacheStore(tmp_path).put("../evil", "k", 1)


def test_concurrent_puts_are_all_kept(tmp_path):
    store = JsonlCacheStore(tmp_path)

    def work(i: int) -> None:
        for j in range(25):
            store.put("llm", f"{i}-{j}", {"i": i, "j": j})

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    store.flush()
    lines = (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    assert [json.loads(x)["key"] for x in lines] == sorted(f"{i}-{j}" for i in range(8) for j in range(25))


def test_plugs_into_cached_structured_llm(tmp_path, fake_llm):
    fake_llm.on(HospitalAnswer, {"answer": "월요일은 휴진이에요.", "grounded": True})
    store = JsonlCacheStore(tmp_path)
    rw = CachedStructuredLLM(fake_llm, store, mode="rw")
    from langchain_core.messages import HumanMessage

    msgs = [HumanMessage(content="월요일 진료해요?")]
    assert rw.invoke(HospitalAnswer, msgs).grounded is True
    store.flush()
    replay = CachedStructuredLLM(fake_llm, JsonlCacheStore(tmp_path), mode="replay")
    assert replay.invoke(HospitalAnswer, msgs).answer == "월요일은 휴진이에요."
    assert replay.stats()["hits"] == 1
    with pytest.raises(CacheMiss):
        replay.invoke(HospitalAnswer, [HumanMessage(content="다른 질문")])
    assert len(fake_llm.calls) == 1  # replay never reached the inner client


def test_prune_unused_keeps_only_what_this_process_touched(tmp_path):
    old = JsonlCacheStore(tmp_path)
    for k in ("a", "b", "c"):
        old.put("llm", k, k)
    old.flush()
    fresh = JsonlCacheStore(tmp_path)
    assert fresh.get("llm", "a") == "a"  # read (hit)
    fresh.put("llm", "d", "d")  # new entry
    assert fresh.get("llm", "zzz") is None  # a miss marks nothing
    assert fresh.unused() == {"llm": 2}
    assert fresh.prune_unused() == {"llm": 2}
    fresh.flush()
    keys = [json.loads(x)["key"] for x in (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert keys == ["a", "d"]

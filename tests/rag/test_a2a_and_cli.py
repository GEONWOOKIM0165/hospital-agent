"""Flask wrapper endpoints and the CLIs (v1: every CLI failed at import)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from main.config import REPO_ROOT
from rag_doctor_agent import ingest, manager_cli, run_sample
from rag_doctor_agent.a2a_wrapper import RAGDoctorA2AWrapper, create_app
from rag_doctor_agent.main.agent.embeddings import HashingEmbedder
from rag_doctor_agent.main.agent.retriever import load_index
from rag_doctor_agent.main.agent.rules import load_rules
from tests.rag.conftest import FIXTURES, SAMPLE_DOCTORS

REQUEST = {
    "action": "recommend_doctor",
    "data": {"patient_name": "김환자", "phone_num": "010-1234-5678", "patient_gender": "여", "symptoms": ["무릎이 아파요"]},
}


@pytest.fixture
def client(agent):
    return create_app(lambda: agent, token="").test_client()


# --- Flask wrapper -------------------------------------------------------------------------------------
def test_agent_card_is_static_and_honest(client):
    first = client.get("/.well-known/agent.json")
    assert first.status_code == 200
    card = first.get_json()
    assert card["endpoints"] == {"process": "/a2a/process", "status": "/a2a/status"}
    assert card["auth"] == {"type": "none"}
    assert "created_at" not in card and "example" not in json.dumps(card)
    assert client.get("/.well-known/agent.json").get_json() == card


def test_status_reports_index(client):
    body = client.get("/a2a/status").get_json()
    assert body["status"] == "ok" and body["doctors_indexed"] == 17 and body["llm_enabled"] is False


def test_process_returns_grounded_result_without_echoing_pii(client):
    resp = client.post("/a2a/process", json=REQUEST, headers={"A2A-Request-ID": "req-1"})
    assert resp.status_code == 200
    raw = resp.get_data(as_text=True)
    assert "010-1234-5678" not in raw and "김환자" not in raw
    body = resp.get_json()
    assert "input_data" not in body
    out = body["output_data"]
    assert not {"patient_name", "phone_num", "patient_gender"} & set(out)
    assert out["dept"] == "정형외과" and out["top_k_suggestions"][0]["doctor_id"] == 101
    assert body["a2a_metadata"]["request_id"] == "req-1"


def test_identifiers_typed_into_symptoms_are_not_echoed(client):
    request = {"action": "recommend_doctor", "data": {
        "patient_name": "김환자", "symptoms": ["김환자 010-9876-5432 무릎이 아파요"], "other_info": ["kim@example.com"],
    }}
    resp = client.post("/a2a/process", json=request)
    assert resp.status_code == 200
    raw = resp.get_data(as_text=True)
    for secret in ("010-9876-5432", "김환자", "kim@example.com"):
        assert secret not in raw
    out = resp.get_json()["output_data"]
    assert out["dept"] == "정형외과" and "무릎이 아파요" in out["symptoms"][0]


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"data": "not json", "content_type": "text/plain"}, 415),
        ({"json": {}}, 400),
        ({"json": {"action": "delete_everything", "data": {}}}, 400),
        ({"json": {"action": "recommend_doctor", "data": ["무릎"]}}, 400),
        ({"json": {"action": "recommend_doctor", "data": {"patient_name": "김환자"}}}, 400),
        ({"json": {"action": "recommend_doctor", "data": {"symptoms": 42}}}, 400),
    ],
)
def test_process_rejects_bad_requests(client, kwargs, status):
    resp = client.post("/a2a/process", **kwargs)
    assert resp.status_code == status
    assert resp.get_json()["success"] is False


def test_internal_errors_do_not_leak_details(agent, monkeypatch):
    def boom(_data):
        raise RuntimeError("secret-internal-detail")

    monkeypatch.setattr(agent, "run_json", boom)
    resp = create_app(lambda: agent, token="").test_client().post("/a2a/process", json=REQUEST)
    assert resp.status_code == 500
    assert "secret-internal-detail" not in resp.get_data(as_text=True)


def test_status_is_503_when_the_agent_cannot_start():
    def factory():
        raise RuntimeError("no roster")

    assert create_app(factory, token="").test_client().get("/a2a/status").status_code == 503


def test_bearer_token_is_enforced(agent):
    client = create_app(lambda: agent, token="s3cret").test_client()
    assert client.get("/.well-known/agent.json").get_json()["auth"] == {"type": "bearer"}
    assert client.post("/a2a/process", json=REQUEST).status_code == 401
    assert client.post("/a2a/process", json=REQUEST, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/a2a/process", json=REQUEST, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_request_id_header_is_sanitised(client):
    resp = client.post("/a2a/process", json=REQUEST, headers={"A2A-Request-ID": "<script>alert(1)</script>"})
    assert resp.get_json()["a2a_metadata"]["request_id"] == "unknown"


# --- CLIs ---------------------------------------------------------------------------------------------
def test_run_sample_cli(no_openai_env, capsys, tmp_path):
    out_file = tmp_path / "result.json"
    assert run_sample.main([str(FIXTURES / "sample_knee_pain.json"), "--rules-only", "--out", str(out_file)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out_file.read_text(encoding="utf-8"))
    assert printed["dept"] == "정형외과" and printed["method"] == "rules"
    assert "phone_num" not in printed and "patient_name" not in printed


def test_manager_cli(rules_file, capsys):
    assert manager_cli.main(["홍길동", "선생님", "예약", "재개", "--rules", str(rules_file)]) == 0
    assert json.loads(capsys.readouterr().out)["doctor_availability"] == {"홍길동": True}
    assert load_rules(rules_file).doctor_availability["홍길동"] is True
    assert manager_cli.main(["설정 초기화", "--rules", str(rules_file)]) == 1  # needs --yes
    assert manager_cli.main(["설정 초기화", "--rules", str(rules_file), "--yes"]) == 0


def test_ingest_cli_builds_a_reusable_index(no_openai_env, capsys, tmp_path):
    out_dir = tmp_path / "index"
    assert ingest.main(["--doctors", str(SAMPLE_DOCTORS), "--out", str(out_dir), "--embedder", "hashing"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["doctors"] == 17 and summary["embed_model"] == HashingEmbedder().model
    meta = json.loads((out_dir / "index_meta.json").read_text(encoding="utf-8"))
    assert meta["corpus_hash"] == summary["corpus_hash"]
    index = load_index(out_dir, embedder=HashingEmbedder())
    assert len(index.cards) == 17 and index.vectors is not None


def test_run_sample_works_when_executed_as_a_file(tmp_path):
    # The root-discovery shim must make `rag_doctor_agent` importable and must not let
    # rag_doctor_agent/main shadow the application's `main` package.
    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "RAG_DATA_DIR", "PYTHONPATH"}}
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rag_doctor_agent" / "run_sample.py"), "--rules-only",
         str(FIXTURES / "sample_headache.json")],
        cwd=tmp_path, env=env, capture_output=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert json.loads(proc.stdout.decode("utf-8"))["dept"] == "신경과"


def test_ingest_default_location_is_where_the_agent_looks(no_openai_env, monkeypatch, capsys, tmp_path):
    from rag_doctor_agent.main.agent import graph

    index_dir = tmp_path / "rag_index"
    monkeypatch.setattr(ingest, "default_index_dir", lambda: index_dir)
    monkeypatch.setattr(graph, "default_index_dir", lambda: index_dir)
    assert ingest.main(["--embedder", "hashing"]) == 0
    assert json.loads(capsys.readouterr().out)["out"] == str(index_dir)

    class Counting(HashingEmbedder):
        calls = 0

        def embed(self, texts):
            type(self).calls += len(texts)
            return super().embed(texts)

    monkeypatch.setattr(graph, "default_embedder_from_env", Counting)
    agent = graph.build_default_agent(use_llm=False, use_embeddings=True)
    assert agent.index.vectors is not None and Counting.calls == 0  # persisted vectors reused


def test_v1_in_process_wrapper_is_kept_and_pii_safe(agent):
    # main/agents/agent3_rag.py does `from a2a_wrapper import rag_wrapper` and silently falls back
    # to its own keyword map when the name is missing.
    response = RAGDoctorA2AWrapper(lambda: agent).process_recommendation(REQUEST["data"])
    assert response["success"] is True and "input_data" not in response
    assert response["output_data"]["dept"] == "정형외과"
    assert "010-1234-5678" not in json.dumps(response, ensure_ascii=False)

    def broken():
        raise RuntimeError("secret-internal-detail")

    failed = RAGDoctorA2AWrapper(broken).process_recommendation(REQUEST["data"])
    assert failed["success"] is False and "secret-internal-detail" not in json.dumps(failed, ensure_ascii=False)


def test_v1_style_top_level_import_of_the_wrapper(tmp_path):
    # v1 appends <repo>/rag_doctor_agent to sys.path and imports `a2a_wrapper` as a top-level module.
    code = (
        "import sys; sys.path.append(sys.argv[1]); "
        "from a2a_wrapper import rag_wrapper; import main.config; print(rag_wrapper.name)"
    )
    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "RAG_DATA_DIR", "PYTHONPATH"}}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT / "rag_doctor_agent")],
        cwd=REPO_ROOT, env=env, capture_output=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout.decode("utf-8").strip() == "RAG Doctor Agent"

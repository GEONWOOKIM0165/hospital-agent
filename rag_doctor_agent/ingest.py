#!/usr/bin/env python3
"""Build and persist the doctor-card index (replaces v1's missing ``rag_doctor_agent.data.pipeline``).

    python -m rag_doctor_agent.ingest                          # sample hospital -> data/rag_index (read by the agent)
    python -m rag_doctor_agent.ingest --embedder hashing       # offline, deterministic vectors
    python -m rag_doctor_agent.ingest --doctors path/doctors.json --out path/index

Input records: ``.json`` (list, ``{"doctors": [...]}`` or v1 ``{"docs": [...]}``) or ``.jsonl``; English or
Korean column names (의료진명/진료과/직함/DocID). The output directory holds ``cards.jsonl``,
``vectors.npy`` (when an embedder is used) and ``index_meta.json`` (version, tokenizer, embedding
model, dimension, corpus hash), which the agent checks before reusing the vectors.
"""

from __future__ import annotations

if __package__ in (None, ""):  # executed as a file path: make the project root importable
    import sys
    from pathlib import Path

    _here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]  # avoid shadowing `main`
    sys.path.insert(0, str(_here.parent))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from rag_doctor_agent.main.agent.embeddings import EmbedderLike, HashingEmbedder  # noqa: E402
from rag_doctor_agent.main.agent.embeddings_openai import default_embedder_from_env  # noqa: E402
from rag_doctor_agent.main.agent.records import (  # noqa: E402
    DoctorRecord,
    coerce_records,
    default_index_dir,
    find_sample_doctors_file,
    load_records,
    load_records_dir,
)
from rag_doctor_agent.main.agent.retriever import DoctorIndex, save_index  # noqa: E402
from rag_doctor_agent.main.agent.rules import load_rules  # noqa: E402


def _collect(doctors: Path | None, data_dir: Path | None) -> list[DoctorRecord]:
    records: list[DoctorRecord] = []
    if doctors is not None:
        records.extend(load_records(doctors))
    if data_dir is not None and data_dir.is_dir():
        records.extend(load_records_dir(data_dir))
    return coerce_records(records)


def _embedder(kind: str) -> EmbedderLike | None:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "openai":
        embedder = default_embedder_from_env()
        if embedder is None:
            raise SystemExit("OPENAI_API_KEY 가 없어 OpenAI 임베딩을 사용할 수 없어요. --embedder hashing|none 을 쓰세요.")
        return embedder
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="의료진 카드 인덱스 생성")
    parser.add_argument("--doctors", type=Path, default=None, help="의료진 JSON/JSONL (기본: data/sample/doctors.json)")
    parser.add_argument("--data-dir", type=Path, default=None, help="추가 코퍼스 폴더 (기본: RAG_DATA_DIR)")
    parser.add_argument("--out", type=Path, default=None, help="인덱스 저장 폴더 (기본: <RAG_DATA_DIR>/index, 없으면 data/rag_index)")
    parser.add_argument("--embedder", choices=("auto", "openai", "hashing", "none"), default="auto")
    args = parser.parse_args(argv)

    env_dir = os.getenv("RAG_DATA_DIR", "").strip()
    data_dir = args.data_dir or (Path(env_dir) if env_dir else None)
    doctors = args.doctors
    if doctors is None and data_dir is None:
        doctors = find_sample_doctors_file()
    records = _collect(doctors, data_dir)
    if not records:
        raise SystemExit("의료진 레코드를 찾지 못했어요. --doctors 또는 --data-dir 를 확인해 주세요.")

    kind = args.embedder
    if kind == "auto":
        kind = "openai" if os.getenv("OPENAI_API_KEY", "").strip() else "none"
    rules = load_rules()
    index = DoctorIndex(records, embedder=_embedder(kind), ngram=rules.retrieval.ngram)
    # The same default the standalone agent reads from, so an ingest is actually reused.
    out = args.out or (data_dir / "index" if data_dir is not None else default_index_dir())
    save_index(index, out)
    summary = {
        "doctors": len(index.cards),
        "departments": index.departments,
        "embed_model": index.embedder.model if index.embedder is not None else None,
        "corpus_hash": index.corpus_hash,
        "out": str(out),
    }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=True)
    raise SystemExit(main())

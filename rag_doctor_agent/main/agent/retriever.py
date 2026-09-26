"""Doctor-card index: character n-gram BM25 + optional dense embeddings + symptom-rule prior, fused by RRF.

One card per doctor, built from the roster, so every hit is a real doctor id by construction
(v1 retrieved free-form chunks and let the LLM name doctors). The corpus is tiny, so the index is
built in memory once; ``save_index``/``load_index`` persist embeddings with an ``index_meta.json``
(version, tokenizer, embedding model, dimension, corpus hash) that is checked on load — a stale or
mismatched index is rebuilt instead of silently mixing vector spaces.

Scoring. Each channel produces a ranking and Reciprocal Rank Fusion adds ``w / (k + rank)``:
- ``bm25``: rank-bm25 over particle-stripped character bigrams. ``epsilon=0`` gives terms that
  occur in more than half of the cards zero weight, so a generic word like "통증" cannot pull in
  unrelated doctors on its own.
- ``dense``: cosine similarity to the query embedding (optional).
- ``dept``: doctors ranked by the department score of the symptom rules (ties share a rank).
Only doctors supported by ``bm25`` or ``dept`` are returned; ``dense`` re-ranks them but never admits
a doctor on embedding similarity alone (no lexical or rule evidence means no recommendation).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from .embeddings import EmbedderLike
from .records import DoctorRecord, corpus_hash, load_records
from .utils import char_ngrams, uniq

logger = logging.getLogger(__name__)

INDEX_VERSION = 2
_QUERY_CACHE_MAX = 512


@dataclass(frozen=True)
class DoctorCard:
    record: DoctorRecord

    @property
    def doc_id(self) -> int:
        return self.record.doc_id

    @property
    def evidence_id(self) -> str:
        return f"doctor:{self.record.doc_id}"

    @property
    def search_text(self) -> str:
        """What BM25 sees: specialties and profile. Name, title and department are metadata only
        (a department name such as "마취통증의학과" would otherwise match every "통증")."""
        return " ".join([*self.record.specialties, self.record.profile])

    @property
    def embed_text(self) -> str:
        r = self.record
        head = " ".join(x for x in (r.department, r.title or "") if x)
        return f"{head}: {', '.join(r.specialties)}. {r.profile}".strip()


class Hit(BaseModel):
    doc_id: int
    evidence_id: str
    score: float
    ranks: dict[str, int] = Field(default_factory=dict)


def _competition_ranks(scored: Sequence[tuple[int, float]]) -> dict[int, int]:
    """1-based ranks where equal scores share a rank ("1224"); input sorted by score desc."""
    ranks: dict[int, int] = {}
    prev: float | None = None
    rank = 0
    for position, (idx, score) in enumerate(scored, start=1):
        if prev is None or score != prev:
            rank = position
            prev = score
        ranks[idx] = rank
    return ranks


class DoctorIndex:
    def __init__(
        self,
        records: Sequence[DoctorRecord],
        *,
        embedder: EmbedderLike | None = None,
        ngram: int = 2,
        vectors: np.ndarray | None = None,
    ) -> None:
        self.records = list(records)
        self.cards = [DoctorCard(r) for r in self.records]
        self.ngram = ngram
        self.embedder = embedder
        self.corpus_hash = corpus_hash(self.records)
        self._by_id = {c.doc_id: c for c in self.cards}
        self._pos = {c.doc_id: i for i, c in enumerate(self.cards)}
        self._tokens = [char_ngrams(c.search_text, ngram) for c in self.cards]
        self._bm25 = BM25Okapi(self._tokens, epsilon=0.0) if any(self._tokens) else None
        self._lock = threading.Lock()
        self._query_vectors: dict[str, np.ndarray] = {}
        self._vectors: np.ndarray | None = None
        if embedder is not None and self.cards:
            raw = vectors if vectors is not None else np.asarray(embedder.embed([c.embed_text for c in self.cards]))
            self._vectors = _normalise_rows(np.asarray(raw, dtype=np.float32))

    # --- introspection ------------------------------------------------------------------------
    @property
    def departments(self) -> list[str]:
        return uniq(c.record.department for c in self.cards)

    @property
    def vectors(self) -> np.ndarray | None:
        return self._vectors

    def card(self, doc_id: int) -> DoctorCard | None:
        return self._by_id.get(doc_id)

    def idf(self, gram: str) -> float:
        return float(self._bm25.idf.get(gram, 0.0)) if self._bm25 is not None else 0.0

    def informative_grams(self, text: str) -> set[str]:
        """Grams of ``text`` that discriminate between cards (positive BM25 idf)."""
        return {g for g in char_ngrams(text, self.ngram) if self.idf(g) > 0}

    def card_grams(self, doc_id: int) -> set[str]:
        pos = self._pos.get(doc_id)
        return set(self._tokens[pos]) if pos is not None else set()

    # --- search -------------------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        dept_scores: Mapping[str, float] | None = None,
        rrf_k: int = 60,
        channel_weights: Mapping[str, float] | None = None,
        dense_pool: int = 10,
        errors: list[str] | None = None,
    ) -> list[Hit]:
        """Fused hits. If the query embedding fails (endpoint down), the dense channel is skipped
        and ``embedding_error:<Type>`` is appended to ``errors``: BM25 + rules still answer."""
        weights = {"bm25": 1.0, "dense": 1.0, "dept": 1.0, **(channel_weights or {})}
        channels: dict[str, dict[int, int]] = {}

        grams = sorted(set(char_ngrams(query, self.ngram)))
        if self._bm25 is not None and grams:
            scores = self._bm25.get_scores(grams)
            scored = sorted(
                ((i, float(s)) for i, s in enumerate(scores) if s > 0),
                key=lambda p: (-p[1], self.cards[p[0]].doc_id),
            )
            channels["bm25"] = _competition_ranks(scored)

        if dept_scores:
            scored = sorted(
                ((i, float(dept_scores.get(c.record.department, 0.0))) for i, c in enumerate(self.cards)),
                key=lambda p: (-p[1], self.cards[p[0]].doc_id),
            )
            channels["dept"] = _competition_ranks([p for p in scored if p[1] > 0])

        if self._vectors is not None and query.strip():
            try:
                sims = self._vectors @ self._query_vector(query)
            except Exception as exc:  # network/quota/shape: a missing re-ranker must not empty the result
                logger.warning("rag_query_embedding_failed error=%s", type(exc).__name__)
                if errors is not None:
                    errors.append(f"embedding_error:{type(exc).__name__}")
            else:
                scored = sorted(
                    ((i, float(s)) for i, s in enumerate(sims) if s > 0),
                    key=lambda p: (-p[1], self.cards[p[0]].doc_id),
                )[:dense_pool]
                channels["dense"] = _competition_ranks(scored)

        supported = set(channels.get("bm25", {})) | set(channels.get("dept", {}))
        hits = []
        for i in supported:
            ranks = {name: ranking[i] for name, ranking in channels.items() if i in ranking}
            fused = sum(weights.get(name, 1.0) / (rrf_k + rank) for name, rank in ranks.items())
            card = self.cards[i]
            hits.append(Hit(doc_id=card.doc_id, evidence_id=card.evidence_id, score=round(fused, 12), ranks=ranks))
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return hits

    def _query_vector(self, query: str) -> np.ndarray:
        with self._lock:
            cached = self._query_vectors.get(query)
        if cached is not None:
            return cached
        assert self.embedder is not None
        vec = _normalise_rows(np.asarray(self.embedder.embed([query]), dtype=np.float32))[0]
        with self._lock:
            if len(self._query_vectors) >= _QUERY_CACHE_MAX:
                self._query_vectors.clear()
            self._query_vectors[query] = vec
        return vec


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2-D matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


# --- persistence -------------------------------------------------------------------------------
def _meta(index: DoctorIndex) -> dict[str, object]:
    vectors = index.vectors
    return {
        "version": INDEX_VERSION,
        "tokenizer": f"char{index.ngram}-josa",
        "embed_model": index.embedder.model if index.embedder is not None else None,
        "dim": int(vectors.shape[1]) if vectors is not None else None,
        "corpus_hash": index.corpus_hash,
        "n_docs": len(index.cards),
    }


def save_index(index: DoctorIndex, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "cards.jsonl", "w", encoding="utf-8") as f:
        for record in index.records:
            f.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
    vec_path = directory / "vectors.npy"
    if index.vectors is not None:
        np.save(vec_path, index.vectors)
    elif vec_path.exists():
        vec_path.unlink()
    with open(directory / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(_meta(index), f, ensure_ascii=False, indent=2)
    return directory


def load_index(
    directory: Path,
    *,
    records: Sequence[DoctorRecord] | None = None,
    embedder: EmbedderLike | None = None,
    ngram: int = 2,
) -> DoctorIndex:
    """Reuse persisted embeddings when the metadata matches the current roster and embedder; otherwise rebuild."""
    cards_path = directory / "cards.jsonl"
    if records is None:
        if not cards_path.is_file():
            raise FileNotFoundError(f"no persisted index in {directory}")
        records = load_records(cards_path)
    reason = _stale_reason(directory, records, embedder, ngram)
    if reason is None and embedder is not None:
        vectors = np.load(directory / "vectors.npy")
        if vectors.shape[0] == len(records):
            return DoctorIndex(records, embedder=embedder, ngram=ngram, vectors=vectors)
        reason = "vector_count_mismatch"
    if reason is not None and embedder is not None:
        logger.warning("rag_index_rebuilt reason=%s", reason)
    return DoctorIndex(records, embedder=embedder, ngram=ngram)


def _stale_reason(
    directory: Path, records: Sequence[DoctorRecord], embedder: EmbedderLike | None, ngram: int
) -> str | None:
    meta_path = directory / "index_meta.json"
    if not meta_path.is_file():
        return "missing_meta"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("version") != INDEX_VERSION:
        return "version"
    if meta.get("tokenizer") != f"char{ngram}-josa":
        return "tokenizer"
    if meta.get("corpus_hash") != corpus_hash(records):
        return "corpus_hash"
    if embedder is not None:
        if meta.get("embed_model") != embedder.model:
            return "embed_model"
        if not (directory / "vectors.npy").is_file():
            return "missing_vectors"
    return None

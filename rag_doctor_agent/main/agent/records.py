"""Doctor records: the single roster every recommendation is grounded in.

A record can come from the application repository (``main.repository.models.Doctor``), from the
sample hospital file (``data/sample/doctors.json``) or from an external corpus directory
(``RAG_DATA_DIR``). Korean column names used by the hospital database and the v1 ``Doc`` JSONL
format (``{id, text, meta{의료진명, 진료과, 직함, DocID}}``) are accepted, so doctor ids match the
database by construction.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from .utils import clean_label, uniq

logger = logging.getLogger(__name__)

_ID_KEYS = ("doc_id", "doctor_id", "DocID", "DocID_응급실포함", "docid")
_NAME_KEYS = ("name", "doctor_name", "의료진명")
_DEPT_KEYS = ("department", "dept", "진료과")
_TITLE_KEYS = ("title", "직함")
_SPEC_KEYS = ("specialties", "전문분야", "전문 분야")
_PROFILE_KEYS = ("profile", "소개")
_AVAILABLE_KEYS = ("available", "is_available", "예약가능")


class DoctorRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    doc_id: int
    name: str
    department: str
    title: str | None = None
    specialties: tuple[str, ...] = ()
    profile: str = ""
    available: bool = True

    @classmethod
    def coerce(cls, obj: Any) -> DoctorRecord | None:
        """Build a record from a model, mapping or attribute object; ``None`` if id/name/department is missing."""
        if isinstance(obj, DoctorRecord):
            return obj
        if isinstance(obj, BaseModel):
            data: Mapping[str, Any] = obj.model_dump()
        elif isinstance(obj, Mapping):
            data = obj
        else:
            data = {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")}
        if isinstance(data.get("meta"), Mapping):  # v1 Doc format: {id, text, meta{...}}
            meta = dict(data["meta"])
            meta.setdefault("profile", data.get("text", ""))
            data = meta
        doc_id = _as_int(_first(data, _ID_KEYS))
        name = clean_label(_first(data, _NAME_KEYS))
        department = clean_label(_first(data, _DEPT_KEYS))
        if doc_id is None or not name or not department:
            return None
        title = clean_label(_first(data, _TITLE_KEYS)) or None
        return cls(
            doc_id=doc_id,
            name=name,
            department=department,
            title=title,
            specialties=tuple(_as_list(_first(data, _SPEC_KEYS))),
            profile=str(_first(data, _PROFILE_KEYS) or "").strip(),
            available=as_bool(_first(data, _AVAILABLE_KEYS), default=True),
        )


def _first(data: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: Iterable[Any] = value.replace("/", ",").split(",")
    elif isinstance(value, Iterable):
        items = value
    else:
        items = [value]
    return uniq(s for s in (str(i).strip() for i in items) if s)


def as_bool(value: Any, *, default: bool) -> bool:
    """``True``/``"Y"``/``"가능"`` … and ``False``/``"N"``/``"불가"`` … (the DB stores 예약가능여부 as Y/N)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"y", "yes", "true", "1", "가능"}:
        return True
    if text in {"n", "no", "false", "0", "불가"}:
        return False
    return default


def _merge(base: DoctorRecord, extra: DoctorRecord) -> DoctorRecord:
    """Union of specialties and profile text; unavailable if either source says so."""
    return base.model_copy(
        update={
            "specialties": tuple(uniq([*base.specialties, *extra.specialties])),
            "profile": " ".join(p for p in uniq([base.profile, extra.profile]) if p),
            "title": base.title or extra.title,
            "available": base.available and extra.available,
        }
    )


def coerce_records(items: Iterable[Any], *, merge: bool = False) -> list[DoctorRecord]:
    """Coerce many objects, dropping unusable ones.

    Duplicate ids: the first record wins, unless ``merge`` is set and the name matches too — a
    corpus split into several chunks per doctor (v1 ``Doc`` JSONL) then becomes one card with all
    of its text instead of silently keeping only the first chunk.
    """
    out: dict[int, DoctorRecord] = {}
    skipped = conflicts = 0
    for item in items:
        record = DoctorRecord.coerce(item)
        if record is None:
            skipped += 1
            continue
        existing = out.get(record.doc_id)
        if existing is None:
            out[record.doc_id] = record
        elif existing.name != record.name:
            conflicts += 1
        elif merge:
            out[record.doc_id] = _merge(existing, record)
    if skipped:
        logger.warning("doctor_records_skipped count=%d reason=missing_id_name_or_department", skipped)
    if conflicts:
        logger.warning("doctor_records_skipped count=%d reason=id_used_by_another_name", conflicts)
    return list(out.values())


def load_records(path: Path) -> list[DoctorRecord]:
    """Load one ``.json`` (list, ``{"doctors": [...]}`` or ``{"docs": [...]}``) or ``.jsonl`` file."""
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            items: list[Any] = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
            if isinstance(data, Mapping):
                items = list(data.get("doctors") or data.get("docs") or [])
            else:
                items = list(data)
    return coerce_records(items, merge=True)


def load_records_dir(directory: Path) -> list[DoctorRecord]:
    """All ``*.json``/``*.jsonl`` files directly in ``directory`` (the persisted ``index/`` is skipped)."""
    files = sorted(p for p in directory.glob("*.json*") if p.suffix in {".json", ".jsonl"} and p.is_file())
    records: list[DoctorRecord] = []
    for file in files:
        records.extend(load_records(file))
    return coerce_records(records, merge=True)


def enrich_records(roster: Sequence[DoctorRecord], extras: Sequence[DoctorRecord]) -> list[DoctorRecord]:
    """Add specialties/profile text from ``extras`` to roster doctors with the same id *and* name.

    Requiring both keys prevents a coincidental id collision (e.g. sample id 101 vs a real doctor
    101) from attaching another doctor's profile. Extras for unknown doctors are ignored: the roster
    stays authoritative.
    """
    by_key = {(e.doc_id, e.name): e for e in extras}
    out = []
    for record in roster:
        extra = by_key.get((record.doc_id, record.name))
        # availability stays the roster's (live DB) decision; extras only add text
        out.append(record if extra is None else _merge(record, extra.model_copy(update={"available": True})))
    return out


def corpus_hash(records: Sequence[DoctorRecord]) -> str:
    payload = [r.model_dump(mode="json") for r in sorted(records, key=lambda r: r.doc_id)]
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def find_sample_doctors_file(start: Path | None = None) -> Path | None:
    """Walk upwards from this package to the project's ``data/sample/doctors.json`` (script/standalone use)."""
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        path = candidate / "data" / "sample" / "doctors.json"
        if path.is_file():
            return path
    return None


def default_index_dir() -> Path:
    """Persisted-index location when ``RAG_DATA_DIR`` is unset — shared by ``ingest`` (writer) and the
    standalone agent (reader): ``<project>/data/rag_index`` (git-ignored like the rest of ``data/``),
    or ``rag_doctor_agent/data/index`` outside a project checkout."""
    sample = find_sample_doctors_file()
    if sample is not None:
        return sample.parent.parent / "rag_index"
    return Path(__file__).resolve().parent.parent.parent / "data" / "index"

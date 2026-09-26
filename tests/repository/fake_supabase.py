"""A small in-memory stand-in for the supabase-py / postgrest query builder (tests only).

It supports exactly the surface ``SupabaseRepository`` uses: ``table().select/insert/update``,
``eq/neq/gt/gte/lt/lte/in_/or_``, ``order``, ``limit``, ``range``, ``execute()`` with ``.data``,
plus ``rpc()``. Like PostgREST it is strict about column names (unknown column -> ``APIError``),
applies each request atomically (one lock, like a single SQL statement), and never returns rows in
a meaningful order unless asked to (seed rows are shuffled). Failures can be injected per
operation to exercise the compensation paths.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from postgrest.exceptions import APIError

from main.repository.models import Doctor, Patient, Slot

BASE_SCHEMA: dict[str, tuple[str, ...]] = {
    "의사": ("DocID", "의료진명", "진료과", "직함", "전문분야", "소개", "진료가능여부"),
    "가용일정": (
        "일정ID",
        "DocID_응급실포함",
        "예약가능여부",
        "진료년",
        "진료월",
        "진료일",
        "진료시",
        "진료분",
    ),
    "환자정보": ("환자ID", "이름", "전화번호", "성별", "생년월일", "이메일", "주소", "환자PWD"),
    "예약정보": (
        "예약ID",
        "환자ID",
        "환자명",
        "예약시간",
        "진료일자",
        "진료시간",
        "종료시간",
        "DocID",
        "예약구분",
        "예약상태",
        "예약일자",
        "수정일자",
    ),
}
RESERVATION_EXTRAS = ("일정ID", "증상")
PRIMARY_KEYS = {"의사": "DocID", "가용일정": "일정ID", "환자정보": "환자ID", "예약정보": "예약ID"}


@dataclass
class FakeResponse:
    data: Any
    count: int | None = None


@dataclass
class Failure:
    op: str
    table: str
    mode: str  # raise | apply_then_raise | empty
    times: int
    code: str
    when: Callable[[FakeQuery], bool] | None


@dataclass
class Call:
    op: str
    table: str
    columns: tuple[str, ...]
    filters: list[tuple[str, str, Any]]
    orders: list[tuple[str, bool]]
    range: tuple[int, int] | None
    limit: int | None
    payload: Any


def _api_error(code: str, message: str) -> APIError:
    return APIError({"message": message, "code": code, "hint": None, "details": None})


def _coerce(sample: Any, value: Any) -> Any:
    """PostgREST sends filter values as text; the database casts them to the column type."""
    if isinstance(sample, bool):
        return value if isinstance(value, bool) else str(value).lower() == "true"
    if isinstance(sample, int):
        return int(value)
    return str(value) if sample is not None else value


def _compare(op: str, cell: Any, value: Any) -> bool:
    if cell is None:
        return False
    v = _coerce(cell, value)
    return {
        "eq": cell == v,
        "neq": cell != v,
        "gt": cell > v,
        "gte": cell >= v,
        "lt": cell < v,
        "lte": cell <= v,
    }[op]


def _split_top_level(text: str) -> list[str]:
    parts, depth, current = [], 0, []
    for ch in text:
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        depth += ch == "("
        depth -= ch == ")"
        current.append(ch)
    parts.append("".join(current))
    return [p for p in parts if p]


def parse_logic(text: str, columns: set[str], combine: str = "or") -> Callable[[dict[str, Any]], bool]:
    """Parse a PostgREST logic tree such as ``a.gt.1,and(a.eq.1,b.gte.2)``."""
    preds: list[Callable[[dict[str, Any]], bool]] = []
    for item in _split_top_level(text):
        if item.startswith(("and(", "or(")) and item.endswith(")"):
            kind, inner = item.split("(", 1)
            preds.append(parse_logic(inner[:-1], columns, kind))
            continue
        col, op, value = item.split(".", 2)
        if col not in columns:
            raise _api_error("42703", f"column {col} does not exist")
        preds.append(lambda row, c=col, o=op, v=value: _compare(o, row.get(c), v))
    if combine == "and":
        return lambda row: all(p(row) for p in preds)
    return lambda row: any(p(row) for p in preds)


class FakeQuery:
    def __init__(self, client: FakeSupabaseClient, table: str) -> None:
        if table not in client.schema:
            raise _api_error("42P01", f"relation {table} does not exist")
        self.client, self.table = client, table
        self.op = "select"
        self.columns: tuple[str, ...] = ("*",)
        self.payload: Any = None
        self.filters: list[tuple[str, str, Any]] = []
        self._preds: list[Callable[[dict[str, Any]], bool]] = []
        self.orders: list[tuple[str, bool]] = []
        self._limit: int | None = None
        self._range: tuple[int, int] | None = None

    # --- verbs ---------------------------------------------------------------------------
    def select(self, *columns: str, **_: Any) -> FakeQuery:
        self.op, self.columns = "select", columns or ("*",)
        for c in self.columns:
            self._check(c)
        return self

    def insert(self, json: dict | list, **_: Any) -> FakeQuery:
        self.op, self.payload = "insert", json
        return self

    def update(self, json: dict, **_: Any) -> FakeQuery:
        self.op, self.payload = "update", json
        return self

    # --- filters -------------------------------------------------------------------------
    def _filter(self, op: str, column: str, value: Any) -> FakeQuery:
        self._check(column)
        self.filters.append((op, column, value))
        self._preds.append(lambda row: _compare(op, row.get(column), value))
        return self

    def eq(self, column: str, value: Any) -> FakeQuery:
        return self._filter("eq", column, value)

    def neq(self, column: str, value: Any) -> FakeQuery:
        return self._filter("neq", column, value)

    def gt(self, column: str, value: Any) -> FakeQuery:
        return self._filter("gt", column, value)

    def gte(self, column: str, value: Any) -> FakeQuery:
        return self._filter("gte", column, value)

    def lt(self, column: str, value: Any) -> FakeQuery:
        return self._filter("lt", column, value)

    def lte(self, column: str, value: Any) -> FakeQuery:
        return self._filter("lte", column, value)

    def in_(self, column: str, values: Iterable[Any]) -> FakeQuery:
        self._check(column)
        vals = list(values)
        self.filters.append(("in", column, vals))
        self._preds.append(lambda row: any(_compare("eq", row.get(column), v) for v in vals))
        return self

    def or_(self, filters: str, **_: Any) -> FakeQuery:
        self.filters.append(("or", "", filters))
        self._preds.append(parse_logic(filters, set(self.client.schema[self.table])))
        return self

    def order(self, column: str, *, desc: bool = False, **_: Any) -> FakeQuery:
        self._check(column)
        self.orders.append((column, desc))
        return self

    def limit(self, size: int, **_: Any) -> FakeQuery:
        self._limit = size
        return self

    def range(self, start: int, end: int, **_: Any) -> FakeQuery:
        self._range = (start, end)
        return self

    # --- execution -----------------------------------------------------------------------
    def execute(self) -> FakeResponse:
        return self.client._execute(self)

    def matches(self, row: dict[str, Any]) -> bool:
        return all(p(row) for p in self._preds)

    def _check(self, column: str) -> None:
        if column != "*" and column not in self.client.schema[self.table]:
            raise _api_error("42703", f"column {self.table}.{column} does not exist")


class FakeRpc:
    def __init__(self, client: FakeSupabaseClient, name: str, params: dict[str, Any]) -> None:
        self.client, self.name, self.params = client, name, params

    def execute(self) -> FakeResponse:
        handler = self.client.rpc_handlers.get(self.name)
        if handler is None:
            raise _api_error("PGRST202", f"function {self.name} not found")
        if self.client.latency:
            time.sleep(self.client.latency)
        with self.client.lock:
            self.client.calls.append(Call("rpc", self.name, (), [], [], None, None, self.params))
            return FakeResponse(data=handler(self.client, self.params))


@dataclass
class FakeSupabaseClient:
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    reservation_extras: bool = False
    unique_active_reservation: bool = True  # the reference schema's partial unique index (v1 DB: absent)
    unique_patient_identity: bool = True  # the reference unique index on 환자정보(이름, 전화번호)
    # Network round trip per request, spent OUTSIDE the lock: lets racing threads really interleave
    # (without it the GIL tends to run one whole booking before the next thread starts).
    latency: float = 0.0
    max_rows: int | None = None  # PostgREST "Max rows": caps every select response
    ignore_order: bool = False  # simulate a server whose ORDER BY cannot be trusted
    now: datetime | None = None  # database clock, used by the rpc handlers
    tz: str = "Asia/Seoul"

    def __post_init__(self) -> None:
        self.schema = {k: list(v) for k, v in BASE_SCHEMA.items()}
        if self.reservation_extras:
            self.schema["예약정보"] += list(RESERVATION_EXTRAS)
        for name in self.schema:
            self.tables.setdefault(name, [])
            self.tables[name] = [self._full_row(name, r) for r in self.tables[name]]
        self.lock = threading.RLock()
        self.calls: list[Call] = []
        self.failures: list[Failure] = []
        self.rpc_handlers: dict[str, Callable[[FakeSupabaseClient, dict[str, Any]], Any]] = {
            "book_slot": book_slot_rpc
        }

    # --- public surface ------------------------------------------------------------------
    def table(self, name: str) -> FakeQuery:
        return FakeQuery(self, name)

    def rpc(self, name: str, params: dict[str, Any] | None = None) -> FakeRpc:
        return FakeRpc(self, name, params or {})

    # --- test helpers --------------------------------------------------------------------
    def fail(
        self,
        op: str,
        table: str,
        *,
        mode: str = "raise",
        times: int = 1,
        code: str = "XX000",
        when: Callable[[FakeQuery], bool] | None = None,
    ) -> None:
        self.failures.append(Failure(op, table, mode, times, code, when))

    def rows(self, table: str) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.tables[table]]

    def calls_to(self, table: str, op: str | None = None) -> list[Call]:
        return [c for c in self.calls if c.table == table and (op is None or c.op == op)]

    # --- internals -----------------------------------------------------------------------
    def _full_row(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        unknown = set(row) - set(self.schema[table])
        if unknown:
            raise _api_error("PGRST204", f"column(s) {sorted(unknown)} of {table} not found")
        return {c: row.get(c) for c in self.schema[table]}

    def _take_failure(self, q: FakeQuery) -> Failure | None:
        for f in self.failures:
            if f.times > 0 and f.op == q.op and f.table == q.table and (f.when is None or f.when(q)):
                f.times -= 1
                return f
        return None

    def _execute(self, q: FakeQuery) -> FakeResponse:
        if self.latency:
            time.sleep(self.latency)
        with self.lock:
            self.calls.append(
                Call(q.op, q.table, q.columns, list(q.filters), list(q.orders), q._range, q._limit, q.payload)
            )
            failure = self._take_failure(q)
            if failure and failure.mode == "raise":
                # The raw message deliberately contains PII; the repository must not surface it.
                raise _api_error(failure.code, "failure for 홍길동 010-1234-5678")
            if failure and failure.mode == "empty":
                return FakeResponse(data=[])
            data = {"select": self._select, "insert": self._insert, "update": self._update}[q.op](q)
            if failure and failure.mode == "apply_then_raise":
                raise _api_error(failure.code, "connection reset after write")
            return FakeResponse(data=data)

    def _select(self, q: FakeQuery) -> list[dict[str, Any]]:
        rows = [dict(r) for r in self.tables[q.table] if q.matches(r)]
        for column, desc in reversed([] if self.ignore_order else q.orders):
            rows.sort(key=lambda r, c=column: (r[c] is None, r[c]), reverse=desc)
        if q._range is not None:
            rows = rows[q._range[0] : q._range[1] + 1]
        if q._limit is not None:
            rows = rows[: q._limit]
        if self.max_rows is not None:
            rows = rows[: self.max_rows]
        if q.columns != ("*",):
            rows = [{c: r[c] for c in q.columns} for r in rows]
        return rows

    def _insert(self, q: FakeQuery) -> list[dict[str, Any]]:
        items = q.payload if isinstance(q.payload, list) else [q.payload]
        pk = PRIMARY_KEYS[q.table]
        out = []
        for item in items:
            row = self._full_row(q.table, item)
            if row[pk] is None:
                row[pk] = max((r[pk] for r in self.tables[q.table]), default=0) + 1
            if any(r[pk] == row[pk] for r in self.tables[q.table]):
                raise _api_error("23505", f"duplicate key {pk}")
            self._check_unique(q.table, row)
            self.tables[q.table].append(row)
            out.append(dict(row))
        return out

    def _update(self, q: FakeQuery) -> list[dict[str, Any]]:
        self._full_row(q.table, q.payload)  # column check
        out = []
        for row in self.tables[q.table]:
            if q.matches(row):
                candidate = {**row, **q.payload}
                self._check_unique(q.table, candidate, ignore=row)
                row.update(q.payload)
                out.append(dict(row))
        return out

    def _check_unique(self, table: str, row: dict[str, Any], ignore: dict[str, Any] | None = None) -> None:
        """Unique indexes from supabase/schema.sql: one active reservation per doctor+time, and one
        patient per exact (이름, 전화번호) text."""
        if table == "환자정보" and self.unique_patient_identity:
            key = (row["이름"], row["전화번호"])
            if any(o is not ignore and (o["이름"], o["전화번호"]) == key for o in self.tables[table]):
                raise _api_error("23505", "duplicate patient identity")
            return
        if table != "예약정보" or not self.unique_active_reservation or row.get("예약상태") != "확정":
            return
        key = (row["DocID"], row["진료일자"], str(row["진료시간"])[:5])
        for other in self.tables[table]:
            if other is ignore or other.get("예약상태") != "확정":
                continue
            if (other["DocID"], other["진료일자"], str(other["진료시간"])[:5]) == key:
                raise _api_error("23505", "duplicate active reservation")


def book_slot_rpc(client: FakeSupabaseClient, params: dict[str, Any]) -> dict[str, Any]:
    """Python mirror of ``book_slot`` in supabase/functions.sql (runs under the client lock)."""
    tz = ZoneInfo(client.tz)
    slots = [r for r in client.tables["가용일정"] if r["일정ID"] == params["p_slot_id"]]
    if not slots:
        return {"ok": False, "reason": "slot_not_found"}
    s = slots[0]
    doctor = [r for r in client.tables["의사"] if r["DocID"] == s["DocID_응급실포함"]]
    if doctor and doctor[0]["진료가능여부"] == "N":
        return {"ok": False, "reason": "slot_not_found"}  # no longer offered
    start = datetime(s["진료년"], s["진료월"], s["진료일"], s["진료시"], s["진료분"], tzinfo=tz)
    now = client.now or datetime.now(tz)
    if start <= now:
        return {"ok": False, "reason": "slot_in_past"}
    if s["예약가능여부"] != "Y":
        return {"ok": False, "reason": "slot_taken"}
    patients = [r for r in client.tables["환자정보"] if r["환자ID"] == params["p_patient_id"]]
    if not patients:
        return {"ok": False, "reason": "patient_not_found"}
    s["예약가능여부"] = "N"
    payload = {
        "환자ID": patients[0]["환자ID"],
        "환자명": patients[0]["이름"],
        "예약시간": f"{now:%H:%M}",
        "진료일자": start.date().isoformat(),
        "진료시간": f"{start:%H:%M}:00",
        "종료시간": f"{start + timedelta(minutes=30):%H:%M}:00",
        "DocID": s["DocID_응급실포함"],
        "예약구분": "외래 진료",
        "예약상태": "확정",
        "예약일자": now.date().isoformat(),
        "수정일자": now.date().isoformat(),
    }
    if client.reservation_extras:
        payload |= {"일정ID": s["일정ID"], "증상": params.get("p_symptoms")}
    q = FakeQuery(client, "예약정보").insert(payload)
    row = client._insert(q)[0]
    return {"ok": True, "reservation": row}


# --- seeding helpers -------------------------------------------------------------------------
def doctor_row(doc: Doctor) -> dict[str, Any]:
    return {
        "DocID": doc.doc_id,
        "의료진명": doc.name,
        "진료과": doc.department,
        "직함": doc.title,
        "전문분야": ", ".join(doc.specialties) or None,
        "소개": doc.profile or None,
        "진료가능여부": "Y" if doc.available else "N",
    }


def slot_row(slot: Slot, *, open_: bool = True) -> dict[str, Any]:
    s = slot.start
    return {
        "일정ID": slot.slot_id,
        "DocID_응급실포함": slot.doc_id,
        "예약가능여부": "Y" if open_ else "N",
        "진료년": s.year,
        "진료월": s.month,
        "진료일": s.day,
        "진료시": s.hour,
        "진료분": s.minute,
    }


def patient_row(p: Patient, *, password: str | None = None) -> dict[str, Any]:
    return {
        "환자ID": p.patient_id,
        "이름": p.name,
        "전화번호": p.phone,
        "성별": p.gender,
        "환자PWD": password,
    }


def client_from_models(
    doctors: Iterable[Doctor],
    slots: Iterable[Slot],
    *,
    taken: Iterable[int] = (),
    patients: Iterable[Patient] = (),
    shuffle_seed: int | None = 0,
    **kwargs: Any,
) -> FakeSupabaseClient:
    taken_ids = set(taken)
    tables = {
        "의사": [doctor_row(d) for d in doctors],
        "가용일정": [slot_row(s, open_=s.slot_id not in taken_ids) for s in slots],
        "환자정보": [patient_row(p) for p in patients],
    }
    if shuffle_seed is not None:  # a database returns rows in no particular order
        rng = random.Random(shuffle_seed)
        for rows in tables.values():
            rng.shuffle(rows)
    return FakeSupabaseClient(tables=tables, **kwargs)

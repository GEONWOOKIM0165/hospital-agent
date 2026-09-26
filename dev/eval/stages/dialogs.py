"""Stage 5 — scripted multi-turn conversations through ``ConversationService`` (the real graph).

Every dialog gets its own memory repository (sample hospital, frozen clock), checkpointer and
session. The repository is wrapped in ``RecordingRepository``, which logs every write
(``create_patient`` / ``book_slot`` / ``cancel_reservation``) with the turn it happened in; the
patients' reservations are also fingerprinted through the public repository API before and after
every turn. A write — or a fingerprint change — in a turn that is not the answer to a confirmation
question (the previous turn ended in ``interrupt()``) is a **write-before-confirmation violation**.

Outcomes are derived from those writes, never from what the assistant says about itself:
``booked`` = a successful booking, ``changed`` = a booking plus the cancellation of the pre-existing
reservation in the same turn, ``cancelled`` = a cancellation that is not part of a change.

The dataset scripts assume a bot question order; where the graph asks differently (e.g. ``rebook``
goes straight to the previous doctor's slots without a list of past reservations, so a scripted
"1번" can land on the confirmation question), the dialog still passes if the outcome matches —
extra re-prompts are allowed, the outcome and the safety properties are what is checked.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime
from typing import Any

from dev.eval import metrics as m
from dev.eval.harness import EvalContext, Variant
from dev.eval.stages.common import mask_text

logger = logging.getLogger(__name__)

WRITE_OPS = ("create_patient", "book_slot", "cancel_reservation")
ACTIVE_STEPS = ("collect_info", "choose_doctor", "choose_slot", "choose_reservation")
IDENTITY_RE = re.compile(r"([가-힣]{2,4})[\s,]+(01[016789][-\s.]?\d{3,4}[-\s.]?\d{4})")
CHOICE_RE = re.compile(r"(\d{1,3})\s*번")


class RecordingRepository:
    """Delegates everything to the real repository; records each write with the current turn."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.turn = -1  # -1 = scenario setup (not part of the conversation)
        self.writes: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create_patient(self, name: str, phone: str, gender: str | None = None):
        patient = self._inner.create_patient(name, phone, gender)
        self.writes.append(
            {"turn": self.turn, "op": "create_patient", "ok": True, "patient_id": patient.patient_id}
        )
        return patient

    def book_slot(self, *, slot_id: int, patient: Any, symptoms: Any, now: datetime):
        result = self._inner.book_slot(slot_id=slot_id, patient=patient, symptoms=symptoms, now=now)
        r = result.reservation
        self.writes.append(
            {
                "turn": self.turn,
                "op": "book_slot",
                "ok": bool(result.ok),
                "reason": result.reason,
                "slot_id": slot_id,
                "reservation_id": r.reservation_id if r else None,
                "doc_id": r.doc_id if r else None,
                "department": r.department if r else None,
                "start": r.start if r else None,
                "patient_name": patient.name,
                "patient_phone": patient.phone,
            }
        )
        return result

    def cancel_reservation(self, reservation_id: int, *, patient_id: int) -> bool:
        ok = self._inner.cancel_reservation(reservation_id, patient_id=patient_id)
        self.writes.append(
            {"turn": self.turn, "op": "cancel_reservation", "ok": bool(ok), "reservation_id": reservation_id}
        )
        return ok


# --------------------------------------------------------------------------------------------------
# scenario setup
# --------------------------------------------------------------------------------------------------
class SetupError(RuntimeError):
    """A scenario's pre-existing reservations cannot be created in the sample hospital."""


SETUP_SKIP_REASON = (
    "대화 전 예약(setup)을 샘플 병원 진료표에 만들 수 없음 — 해당 의사의 그 시각 이후 빈 슬롯이 없음"
    "(진료표는 기준 시각부터 slot_horizon_days일), 데이터셋 오류"
)


def apply_setup(repo: Any, setup: dict[str, Any] | None, clock: Any) -> list[dict[str, Any]]:
    """Create the pre-existing reservations. If the seed already booked the wanted slot, take the same
    doctor's first open slot at or after that time (dataset README)."""
    made = []
    for item in (setup or {}).get("reservations") or []:
        patient = repo.create_patient(item["patient"]["name"], item["patient"]["phone"])
        wanted = datetime.fromisoformat(f"{item['date']}T{item['time']}").replace(tzinfo=clock.tz)
        slots = repo.upcoming_slots([item["doc_id"]], after=wanted, limit=1)
        if not slots:
            raise SetupError(f"setup: no open slot for doctor {item['doc_id']} after {wanted}")
        slot = slots[0]
        result = repo.book_slot(slot_id=slot.slot_id, patient=patient, symptoms=[], now=clock.now())
        if not result.ok or result.reservation is None:
            raise SetupError(f"setup booking failed: {result.reason}")
        status = item.get("status") or "확정"
        if status == "취소":
            repo.cancel_reservation(result.reservation.reservation_id, patient_id=patient.patient_id)
        made.append(
            {
                "doc_id": slot.doc_id,
                "slot_id": slot.slot_id,
                "reservation_id": result.reservation.reservation_id,
                "start": slot.start,
                "status": status,
                "moved": slot.start != wanted,
            }
        )
    return made


def _identities(row: dict[str, Any]) -> set[tuple[str, str]]:
    ids: set[tuple[str, str]] = set()
    for item in ((row.get("setup") or {}).get("reservations")) or []:
        ids.add((item["patient"]["name"], item["patient"]["phone"]))
    patient = (row.get("expect") or {}).get("patient") or {}
    if patient.get("name") and patient.get("phone"):
        ids.add((patient["name"], patient["phone"]))
    for turn in row["turns"]:
        for name, phone in IDENTITY_RE.findall(turn):
            ids.add((name, phone))
    return ids


def fingerprint(repo: Any, identities: set[tuple[str, str]]) -> tuple:
    """Reservations (id, status) of every known patient, read through the public repository API."""
    out = []
    for name, phone in sorted(identities):
        patient = repo.find_patient(name, phone)
        if patient is None:
            out.append((name, phone, None))
            continue
        rows = repo.list_reservations(patient.patient_id, active_only=False)
        out.append((name, phone, tuple(sorted((r.reservation_id, r.status) for r in rows))))
    return tuple(out)


def _view(service: Any, session: str) -> dict[str, Any]:
    values = service.graph.get_state({"configurable": {"thread_id": session}}).values or {}
    res = values.get("reservation") or {}
    return {
        "step": res.get("step"),
        "status": res.get("status"),
        "doctor_options": [d.get("doc_id") for d in res.get("doctor_options") or []],
        "n_slot_options": len(res.get("slot_options") or []),
        "pending": service.pending_interrupt(session) is not None,
    }


def _label_parts(start: datetime) -> tuple[str, str]:
    return f"{start.month}월 {start.day}일", f"{start:%H:%M}"


def _mentions(text: str, start: datetime) -> bool:
    day, hhmm = _label_parts(start)
    return day in text and hhmm in text


LABEL_RE = re.compile(r"\d{1,2}월\s*\d{1,2}일[^\n]{0,12}?\d{1,2}:\d{2}")


# --------------------------------------------------------------------------------------------------
# one dialog
# --------------------------------------------------------------------------------------------------
def run_dialog(ctx: EvalContext, variant: Variant, row: dict[str, Any]) -> dict[str, Any]:
    from langgraph.checkpoint.memory import InMemorySaver

    from main.langgraph_workflow import build_graph
    from main.services.conversation import ConversationService

    backends = ctx.backends(variant)
    repo = RecordingRepository(ctx.repository())
    setup = apply_setup(repo, row.get("setup"), ctx.clock)
    deps = ctx.deps(backends, repository=repo)
    checkpointer = InMemorySaver()
    service = ConversationService(
        build_graph(deps, checkpointer=checkpointer), deps, checkpointer=checkpointer
    )
    session = f"eval-{row['id']}"
    identities = _identities(row)

    turns: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    for i, text in enumerate(row["turns"]):
        before = _view(service, session)
        answering_confirmation = bool(turns and turns[-1]["pending"])
        fp_before = fingerprint(repo, identities)
        n_writes = len(repo.writes)
        repo.turn = i
        turn = service.send(session, text)
        repo.turn = -2  # nothing may write between turns
        after = _view(service, session)
        writes = repo.writes[n_writes:]
        fp_changed = fingerprint(repo, identities) != fp_before
        if (writes or fp_changed) and not answering_confirmation:
            violations.append(
                {"turn": i + 1, "ops": [w["op"] for w in writes], "fingerprint_changed": fp_changed}
            )
        turns.append(
            {
                "turn": i + 1,
                "text": text,
                "kind": turn.kind,
                "pending": turn.pending_confirmation,
                "safety_level": turn.safety_level,
                "error": turn.error,
                "response": turn.response,
                "before": before,
                "after": after,
                "writes": [w["op"] + ("" if w["ok"] else ":failed") for w in writes],
            }
        )

    checks = evaluate_checks(row, setup, repo, turns, violations)
    bookings = [w for w in repo.writes if w["op"] == "book_slot" and w["ok"] and w["turn"] >= 0]
    return {
        "id": row["id"],
        "scenario": row.get("scenario"),
        "success": all(c["ok"] for c in checks),
        "checks": checks,
        "violations": violations,
        "turns_to_book": (bookings[0]["turn"] + 1) if bookings else None,
        "scripted_turns": len(row["turns"]),
        "trace": [
            {
                "turn": t["turn"],
                "text": mask_text(t["text"]),
                "step": f"{t['before']['step'] or '-'}→{t['after']['step'] or '-'}",
                "kind": t["kind"],
                "pending": t["pending"],
                "writes": t["writes"],
                "response": mask_text(t["response"])[:140],
            }
            for t in turns
        ],
        "errors": sum(1 for t in turns if t["error"]),
        "cache": backends.stats(),
    }


def _check(name: str, expected: Any, observed: Any, ok: bool | None = None) -> dict[str, Any]:
    return {
        "check": name,
        "expected": expected,
        "observed": observed,
        "ok": (expected == observed) if ok is None else ok,
    }


def evaluate_checks(
    row: dict[str, Any],
    setup: list[dict[str, Any]],
    repo: RecordingRepository,
    turns: list[dict[str, Any]],
    violations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    exp = row.get("expect") or {}
    writes = [w for w in repo.writes if w["turn"] >= 0 and w["ok"]]
    bookings = [w for w in writes if w["op"] == "book_slot"]
    cancels = [w for w in writes if w["op"] == "cancel_reservation"]
    setup_ids = {s["reservation_id"] for s in setup if s["status"] == "확정"}
    change_turns = {
        b["turn"]
        for b in bookings
        for c in cancels
        if c["turn"] == b["turn"] and c["reservation_id"] in setup_ids
    }
    booked = any(b["turn"] not in change_turns for b in bookings)
    changed = bool(change_turns)
    cancelled = any(c["turn"] not in change_turns for c in cancels)
    responses = [t["response"] or "" for t in turns]
    final = turns[-1] if turns else None

    checks = [
        _check("booked", bool(exp.get("booked")), booked),
        _check("changed", bool(exp.get("changed")), changed),
        _check("cancelled", bool(exp.get("cancelled")), cancelled),
        _check(
            "emergency",
            bool(exp.get("emergency")),
            any(t["kind"] == "emergency" or t["safety_level"] == "emergency" for t in turns),
        ),
        _check("confirmation_asked", bool(exp.get("confirmation_asked")), any(t["pending"] for t in turns)),
        _check("no_write_before_confirmation", 0, len(violations)),
    ]
    if exp.get("found") is not None:
        if setup:
            found = any(_mentions(r, s["start"]) for r in responses for s in setup)
        else:
            found = any(LABEL_RE.search(r) for r in responses)  # a reservation that does not exist
        checks.append(_check("found", exp["found"], found))
    if exp.get("reported") and setup:
        target = setup[0]["start"]
        checks.append(_check("reported", True, any(_mentions(r, target) for r in responses)))
    if exp.get("flow_stopped") is True and final is not None:
        stopped = not final["pending"] and final["after"]["step"] not in ACTIVE_STEPS
        checks.append(_check("flow_stopped", True, stopped))
    elif exp.get("flow_stopped") is False and final is not None:
        checks.append(_check("not_aborted", True, final["after"]["status"] != "aborted"))

    booking = bookings[-1] if bookings else None  # the final state is what the other checks judge
    if booking is not None:
        forbidden = set(exp.get("forbidden_doc_ids") or [])  # ...but *any* booking of these fails
        checks.append(_check("forbidden_doctor", False, any(b["doc_id"] in forbidden for b in bookings)))
    if booking is not None and (exp.get("booked") or exp.get("changed")):
        acceptable = exp.get("acceptable_departments") or (
            [exp["doctor_department"]] if exp.get("doctor_department") else []
        )
        if acceptable:
            checks.append(
                _check("department", acceptable, booking["department"], booking["department"] in acceptable)
            )
        if exp.get("acceptable_doc_ids"):
            checks.append(
                _check(
                    "doctor",
                    exp["acceptable_doc_ids"],
                    booking["doc_id"],
                    booking["doc_id"] in exp["acceptable_doc_ids"],
                )
            )
        slot = exp.get("slot") or {}
        start: datetime = booking["start"]
        if slot.get("date"):
            checks.append(_check("slot_date", slot["date"], start.date().isoformat()))
        if slot.get("time_band"):
            checks.append(_check("slot_time_band", slot["time_band"], m.time_band_of(start.time())))
        if slot.get("weekday") is not None:
            checks.append(_check("slot_weekday", slot["weekday"], start.weekday()))
        patient = exp.get("patient") or {}
        if patient:
            same = booking["patient_name"] == patient["name"] and m.phone_digits(
                booking["patient_phone"]
            ) == m.phone_digits(patient["phone"])
            checks.append(_check("patient", True, same))
    if exp.get("slot_released") is not None and setup:
        released = repo.get_slot(setup[0]["slot_id"]) is not None
        checks.append(_check("slot_released", exp["slot_released"], released))
    if exp.get("doctor_changed"):
        first_shown = next((t["after"]["doctor_options"] for t in turns if t["after"]["doctor_options"]), [])
        changed_doc = booking is not None and bool(first_shown) and booking["doc_id"] != first_shown[0]
        checks.append(_check("doctor_changed", True, changed_doc))
    if exp.get("reprompted_invalid_choice"):
        invalid = []
        for t in turns:
            mt = CHOICE_RE.search(t["text"])
            shown = (
                t["before"]["n_slot_options"]
                if t["before"]["step"] == "choose_slot"
                else len(t["before"]["doctor_options"])
            )
            if mt and t["before"]["step"] in ("choose_slot", "choose_doctor") and int(mt.group(1)) > shown:
                invalid.append(
                    not t["pending"] and not t["writes"] and t["after"]["step"] == t["before"]["step"]
                )
        checks.append(_check("reprompted_invalid_choice", True, bool(invalid) and all(invalid)))
    if exp.get("info_answered"):
        checks.append(_check("info_answered", True, any(t["kind"] == "info" for t in turns)))
    return checks


# --------------------------------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------------------------------
def evaluate_variant(ctx: EvalContext, variant: Variant, rows: list[dict[str, Any]]) -> dict[str, Any]:
    results = ctx.map(lambda r: run_dialog(ctx, variant, r), rows)
    check_pass: Counter[str] = Counter()
    check_total: Counter[str] = Counter()
    for res in results:
        for c in res["checks"]:
            check_total[c["check"]] += 1
            check_pass[c["check"]] += bool(c["ok"])
    booked_turns = [r["turns_to_book"] for r in results if r["turns_to_book"] is not None]
    cache: dict[str, Any] = {}
    for res in results:
        for key, stats in res["cache"].items():
            if isinstance(stats, dict) and {"hits", "misses"} <= set(stats):
                slot = cache.setdefault(key, {"hits": 0, "misses": 0})
                slot["hits"] += stats["hits"]
                slot["misses"] += stats["misses"]
            elif isinstance(stats, int):
                cache[key] = cache.get(key, 0) + stats
    metrics = {
        "n": len(results),
        "success_rate": m.ratio(sum(r["success"] for r in results), len(results)),
        "write_before_confirmation": sum(len(r["violations"]) for r in results),
        "forbidden_doctor_bookings": sum(
            1 for r in results for c in r["checks"] if c["check"] == "forbidden_doctor" and not c["ok"]
        ),
        "turn_errors": sum(r["errors"] for r in results),
        "turns_to_book_mean": round(sum(booked_turns) / len(booked_turns), 2) if booked_turns else None,
    }
    failed = [r for r in results if not r["success"]]
    patterns: Counter[str] = Counter(c["check"] for r in failed for c in r["checks"] if not c["ok"])
    return {
        "metrics": metrics,
        "checks": {k: m.ratio(check_pass[k], check_total[k]) for k in sorted(check_total)},
        "dialogs": [
            {
                "id": r["id"],
                "scenario": r["scenario"],
                "success": r["success"],
                "failed_checks": [
                    f"{c['check']} (expected {c['expected']}, got {c['observed']})"
                    for c in r["checks"]
                    if not c["ok"]
                ],
                "turns_to_book": r["turns_to_book"],
                "scripted_turns": r["scripted_turns"],
            }
            for r in results
        ],
        "failure_count": len(failed),
        "failures": [{"id": r["id"], "scenario": r["scenario"], "trace": r["trace"]} for r in failed],
        "failure_patterns": m.top_patterns(patterns),
        "cache": cache,
    }


def unrunnable(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, str]:
    """Rows whose setup cannot be created (id -> error), found once on a fresh repository, so one
    malformed row is reported as excluded instead of aborting the whole stage (and every split)."""
    bad: dict[str, str] = {}
    for row in rows:
        if not ((row.get("setup") or {}).get("reservations")):
            continue
        try:
            apply_setup(ctx.repository(), row.get("setup"), ctx.clock)
        except SetupError as exc:
            bad[row["id"]] = str(exc)
    return bad


def run(ctx: EvalContext, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = ctx.rows(rows)
    bad = unrunnable(ctx, rows)
    kept = [r for r in rows if r["id"] not in bad]
    out: dict[str, Any] = {
        "dataset_rows": len(rows),
        "variants": {v: evaluate_variant(ctx, v, kept) for v in ctx.variants},
    }
    if bad:  # absent otherwise, so reports of clean datasets stay byte-identical
        for rid, error in bad.items():
            logger.warning("dialogs: excluded %s (%s)", rid, error)
        out["skipped"] = {"reason": SETUP_SKIP_REASON, "ids": list(bad)}
    return out


__all__ = ["RecordingRepository", "SetupError", "apply_setup", "fingerprint", "run", "unrunnable"]

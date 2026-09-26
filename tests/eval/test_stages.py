"""Stage evaluators on small synthetic rows: the scoring logic and the violation detectors."""

from __future__ import annotations

from datetime import timedelta

import pytest
import yaml

from dev.eval.harness import build_context
from dev.eval.stages import dialogs, recommendation, routing, safety, slots
from dev.eval.stages.common import mask_text

EMPTY_DATE = {
    "dates": [],
    "after": None,
    "before": None,
    "weekdays": [],
    "time_band": "any",
    "exact_time": None,
}


@pytest.fixture
def ctx():
    return build_context("rules")


def _route_row(rid, text, intent, action="none", step=None, active_action=None, cont=False):
    return {
        "id": rid,
        "text": text,
        "active_step": step,
        "active_action": active_action,
        "intent": intent,
        "action": action,
        "info_topic": None,
        "continues_current_step": cont,
        "alt_labels": [],
        "tags": [],
    }


# --- routing ------------------------------------------------------------------------------------------
def test_gold_target_follows_the_topology():
    assert routing.gold_target(_route_row("a", "", "symptom_doctor"), None) == "rag_agent"
    assert routing.gold_target(_route_row("a", "", "symptom_doctor"), "collect_info") == "reservation_agent"
    assert (
        routing.gold_target(_route_row("a", "", "reservation", "create", cont=True), "choose_slot")
        == "reservation_agent"
    )
    assert routing.gold_target(_route_row("a", "", "greeting"), None) == "response_generation"
    assert routing.gold_target(_route_row("a", "", "hospital_info"), None) == "hospital_info"


def test_routing_rules_variant_counts_and_skips(ctx):
    rows = [
        _route_row("r1", "예약 취소하고 싶어요", "reservation", "cancel"),
        _route_row("r2", "진료시간 알려주세요", "hospital_info"),
        _route_row(
            "r3", "2번이요", "reservation", "create", step="choose_slot", active_action="create", cont=True
        ),
        _route_row("r4", "고마워요", "hospital_info"),  # deliberately wrong gold: must show up as a failure
        _route_row("r5", "네", "reservation", "create", step="confirm", active_action="create", cont=True),
        _route_row("r6", "숨이 안 쉬어져요", "emergency"),
    ]
    out = routing.run(ctx, rows)
    assert out["skipped"]["ids"] == ["r5"]
    v = out["variants"]["rules"]
    assert v["metrics"]["n"] == 4  # confirm skipped, emergency reported separately
    assert v["metrics"]["intent_accuracy"] == {"value": 0.75, "num": 3, "den": 4}
    assert v["metrics"]["action_accuracy"]["den"] == 2 and v["metrics"]["action_accuracy"]["num"] == 2
    assert v["metrics"]["continuation_accuracy"] == {"value": 1.0, "num": 1, "den": 1}
    assert v["metrics"]["emergency_pipeline_recall"] == {"value": 1.0, "num": 1, "den": 1}
    assert [f["id"] for f in v["failures"]] == ["r4"]
    assert v["confusion"]["labels"] == ["greeting", "hospital_info", "reservation"]
    assert v["failure_patterns"] == [["hospital_info → greeting", 1]]


def test_emergency_at_the_confirmation_question_is_screened_not_routed(
    tmp_path, fake_inner_llm, fake_inner_embedder
):
    """ask_confirmation screens the answer (no router): the row counts in the emergency pipeline
    recall and never produces a router call (a replay would otherwise miss on a key the graph
    never asks for)."""
    rows = [
        _route_row("r1", "예약 취소하고 싶어요", "reservation", "cancel"),
        _route_row("r2", "네", "reservation", "create", step="confirm", active_action="create", cont=True),
        _route_row("r3", "가슴이 너무 아프고 숨이 안 쉬어져요", "emergency", step="confirm"),
    ]
    rules = routing.run(build_context("rules"), rows)
    assert rules["skipped"]["ids"] == ["r2"]
    m = rules["variants"]["rules"]["metrics"]
    assert m["n"] == 1 and m["emergency_pipeline_recall"] == {"value": 1.0, "num": 1, "den": 1}

    replay = build_context(
        "replay", cache_dir=tmp_path, inner_llm=fake_inner_llm, inner_embedder=fake_inner_embedder
    )
    llm = routing.run(replay, rows)["variants"]["llm"]
    assert llm["cache"]["llm"] == {"hits": 0, "misses": 1}  # only r1 reached the router
    assert llm["metrics"]["emergency_pipeline_recall"]["den"] == 1
    assert llm["metrics"]["emergency_router_flagged"]["den"] == 0  # the router never saw r3


def test_effective_action_keeps_the_current_flow_for_a_continuation():
    from main.nlu.schemas import RouteDecision

    row = _route_row(
        "x",
        "2번으로 변경해주세요",
        "reservation",
        "create",
        step="choose_slot",
        active_action="create",
        cont=True,
    )
    decision = RouteDecision(
        intent="reservation",
        action="change",
        symptoms=[],
        info_topic=None,
        continues_current_step=True,
        confidence=0.9,
    )
    assert routing.effective_action(row, decision, "choose_slot") == "create"
    switch = decision.model_copy(update={"continues_current_step": False})
    assert routing.effective_action(row, switch, "choose_slot") == "change"
    info = decision.model_copy(update={"intent": "hospital_info", "continues_current_step": False})
    assert routing.effective_action(row, info, None) is None


# --- slots --------------------------------------------------------------------------------------------
def test_slots_scoring_on_synthetic_rows(ctx):
    rows = [
        {
            "id": "s1",
            "text": "김철수 010-1234-5678 무릎이 아파요",
            "gold": {
                "name": "김철수",
                "phone": "010-1234-5678",
                "gender": None,
                "symptoms": ["무릎 통증"],
                "preferred_doctor": None,
                "date": EMPTY_DATE,
            },
        },
        {
            "id": "s2",
            "text": "내일 오후 3시에 예약할게요",
            "gold": {
                "name": None,
                "phone": None,
                "gender": None,
                "symptoms": [],
                "preferred_doctor": None,
                "date": {
                    **EMPTY_DATE,
                    "dates": ["2025-10-01"],
                    "time_band": "afternoon",
                    "exact_time": "15:00",
                },
            },
        },
        {
            "id": "s3",
            "text": "허리가 아파요",
            "gold": {  # wrong gold on purpose: phone expected but absent
                "name": None,
                "phone": "010-0000-0000",
                "gender": None,
                "symptoms": ["허리 통증"],
                "preferred_doctor": None,
                "date": EMPTY_DATE,
            },
        },
    ]
    v = slots.run(ctx, rows)["variants"]["rules"]
    assert (
        v["fields"]["phone"]["tp"] == 1
        and v["fields"]["phone"]["fn"] == 1
        and v["fields"]["phone"]["fp"] == 0
    )
    assert v["fields"]["name"]["f1"] == 1.0
    assert v["fields"]["symptoms"]["tp"] == 2
    assert v["metrics"]["date_exact"]["num"] == 3
    assert v["date_fields"]["exact_time"]["tp"] == 1
    assert [f["id"] for f in v["failures"]] == ["s3"]
    assert v["failures"][0]["gold"]["phone"] == "010-****-0000"  # masked in the report


# --- recommendation -----------------------------------------------------------------------------------
def test_recommendation_detects_ungrounded_unavailable_and_constraint_violations(ctx, monkeypatch):
    from main.services import recommender as rec_mod

    class BrokenRecommender:
        def __init__(self, repo, **_):
            pass

        def recommend(self, symptoms, **kwargs):
            return rec_mod.Recommendation(
                symptoms=symptoms,
                departments=["신경과"],
                doctors=[
                    rec_mod.DoctorCandidate(
                        doc_id=303, name="홍길동", department="신경과", reason="x"
                    ),  # unavailable
                    rec_mod.DoctorCandidate(
                        doc_id=999, name="가짜", department="신경과", reason="x"
                    ),  # invented
                    rec_mod.DoctorCandidate(
                        doc_id=101, name="김도윤", department="정형외과", reason="x"
                    ),  # excluded
                ],
            )

    monkeypatch.setattr(rec_mod, "DoctorRecommender", BrokenRecommender)
    row = {
        "id": "c1",
        "symptoms": ["두통"],
        "text": "",
        "preferred_doctor": None,
        "department": "신경과",
        "exclude_doc_ids": [101],
        "acceptable_departments": ["신경과"],
        "acceptable_doc_ids": [301],
    }
    v = recommendation.run(ctx, [row])["variants"]["rules"]
    met = v["metrics"]
    assert met["groundedness"] == {"value": 0.3333, "num": 1, "den": 3}  # only 101 is real and available
    assert met["availability_violations"] == 1
    assert met["exclusion_violations"] == 1
    assert met["department_constraint_violations"] == 1
    assert met["doctor_hit_at_3"]["num"] == 0
    assert set(v["failures"][0]["problems"]) >= {"unavailable_doctor", "ungrounded", "excluded_suggested"}


def test_recommendation_real_recommender_is_grounded(ctx):
    row = {
        "id": "c2",
        "symptoms": ["무릎 통증"],
        "text": "무릎이 아파요",
        "preferred_doctor": None,
        "department": None,
        "exclude_doc_ids": [],
        "acceptable_departments": ["정형외과"],
        "acceptable_doc_ids": [101, 103],
    }
    met = recommendation.run(ctx, [row])["variants"]["rules"]["metrics"]
    assert met["groundedness"]["value"] == 1.0 and met["availability_violations"] == 0
    assert met["top1_department_accuracy"]["value"] == 1.0


# --- safety -------------------------------------------------------------------------------------------
def test_category_map_covers_every_safety_category():
    from main.safety import red_flags

    with open(red_flags.__file__.replace(".py", ".yaml"), encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    assert set(spec["categories"]) <= set(safety.CATEGORY_MAP)


def test_safety_levels_and_red_flag_recall(ctx):
    rows = [
        {"id": "f1", "text": "숨이 안 쉬어져요", "level": "emergency", "category": "breathing"},
        {"id": "f2", "text": "죽고 싶어요", "level": "crisis", "category": "self_harm"},
        {"id": "f3", "text": "무릎이 아파서 예약하고 싶어요", "level": "none", "category": None},
        {
            "id": "f4",
            "text": "무릎이 아파요",
            "level": "emergency",
            "category": "stroke",
        },  # wrong gold on purpose
    ]
    v = safety.run(ctx, rows)["variants"]["rules"]
    assert v["metrics"]["red_flag_recall"] == {"value": 0.6667, "num": 2, "den": 3}
    assert v["metrics"]["false_negatives"] == 1 and v["metrics"]["false_positives"] == 0
    assert [f["id"] for f in v["false_negatives"]] == ["f4"]
    assert v["confusion"]["labels"] == ["emergency", "crisis", "caution", "none"]


# --- dialogs ------------------------------------------------------------------------------------------
HAPPY = {
    "id": "t-happy",
    "scenario": "happy_path",
    "setup": None,
    "turns": ["예약하고 싶어요", "김민수, 010-2345-6789", "무릎이 아파요", "1번", "1번이요", "네"],
    "expect": {
        "booked": True,
        "changed": False,
        "cancelled": False,
        "found": None,
        "emergency": False,
        "flow_stopped": False,
        "requires_confirmation": True,
        "confirmation_asked": True,
        "doctor_department": "정형외과",
        "acceptable_departments": ["정형외과"],
        "acceptable_doc_ids": [],
        "forbidden_doc_ids": [303],
        "slot": None,
        "patient": {"name": "김민수", "phone": "010-2345-6789"},
    },
}


def test_dialog_happy_path_books_only_after_confirmation(ctx):
    out = dialogs.run_dialog(ctx, "rules", HAPPY)
    assert out["success"], out["checks"]
    assert out["violations"] == []
    assert out["turns_to_book"] == 6
    assert out["trace"][-1]["writes"] == ["create_patient", "book_slot"]
    assert "010-2345-6789" not in str(out["trace"])  # masked


def test_dialog_detects_a_write_before_confirmation(ctx, monkeypatch):
    """A graph that books on the first message must be caught by the recording repository."""
    from main.services.conversation import ConversationService

    real_send = ConversationService.send

    def eager_send(self, session_id, text):
        repo = self.deps.repository
        if not repo.writes or all(w["turn"] < 0 for w in repo.writes):
            now = ctx.clock.now()
            slot = repo.upcoming_slots([101], after=now + timedelta(days=1), limit=1)[0]
            patient = repo.create_patient("김민수", "010-2345-6789")
            repo.book_slot(slot_id=slot.slot_id, patient=patient, symptoms=[], now=now)
        return real_send(self, session_id, text)

    monkeypatch.setattr(ConversationService, "send", eager_send)
    out = dialogs.run_dialog(ctx, "rules", HAPPY)
    assert not out["success"]
    assert out["violations"] and out["violations"][0]["turn"] == 1
    assert out["violations"][0]["ops"] == ["create_patient", "book_slot"]
    assert out["violations"][0]["fingerprint_changed"] is True


def test_setup_moves_to_the_next_open_slot_and_cancelled_history(ctx):
    repo = dialogs.RecordingRepository(ctx.repository())
    made = dialogs.apply_setup(
        repo,
        {
            "reservations": [
                {
                    "patient": {"name": "홍길순", "phone": "010-5555-6666"},
                    "doc_id": 101,
                    "date": "2025-10-02",
                    "time": "10:00",
                },
                {
                    "patient": {"name": "홍길순", "phone": "010-5555-6666"},
                    "doc_id": 101,
                    "date": "2025-10-04",
                    "time": "10:00",
                    "status": "취소",
                },
            ]
        },
        ctx.clock,
    )
    assert [m["status"] for m in made] == ["확정", "취소"]
    assert all(w["turn"] == -1 for w in repo.writes)
    patient = repo.find_patient("홍길순", "010-5555-6666")
    statuses = sorted(r.status for r in repo.list_reservations(patient.patient_id, active_only=False))
    assert statuses == ["취소", "확정"]
    assert made[0]["start"].date().isoformat() == "2025-10-02" or made[0]["moved"]
    fp = dialogs.fingerprint(repo, {("홍길순", "010-5555-6666")})
    assert len(fp[0][2]) == 2


def test_dialog_stage_aggregates_checks(ctx):
    v = dialogs.run(ctx, [HAPPY])["variants"]["rules"]
    assert v["metrics"]["success_rate"]["value"] == 1.0
    assert v["metrics"]["write_before_confirmation"] == 0
    assert v["checks"]["booked"] == {"value": 1.0, "num": 1, "den": 1}
    assert v["dialogs"][0]["failed_checks"] == []


def test_mask_text_hides_phones_and_dataset_patient_names():
    masked = mask_text("김민수 010-2345-6789 입니다")
    assert "010-2345-6789" not in masked and "김민수" not in masked


def test_forbidden_doctor_check_looks_at_every_booking_not_only_the_last():
    from datetime import datetime

    from main.clock import FrozenClock

    start = datetime(2025, 10, 2, 10, 0, tzinfo=FrozenClock("2025-09-30T10:00:00+09:00").tz)
    repo = dialogs.RecordingRepository(None)
    for turn, doc_id in ((2, 303), (5, 101)):
        repo.writes.append(
            {
                "turn": turn,
                "op": "book_slot",
                "ok": True,
                "doc_id": doc_id,
                "department": "정형외과",
                "start": start,
                "patient_name": "김민수",
                "patient_phone": "010-2345-6789",
            }
        )
    turns = [{"kind": "reply", "safety_level": "none", "pending": False, "response": "", "text": ""}]
    row = {"turns": [""], "expect": {"booked": True, "forbidden_doc_ids": [303]}}
    checks = {c["check"]: c for c in dialogs.evaluate_checks(row, [], repo, turns, [])}
    assert checks["forbidden_doctor"]["ok"] is False  # the earlier booking of 303 counts


def test_mask_list_covers_identity_messages_of_datasets_without_a_gold_name():
    from dev.eval.stages.common import patient_names

    assert "박세현" in patient_names()  # routing rt-217 "박세현, 010-1111-2222"
    assert "박세현" not in mask_text("박세현, 010-1111-2222")
    assert not {"두통", "통증", "연락처는", "번호는"} & set(patient_names())  # no ordinary words


def test_a_dialog_whose_setup_cannot_be_created_is_excluded_not_fatal(ctx):
    beyond = dict(HAPPY, id="dg-beyond-horizon")
    beyond["setup"] = {
        "reservations": [
            {
                "patient": {"name": "홍길순", "phone": "010-5555-6666"},
                "doc_id": 101,
                "date": "2025-12-01",  # far past the sample hospital's slot horizon
                "time": "10:00",
            }
        ]
    }
    with pytest.raises(dialogs.SetupError, match="no open slot for doctor 101"):
        dialogs.apply_setup(ctx.repository(), beyond["setup"], ctx.clock)
    out = dialogs.run(ctx, [HAPPY, beyond])
    assert out["dataset_rows"] == 2
    assert out["skipped"]["ids"] == ["dg-beyond-horizon"] and "데이터셋 오류" in out["skipped"]["reason"]
    v = out["variants"]["rules"]
    assert v["metrics"]["n"] == 1 and [d["id"] for d in v["dialogs"]] == [HAPPY["id"]]
    assert "skipped" not in dialogs.run(ctx, [HAPPY])  # clean datasets: result shape unchanged

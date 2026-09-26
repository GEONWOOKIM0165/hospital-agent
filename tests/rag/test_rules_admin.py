"""Typed rules file and the admin command parser (VERIFIED v1 bugs included)."""

from __future__ import annotations

import pytest
import yaml

from rag_doctor_agent.main.agent.records import DoctorRecord
from rag_doctor_agent.main.agent.rules import (
    AdminCommand,
    AdminRules,
    RulesConfig,
    load_rules,
    parse_admin_command,
)


@pytest.fixture
def admin(rules_file) -> AdminRules:
    return AdminRules(rules_file)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("전문의 다음 교수 다음 센터장 순으로", ["전문의", "교수", "센터장"]),  # v1 reversed it
        ("대표원장 다음 교수 다음 전문의 순으로", ["대표원장", "교수", "전문의"]),  # v1 added a spurious 원장
        ("전문의→교수→센터장", ["전문의", "교수", "센터장"]),
        ("우선순위를 교수, 센터장, 원장 순서로 바꿔줘", ["교수", "센터장", "원장"]),
    ],
)
def test_title_order_is_kept_as_given(admin, rules_file, text, expected):
    result = admin.apply_admin_command(text)
    assert result["updated"] and result["title_order"] == expected
    assert load_rules(rules_file).title_order == expected


def test_mapping_order_sentence_does_not_crash(admin):
    # v1: TypeError on a None regex group.
    assert admin.apply_admin_command("매핑 순서를 교수부터")["updated"] is False


@pytest.mark.parametrize(
    ("text", "name", "available"),
    [
        ("김철수 선생님 예약 중단", "김철수", False),
        ("홍길동 박사님은 잠시 예약을 받을 수 없게 해줘", "홍길동", False),
        ("홍길동 선생님은 예약을 다시 받도록 해줘", "홍길동", True),
        ("2025-01-15 김철수 예약 중단", "김철수", False),  # dates are not a title order
    ],
)
def test_availability_commands(admin, rules_file, text, name, available):
    result = admin.apply_admin_command(text)
    assert result["updated"] and result["doctor_availability"] == {name: available}
    assert load_rules(rules_file).doctor_availability[name] is available


def test_department_is_not_stored_as_a_doctor(admin, rules_file):
    result = admin.apply_admin_command("정형외과 예약 중단")
    assert result["updated"] is False
    assert "정형외과" not in load_rules(rules_file).doctor_availability


def test_availability_sentence_with_two_titles_keeps_title_order(admin, rules_file):
    before = load_rules(rules_file).title_order
    result = admin.apply_admin_command("김도윤 교수, 이서연 원장 예약 중단")
    assert result.get("command_type") == "doctor_availability"
    assert load_rules(rules_file).title_order == before


def test_patient_like_sentence_does_not_change_top_k(admin, rules_file):
    # v1 silently set the global top_k to 5.
    before = load_rules(rules_file).top_k
    assert admin.apply_admin_command("무릎 전문의 추천 5명까지만 추천해줘")["updated"] is False
    assert load_rules(rules_file).top_k == before


def test_top_k_command(admin, rules_file):
    assert admin.apply_admin_command("추천 개수를 3개로 설정")["top_k"] == 3
    assert load_rules(rules_file).top_k == 3
    assert admin.apply_admin_command("top_k 20")["updated"] is False


def test_symptom_mapping_commands(admin, rules_file):
    assert admin.apply_admin_command("두통 -> 신경외과")["updated"]
    assert admin.apply_admin_command("허리통증 환자는 정형외과로 분류")["updated"]
    entries = {e.label: e for e in load_rules(rules_file).symptom_departments}
    assert entries["두통"].departments == {"신경외과": 3.0}
    assert entries["허리통증"].terms == ["허리통증"]


def test_department_weight_command_is_wired_into_scoring(admin, rules_file):
    assert admin.apply_admin_command("재활의학과 = 2.5")["updated"]
    rules = load_rules(rules_file)
    assert rules.department_weights == {"재활의학과": 2.5}
    plain = load_rules().lexicon().analyze(["무릎이 아파요"]).department_scores["재활의학과"]
    weighted = rules.lexicon().analyze(["무릎이 아파요"], department_weights=rules.department_weights)
    assert weighted.department_scores["재활의학과"] == pytest.approx(plain * 2.5)


def test_reset_requires_confirmation_and_keeps_symptom_rules(admin, rules_file):
    admin.apply_admin_command("김철수 선생님 예약 중단")
    pending = admin.apply_admin_command("설정 초기화")
    assert pending["updated"] is False and pending["requires_confirmation"] is True
    assert "김철수" in load_rules(rules_file).doctor_availability
    done = admin.apply_admin_command("설정 초기화", confirm=True)
    rules = load_rules(rules_file)
    assert done["updated"] and rules.doctor_availability == {}
    assert rules.title_order == ["센터장", "교수", "원장", "전문의"]
    assert len(rules.symptom_departments) == len(load_rules().symptom_departments)


def test_save_is_atomic_and_keeps_a_backup(admin, rules_file):
    original = rules_file.read_text(encoding="utf-8")
    admin.apply_admin_command("김철수 선생님 예약 중단")
    backup = rules_file.with_name(rules_file.name + ".bak")
    assert backup.read_text(encoding="utf-8") == original
    assert not list(rules_file.parent.glob("*.tmp"))
    saved = RulesConfig.model_validate(yaml.safe_load(rules_file.read_text(encoding="utf-8")))
    # the rewrite keeps the whole lexicon, incl. entry-specific cues and exclusions
    assert saved.symptom_departments == load_rules().symptom_departments
    probe = ["자세히 알려 주세요", "목이 부었어요", "위가 아파요"]
    assert [saved.lexicon().analyze([t]).labels for t in probe] == [load_rules().lexicon().analyze([t]).labels
                                                                     for t in probe]


def test_v1_rules_file_is_migrated(tmp_path):
    v1 = tmp_path / "rules.yaml"
    v1.write_text(
        "priority:\n  title_order: [센터장, 교수, 원장, 전문의]\n"
        "weights: {내과_weight: 2.0, 정형외과_weight: 2.5}\n"
        "top_k: 5\n"
        "fallback_depts_map: {허리통증: [정형외과], 두통: 신경과}\n"
        "doctor_availability: {홍길동: false, 303: false}\n",
        encoding="utf-8",
    )
    rules = load_rules(v1)
    assert rules.department_weights == {"내과": 2.0, "정형외과": 2.5}
    assert {e.label: e.departments for e in rules.symptom_departments} == {
        "허리통증": {"정형외과": 3.0},
        "두통": {"신경과": 3.0},
    }
    assert rules.doctor_availability == {"홍길동": False, "303": False}


def test_hand_edited_yes_no_availability_is_parsed(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("doctor_availability: {홍길동: N, '301': 'false', 김도윤: Y, 이서연: 불가}", encoding="utf-8")
    assert load_rules(path).doctor_availability == {"홍길동": False, "301": False, "김도윤": True, "이서연": False}


def test_availability_override_by_id_or_name(rules):
    doctor = DoctorRecord(doc_id=301, name="한지우", department="신경과")
    assert rules.is_available(doctor)
    assert not rules.model_copy(update={"doctor_availability": {"301": False}}).is_available(doctor)
    assert not rules.model_copy(update={"doctor_availability": {"한지우": False}}).is_available(doctor)
    assert not rules.is_available(doctor.model_copy(update={"available": False}))


def test_unparsed_command_can_use_a_structured_llm(rules_file, fake_llm):
    fake_llm.on(
        AdminCommand,
        {"command_type": "doctor_availability", "doctor_name": "이서연", "available": False, "title_order": None,
         "top_k": None, "symptom": None, "department": None, "weight": None},
    )
    admin = AdminRules(rules_file, llm=fake_llm)
    result = admin.apply_admin_command("이서연 교수 이번 달 휴진 처리해 줘")
    assert result["updated"] and result["method"] == "llm"
    assert load_rules(rules_file).doctor_availability["이서연"] is False


def test_parser_never_raises_on_odd_input():
    for text in ("", "   ", "---", "→→→", "센터장", "1:2:3", "내과 = abc"):
        parse_admin_command(text)


def test_v1_accessors(admin, monkeypatch):
    assert admin.title_priority_score("센터장") == 1.0
    assert admin.title_priority_score("전문의") == pytest.approx(0.7)
    assert admin.title_priority_score("무직") == 0.0
    monkeypatch.setenv("TOP_K", "not-a-number")
    assert admin.get_top_k() == admin.rules.top_k
    monkeypatch.setenv("TOP_K", "99")
    assert admin.get_top_k() == 10

"""Pure text formatting for user-facing Korean replies (no I/O, no state mutation)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from main.infra.privacy import mask_name, mask_phone
from main.safety.messages import DISCLAIMER

FIELD_LABELS = {"patient_name": "성함", "phone": "휴대폰 번호", "symptoms": "증상"}


def _doctor_line(i: int, d: dict[str, Any]) -> str:
    title = f" {d['title']}" if d.get("title") else ""
    line = f"{i}. {d['name']}{title} ({d['department']})"
    if d.get("reason"):
        line += f"\n   └ {d['reason']}"
    return line


def ask_missing_info(missing: Sequence[str], *, action: str = "create") -> str:
    labels = [FIELD_LABELS.get(m, m) for m in missing]
    purpose = {
        "create": "예약을 도와드릴게요.",
        "check": "예약 내역을 확인해 드릴게요.",
        "cancel": "예약 취소를 도와드릴게요.",
        "change": "예약 변경을 도와드릴게요.",
        "rebook": "재예약을 도와드릴게요.",
    }.get(action, "예약을 도와드릴게요.")
    if missing == ["symptoms"]:
        return f"{purpose} 어떤 증상으로 방문하시나요? (예: 무릎이 아파요, 허리가 아프고 다리가 저려요)"
    need = ", ".join(labels)
    tail = " 본인 확인을 위해 두 정보가 모두 필요해요." if action != "create" else ""
    return f"{purpose} {need}{object_particle(need)} 알려주세요.{tail}\n(예: 홍길동, 010-1234-5678)"


def object_particle(word: str) -> str:
    """을/를 by the final consonant of the last Hangul syllable ("성함을", "휴대폰 번호를")."""
    last = word.strip()[-1:]
    if "가" <= last <= "힣":
        return "을" if (ord(last) - ord("가")) % 28 else "를"
    return "을(를)"


def format_doctor_options(options: Sequence[dict[str, Any]], *, intro: str | None = None) -> str:
    lines = [intro or "증상에 맞는 의료진을 찾았어요. 원하시는 의료진의 번호를 선택해 주세요."]
    lines += [_doctor_line(i, d) for i, d in enumerate(options, 1)]
    lines.append("\n다른 의료진을 원하시면 '다른 의사'라고 말씀해 주세요.")
    return "\n".join(lines)


def format_slot_options(
    doctor: dict[str, Any],
    slots: Sequence[dict[str, Any]],
    *,
    preference: str | None = None,
    preference_matched: bool = True,
) -> str:
    head = f"{doctor['name']} 의료진({doctor['department']})의 예약 가능한 시간이에요."
    if preference and not preference_matched:
        head = (
            f"요청하신 '{preference}'에는 {doctor['name']} 의료진의 빈 시간이 없어요. "
            "대신 가장 가까운 예약 가능 시간을 보여드릴게요."
        )
    elif preference:
        head = (
            f"'{preference}' 기준 {doctor['name']} 의료진({doctor['department']})의 예약 가능한 시간이에요."
        )
    lines = [head] + [f"{i}. {s['label']}" for i, s in enumerate(slots, 1)]
    lines.append(
        "\n번호를 선택해 주세요. 다른 날짜(예: '다음 주 화요일 오후')나 다른 의료진도 요청하실 수 있어요."
    )
    return "\n".join(lines)


def format_booking_summary(
    *,
    patient_name: str,
    phone: str,
    doctor: dict[str, Any],
    slot: dict[str, Any],
    symptoms: Sequence[str],
    replacing: dict[str, Any] | None = None,
) -> str:
    lines = ["아래 내용으로 예약을 확정할까요?"]
    lines.append(f"• 환자: {mask_name(patient_name)} ({mask_phone(phone)})")
    lines.append(f"• 의료진: {doctor['name']} ({doctor['department']})")
    lines.append(f"• 일시: {slot['label']}")
    if symptoms:
        lines.append(f"• 증상: {', '.join(symptoms)}")
    if replacing:
        lines.append(
            f"• 변경 전 예약: {replacing['label']} {replacing.get('doctor_name') or ''} (확정 시 취소돼요)"
        )
    lines.append("\n'예' 또는 '아니오'로 답해 주세요.")
    return "\n".join(lines)


def format_cancel_summary(reservation: dict[str, Any]) -> str:
    return (
        "아래 예약을 취소할까요?\n"
        f"• {reservation['label']} {reservation.get('doctor_name') or ''} ({reservation.get('department') or ''})\n\n"
        "'예' 또는 '아니오'로 답해 주세요."
    )


DEMO_NOTE = "※ 데모 모드: 의료진과 진료 일정은 가상의 샘플 데이터이며, 실제 병원 예약이 아니에요."


def format_booking_success(
    booking: dict[str, Any], *, hospital_name: str, replaced: bool = False, demo: bool = False
) -> str:
    verb = "변경" if replaced else "예약"
    text = (
        f"✅ {verb}이 완료되었어요!\n"
        f"• 예약번호: {booking['reservation_id']}\n"
        f"• 의료진: {booking['doctor_name']} ({booking['department']})\n"
        f"• 일시: {booking['label']}\n\n"
        f"{hospital_name}에서 뵐게요. 예약 확인·취소도 이 채팅에서 하실 수 있어요."
    )
    return f"{text}\n{DEMO_NOTE}" if demo else text


def format_reservations(reservations: Sequence[dict[str, Any]], *, patient_name: str) -> str:
    if not reservations:
        return f"{mask_name(patient_name)}님 이름으로 확정된 예약이 없어요."
    lines = [f"{mask_name(patient_name)}님의 예약 내역이에요."]
    for i, r in enumerate(reservations, 1):
        lines.append(
            f"{i}. {r['label']} · {r.get('doctor_name') or ''} ({r.get('department') or ''}) · {r['status']}"
        )
    return "\n".join(lines)


def format_reservation_choice(reservations: Sequence[dict[str, Any]], *, action: str) -> str:
    verb = "취소" if action == "cancel" else "변경"
    lines = [f"{verb}할 예약의 번호를 선택해 주세요."]
    lines += [
        f"{i}. {r['label']} · {r.get('doctor_name') or ''} ({r.get('department') or ''})"
        for i, r in enumerate(reservations, 1)
    ]
    return "\n".join(lines)


def format_recommendation(rec: dict[str, Any], *, invite_booking: bool = True) -> str:
    doctors = rec.get("doctors") or []
    depts = rec.get("departments") or []
    symptoms = rec.get("symptoms") or []
    if not doctors:
        return (
            "말씀하신 증상에 맞는 의료진을 찾지 못했어요. 증상을 조금 더 자세히 알려주시겠어요?\n\n"
            + DISCLAIMER
        )
    head = f"말씀하신 증상({', '.join(symptoms)})에는 " if symptoms else ""
    lines = [f"{head}{' / '.join(depts)} 진료를 권해 드려요.", "", "추천 의료진:"]
    lines += [_doctor_line(i, d) for i, d in enumerate(doctors, 1)]
    if invite_booking:
        lines.append("\n예약을 원하시면 '예약할게요'라고 말씀하시거나 성함과 연락처를 알려주세요.")
    lines.append("\n" + DISCLAIMER)
    return "\n".join(lines)


def greeting_text(hospital_name: str, *, demo: bool = False) -> str:
    text = (
        f"안녕하세요, {hospital_name} AI 예약 도우미예요. 😊\n"
        "• 진료 예약·확인·변경·취소\n• 증상에 맞는 진료과·의료진 안내\n• 휴진일 등 병원 정보\n"
        "무엇을 도와드릴까요?"
    )
    return f"{text}\n\n{DEMO_NOTE}" if demo else text


def closing_text(hospital_name: str) -> str:
    return f"천만에요. {hospital_name} AI 예약 도우미였어요. 필요하시면 언제든 다시 말씀해 주세요."


def general_text(hospital_name: str) -> str:
    return (
        f"죄송해요, 저는 {hospital_name}의 예약과 진료 안내를 돕는 도우미라서 그 질문에는 답하기 어려워요.\n"
        "예약, 증상에 맞는 의료진 추천, 병원 정보에 대해 물어봐 주세요."
    )


def error_text() -> str:
    return "죄송해요, 요청을 처리하는 중 문제가 생겼어요. 잠시 후 다시 시도해 주세요. 입력하신 정보는 그대로 유지돼요."

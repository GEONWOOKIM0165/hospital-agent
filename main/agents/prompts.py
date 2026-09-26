"""Prompt builders.

Every prompt
- keeps the user's text in its own HumanMessage (never pasted into the system prompt),
- states today's date/weekday in Asia/Seoul so relative dates are resolvable,
- carries only the context the task needs; phone numbers are redacted because they are
  extracted deterministically and the model never needs them.
The output format is enforced by the strict JSON schema, so prompts describe the task only.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from main.infra.privacy import redact
from main.nlu.normalizers import PHONE_RE
from main.repository.models import WEEKDAYS_KO

STEP_QUESTIONS = {
    "collect_info": "예약에 필요한 성함·연락처·증상을 묻는 중",
    "choose_doctor": "번호가 매겨진 의료진 목록 중 하나를 고르도록 요청한 상태",
    "choose_slot": "번호가 매겨진 예약 가능 시간 목록 중 하나를 고르도록 요청한 상태",
    "choose_reservation": "취소/변경할 기존 예약을 번호로 고르도록 요청한 상태",
    "confirm": "예약(또는 취소) 확정 여부를 예/아니오로 물은 상태",
}


def prompt_safe(text: str) -> str:
    """Phone numbers become a placeholder (the model only needs to know one was given), then the
    generic PII redaction runs (e-mails, resident-number-like strings)."""
    return redact(PHONE_RE.sub("[전화번호]", text))


def _today(now: datetime) -> str:
    return f"{now:%Y-%m-%d} ({WEEKDAYS_KO[now.weekday()]}요일) {now:%H:%M}, Asia/Seoul"


def _history(history: Sequence[BaseMessage], limit: int = 6) -> list[BaseMessage]:
    """Recent turns with PII redacted (the router only needs the gist)."""
    recent = list(history)[-limit:]
    out: list[BaseMessage] = []
    for m in recent:
        text = prompt_safe(str(m.content))
        out.append(HumanMessage(text) if isinstance(m, HumanMessage) else AIMessage(text))
    return out


def router_messages(
    *,
    hospital_name: str,
    now: datetime,
    active_step: str | None,
    history: Sequence[BaseMessage],
    text: str,
) -> list[BaseMessage]:
    step = STEP_QUESTIONS.get(active_step or "", "없음")
    system = (
        f"당신은 {hospital_name} AI 예약 도우미의 라우터입니다. 사용자의 마지막 메시지 하나의 의도를 분류하세요.\n"
        f"- 현재 시각: {_today(now)}\n"
        f"- 진행 중인 예약 단계: {step}\n"
        "규칙:\n"
        "1. 진행 중인 단계가 있고 메시지가 그 질문에 대한 답(번호, 이름, 연락처, 날짜, 예/아니오, 증상)이면 "
        "intent=reservation, continues_current_step=true.\n"
        "2. 예약·접수를 요청하는 표현(예약, 접수, 진료 받고 싶다, 진료 보고 싶다 등)이 있으면 reservation/create. "
        "증상만 말하거나 어느 과·어떤 의사가 맞는지 묻는 것은(예약 요청 없음) symptom_doctor.\n"
        "3. 확인/조회=check, 취소=cancel, 날짜·시간 변경(취소하고 다시 잡기 포함)=change, "
        "지난번 의사로 다시 예약=rebook.\n"
        "4. 지금 사람에게 일어나는 생명을 위협할 수 있는 상황(심한 흉통+호흡곤란, 마비·언어장애, 의식 소실, "
        "대량 출혈 등)은 emergency, 자살·자해 생각이나 계획은 crisis. 과장·관용 표현, 과거 병력, 이미 나아진 증상, "
        "동물의 증상은 emergency가 아님.\n"
        "5. 검사·영상(MRI 등)·서류·보험·주차·예약 없이 방문 가능 여부 같은 병원 이용 문의는 hospital_info.\n"
        "6. symptoms에는 이번 메시지에서 사용자가 실제로 말한 증상만 짧게 적고, 없으면 빈 목록."
    )
    return [SystemMessage(system), *_history(history), HumanMessage(prompt_safe(text))]


def extraction_messages(*, now: datetime, action: str, text: str) -> list[BaseMessage]:
    system = (
        "병원 예약 대화에서 사용자의 이번 메시지에 *명시된* 정보만 추출하세요. 말하지 않은 값은 null(목록은 빈 목록).\n"
        f"- 현재 시각: {_today(now)}\n"
        f"- 진행 중인 요청: {action}\n"
        "- name: 사람 이름만 (예약/확인/취소 같은 단어, 신체 부위, 증상은 이름이 아님).\n"
        "- preferred_doctor: 사용자가 원하는 의사만 ('말고/빼고/싫어요'처럼 거절한 의사는 null).\n"
        "- symptoms: 증상을 '부위 + 증상' 형태의 짧은 표준 표현으로 정규화 (예: '허리가 너무 아파요' → '허리 통증', "
        "'관자놀이가 욱신거려요' → '두통', '손목을 삐끗했어요' → '손목 염좌', '종아리가 저릿해요' → '다리 저림'). "
        "과거 병력·수술 이력은 지금 아픈 게 아니면 넣지 마세요.\n"
        "- date_text: 날짜·시간 표현을 원문 그대로 복사 (예: '다음 주 화요일 오후 3시')."
    )
    return [SystemMessage(system), HumanMessage(prompt_safe(text))]


def step_reply_messages(*, now: datetime, step: str, options: Sequence[str], text: str) -> list[BaseMessage]:
    shown = "\n".join(f"{i}. {o}" for i, o in enumerate(options, 1)) or "(없음)"
    system = (
        "병원 예약 도우미가 사용자에게 선택을 요청했고, 사용자가 답했습니다. 답의 의미를 분류하세요.\n"
        f"- 현재 시각: {_today(now)}\n"
        f"- 요청한 내용: {STEP_QUESTIONS.get(step, step)}\n"
        f"- 보여준 선택지:\n{shown}\n"
        "- option_number는 보여준 선택지의 번호(1부터). 이름이나 시간으로 고르면 해당 번호로 변환하세요.\n"
        "- 다른 의사를 원하면 other_doctor, 다른 날짜/시간을 원하면 other_time(date_text에 표현 복사), "
        "예약 자체를 그만두려면 cancel_flow, 예약과 무관한 질문이면 change_topic."
    )
    return [SystemMessage(system), HumanMessage(prompt_safe(text))]


def safety_review_messages(*, text: str) -> list[BaseMessage]:
    """Second opinion on a message the router flagged as an emergency but the screener did not."""
    system = (
        "병원 예약 챗봇에 들어온 메시지 하나가 응급 상황인지 판정하세요.\n"
        "- emergency: 지금 사람에게 생명을 위협할 수 있는 상황이 일어나고 있음 (119 안내가 필요).\n"
        "- crisis: 자살·자해 생각, 계획, 준비.\n"
        "- caution: 빨리 진료를 받는 게 좋은 증상이지만 지금 119가 필요한 정도는 아님.\n"
        "- none: 과장·관용 표현(예: 일이 많아 죽겠다), 과거 병력, 이미 나아진 증상, 동물·드라마 이야기, 평범한 통증.\n"
        "애매하면 더 안전한 쪽(높은 단계)을 고르세요."
    )
    return [SystemMessage(system), HumanMessage(prompt_safe(text))]

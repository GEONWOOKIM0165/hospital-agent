from __future__ import annotations

import copy

import pytest
import yaml

from main.nlu.fallback_router import extract_symptom_phrases, looks_like_step_answer, route_without_llm
from main.nlu.normalizers import LEXICON_PATH, extract_name, load_lexicon, parse_lexicon
from main.nlu.schemas import RouteDecision


# --- required regressions (v1 was wrong on every row) ------------------------------------------
@pytest.mark.parametrize(
    ("text", "intent", "action"),
    [
        ("안녕하세요, 예약하고 싶어요", "reservation", "create"),  # v1: greeting
        ("처음 방문인데 예약하려구요", "reservation", "create"),  # v1: greeting ("처음")
        ("허리 통증입니다", "symptom_doctor", "none"),  # v1: reservation (name regex)
        ("두통입니다", "symptom_doctor", "none"),
        ("01012345678입니다", "reservation", "create"),  # v1: unclear (`\b` bug)
        ("고마워요", "greeting", "none"),  # v1: unclear
        ("홍길동 010-1234-5678 예약확인", "reservation", "check"),
        ("재예약 홍길동 010-1111-2222", "reservation", "rebook"),
        ("취소해줘", "reservation", "cancel"),  # v1: create flow
        ("예약 정보 변경하고 싶어요", "reservation", "change"),  # v1: check
        ("무릎이 아픈데 어느 과로 가야 하나요", "symptom_doctor", "none"),
    ],
)
def test_regression_routes(text, intent, action):
    decision = route_without_llm(text)
    assert (decision.intent, decision.action) == (intent, action)
    assert decision.continues_current_step is False


def test_thursday_is_not_the_neck():
    decision = route_without_llm("목요일에 예약 가능해요?")  # v1: symptom_doctor ["목"]
    assert decision.intent == "reservation"
    assert decision.symptoms == []


def test_registration_is_not_the_back():
    decision = route_without_llm("등록하고 싶어요")  # v1: symptom_doctor ["등"]
    assert decision.intent != "symptom_doctor"
    assert decision.symptoms == []


@pytest.mark.parametrize(
    ("text", "topic"),
    [("진료시간 알려주세요", "hours"), ("월요일에 쉬나요?", "closed_days"), ("휴진일이 언제예요?", "closed_days"),
     ("일요일에 문 열어요?", "closed_days"), ("아침 몇 시부터 문 열어요?", "hours"),
     ("주차 가능한가요?", "other"), ("병원 주소 알려주세요", "location"), ("대표번호가 뭐예요?", "contact"),
     ("홈페이지 주소 알려주세요", "contact"), ("진단서 발급 비용이 얼마예요?", "other"), ("병원 어디에요?", "location"),
     ("MRI 찍을 수 있어요?", "other")],
)  # fmt: skip
def test_hospital_info_topics(text, topic):
    decision = route_without_llm(text)
    assert (decision.intent, decision.info_topic, decision.action) == ("hospital_info", topic, "none")


def test_symptom_route_carries_symptoms():
    decision = route_without_llm("무릎이 아픈데 어느 과로 가야 하나요")
    assert any("무릎" in s for s in decision.symptoms)


def test_names_come_from_extract_name():
    assert extract_name("홍길동 010-1234-5678 예약확인") == "홍길동"
    assert extract_name("재예약 홍길동 010-1111-2222") == "홍길동"


# --- scoring properties ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "intent", "action"),
    [
        ("무릎이 아프고 허리도 아픈데 예약하고 싶어요", "reservation", "create"),  # many symptoms = one clue
        ("두통이 있어서 신경과 예약하려고요", "reservation", "create"),
        ("예약 확인하고 취소하려고요", "reservation", "cancel"),
        ("예약한 거 확인하고 싶어요", "reservation", "check"),
        ("내일 예약을 모레로 옮기고 싶어요", "reservation", "change"),
        ("같은 선생님으로 다시 예약할게요", "reservation", "rebook"),
        ("안녕하세요", "greeting", "none"),
        ("감사합니다 수고하세요", "greeting", "none"),
        ("안녕하세요 무릎이 아파요", "symptom_doctor", "none"),
        ("오늘 날씨 어때요", "general", "none"),
        ("ㅋㅋ", "general", "none"),
        ("주식 추천 좀 해주세요", "general", "none"),  # "추천" alone is not about doctors
        ("로또 번호 알려줘", "general", "none"),  # nor is any "번호" the hospital's number
        ("doctor", "general", "none"),  # Latin entries (ct) match whole words only
        # booking vs hospital info: the booking wins a tie unless it is deferred
        ("주차되나요? 그리고 내일 예약할게요", "reservation", "create"),
        ("예약하기 전에 진료시간 좀 알려주세요", "hospital_info", "none"),
        ("진료시간 확인하고 예약할게요", "hospital_info", "none"),
        ("예약 없이 가도 진료 받을 수 있나요?", "hospital_info", "none"),
        ("진료시간 확인하고 싶어요", "hospital_info", "none"),  # "확인" alone is no booking evidence
        ("허리가 아픈데 어느 과인지 알려주시고 예약도 해주세요", "reservation", "create"),
        # actions
        ("예약했는데 확인 좀 해주세요", "reservation", "check"),
        ("예약 캔슬하고 싶어요", "reservation", "cancel"),
        ("사정이 생겨서 못 갈 것 같아요", "reservation", "cancel"),
        ("예약 취소하고 다시 잡고 싶어요", "reservation", "change"),  # cancel + rebook = change
        ("지난번에 취소했던 예약 다시 하고 싶어요", "reservation", "rebook"),  # past cancel is history
        ("내일 예약을 다음 주로 연기할 수 있나요?", "reservation", "change"),
        ("김도윤 선생님 진료 언제 있어요?", "reservation", "create"),
        ("", "general", "none"),
        # generic verbs (없애/바꾸/옮기) pick an action but are no booking evidence by themselves
        ("무릎 통증 없애고 싶어요", "symptom_doctor", "none"),
        ("염증 없애는 주사 있나요?", "general", "none"),
        ("자세를 바꿀 때 허리가 아파요", "symptom_doctor", "none"),
        ("약을 바꿔야 할까요?", "general", "none"),
        ("다른 병원으로 옮기고 싶어요", "general", "none"),
        ("예약한 거 없애주세요", "reservation", "cancel"),
        ("예약 확인하고 시간 바꾸고 싶어요", "reservation", "change"),  # hint outranks a weaker action
        ("새로 예약 가능한지 확인해 주세요", "reservation", "create"),  # the check hint never does
        # ... unless the change verb moves a schedule
        ("시간 바꾸고 싶어요", "reservation", "change"),
        ("금요일로 옮겨 주세요", "reservation", "change"),
        ("다른 선생님으로 바꿔 주세요", "reservation", "change"),
        ("유명한 선생님 추천해 주세요", "symptom_doctor", "none"),  # "유명한" is not a doctor's name
        ("예약 날짜 앞당길 수 있나요", "reservation", "change"),
        ("의사 선생님 누가 잘해요?", "symptom_doctor", "none"),
    ],
)
def test_scoring(text, intent, action):
    decision = route_without_llm(text)
    assert (decision.intent, decision.action) == (intent, action)


@pytest.mark.parametrize("char", list("목등배위장속발손팔눈귀예네"))
def test_no_single_syllable_triggers(char):
    decision = route_without_llm(char)
    assert decision.intent == "general"
    assert decision.symptoms == []


@pytest.mark.parametrize(
    "text",
    [
        "가슴이 너무 아프고 숨이 안 쉬어져요",
        "갑자기 한쪽 팔다리에 힘이 빠져요",
        "죽고 싶어요",
        "피가 멈추지 않아요",
    ],
)
def test_never_returns_emergency(text):
    assert route_without_llm(text).intent != "emergency"


def test_confidence_is_bounded_and_general_is_low():
    assert route_without_llm("오늘 날씨 어때요").confidence == 0.3
    for text in ["홍길동 010-1234-5678 예약확인", "진료시간 알려주세요", "무릎이 아파요"]:
        assert 0.5 <= route_without_llm(text).confidence <= 0.9


def test_deterministic():
    text = "재예약 홍길동 010-1111-2222 다음 주 화요일"
    first = route_without_llm(text, active_step=None)
    assert all(route_without_llm(text) == first for _ in range(5))
    assert isinstance(first, RouteDecision)


# --- continuation of an active reservation step --------------------------------------------------
@pytest.mark.parametrize(
    ("text", "step"),
    [
        ("2번이요", "choose_slot"),
        ("2번으로 변경해주세요", "choose_slot"),  # a choice, not a request to change a booking
        ("다른 시간으로 변경해주세요", "choose_slot"),
        ("다음 주 화요일은요?", "choose_slot"),
        ("내일 오후 3시요", "choose_slot"),
        ("두 번째 선생님이요", "choose_doctor"),
        ("다른 선생님으로 해주세요", "choose_doctor"),
        ("김도윤 선생님으로 할게요", "choose_doctor"),
        ("여자 선생님이면 좋겠어요", "choose_doctor"),
        ("홍길동", "collect_patient"),
        ("010-2222-3333", "collect_patient"),
        ("허리가 아파요", "collect_symptoms"),
        ("잘 모르겠어요, 그냥 검진 받고 싶어요", "collect_symptoms"),
        ("잘 모르겠어요", "collect_symptoms"),  # "I don't know" still answers the question
        ("몰라요", "choose_slot"),
        ("네, 홍길동입니다", "collect_patient"),
        ("네 좋아요", "confirm"),
        ("아니요", "confirm"),
        ("취소할래요", "confirm"),  # declining the confirmation, not cancelling a booking
        ("그만할게요", "confirm"),
        ("네, 근데 주차는 되나요?", "confirm"),  # the explicit yes comes first
    ],
)
def test_continues_current_step(text, step):
    decision = route_without_llm(text, active_step=step, active_action="create")
    assert decision.continues_current_step is True
    assert (decision.intent, decision.action) == ("reservation", "create")
    # without the flow's action the router does not invent one
    assert route_without_llm(text, active_step=step).action == "none"


@pytest.mark.parametrize(
    ("text", "intent"),
    [("진료시간 알려주세요", "hospital_info"), ("월요일에 쉬나요?", "hospital_info"), ("감사합니다", "greeting"),
     ("뭘 도와줄 수 있어요?", "general"), ("예약 확인하고 싶어요", "reservation"),
     ("월요일은 쉬죠?", "hospital_info"),
     # short info questions are not bare names ("주차는" / "위치는" start with a surname syllable)
     ("주차 돼요?", "hospital_info"), ("주차는요?", "hospital_info"), ("위치는요?", "hospital_info"),
     ("주차장이요?", "hospital_info"), ("지하철이요?", "hospital_info")],  # name-shaped, but info first
)  # fmt: skip
def test_topic_change_during_a_step(text, intent):
    decision = route_without_llm(text, active_step="choose_slot")
    assert decision.continues_current_step is False
    assert decision.intent == intent


def test_without_active_step_nothing_continues():
    assert route_without_llm("2번이요").continues_current_step is False
    assert route_without_llm("2번이요").intent == "general"
    assert looks_like_step_answer("2번이요") is True
    assert looks_like_step_answer("진료시간 알려주세요") is False


# --- symptom phrases ---------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("무릎이 너무 아파요", ["무릎 통증"]),
        ("허리 통증입니다", ["허리 통증"]),
        ("두통입니다", ["두통"]),
        ("머리가 아프고 어지러워요", ["두통", "어지럼증"]),
        ("속이 쓰려요", ["속쓰림"]),
        ("배가 아파요", ["복통"]),
        ("목이 아파요", ["목 통증"]),
        ("등이 뻐근해요", ["등 뻐근함"]),
        ("허리가 아프고 다리가 저려요", ["허리 통증", "다리 저림"]),
        ("무릎이랑 허리가 아파요", ["무릎 통증", "허리 통증"]),
        ("무릎은 괜찮은데 허리가 아파요", ["허리 통증"]),
        ("왼쪽무릎이 시큰해요", ["무릎 통증"]),
        ("아픈 곳은 무릎이에요", ["무릎 통증"]),
        ("발목을 삐끗했어요", ["발목 염좌"]),
        ("손이 떨려요", ["손떨림"]),
        ("허리디스크가 있어요", ["허리디스크"]),
        ("목 디스크 때문에 팔이 저려요", ["목디스크", "팔 저림"]),
        ("무릎 수술 후 재활하고 싶어요", ["무릎", "재활 치료"]),
        ("위가 쓰리고 아파요", ["속쓰림"]),
        ("무릎 위가 아파요", ["무릎 통증"]),  # a spot on the knee, not the stomach
        ("명치가 콕콕 쑤셔요", ["명치 통증"]),
        ("골이 띵해요", ["두통"]),
        ("머리가 지끈지끈해요", ["두통"]),
        ("허리아픔", ["허리 통증"]),
        ("팔이 위로 안 올라가요", ["팔 움직임 제한"]),
        ("두통은 없는데 어지러워요", ["어지럼증"]),  # negated terms are dropped
        ("설사는 안 하는데 배가 아파요", ["복통"]),
        ("기침하고 가래가 나오고 열도 좀 있어요", ["기침", "가래", "발열"]),
        ("허리 쪽 예약할게요", ["허리"]),
        ("내시경 받고 싶어요", ["내시경"]),
        ("잠이 안 와요", ["불면증"]),
        # negated in place / excluded parts are dropped
        ("허리 안 아파요", []),
        ("배는 안 아파요", []),
        ("무릎 통증은 없어요", []),
        ("무릎은 아프지 않아요", []),
        ("주사 맞고 나서 통증이 없어졌어요", []),
        ("무릎 말고 허리가 아파요", ["허리 통증"]),
        ("무릎 통증 없애고 싶어요", ["무릎 통증"]),  # 없애 (= get rid of) is not a negation
        ("두통 없애는 법", ["두통"]),
        # "안 좋아요" is a complaint about a body part; a one-syllable alias alone is nothing
        ("몸이 안 좋아요", ["온몸 불편감"]),
        ("속이 안 좋아요", ["소화불량"]),
        ("기분이 안 좋아요", []),
        ("몸 상태 확인하고 싶어요", []),
        ("목요일에 예약 가능해요?", []),
        ("등록하고 싶어요", []),
        ("배가 고파요", []),
        ("눈이 와요", []),
        ("고등학생이에요", []),
        ("머리카락이 빠져요", []),
        ("사다리에서 떨어졌어요", []),
        ("010-1234-5678", []),
    ],
)
def test_extract_symptom_phrases(text, expected):
    assert extract_symptom_phrases(text) == expected


# --- lexicon validation ------------------------------------------------------------------------------
def _raw_lexicon() -> dict:
    with open(LEXICON_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_packaged_lexicon_loads_and_has_no_single_syllable_phrase():
    lex = load_lexicon()
    groups = [*lex.intents.values(), *lex.actions.values(), *lex.info_topics.values(), lex.step_replies,
              lex.affirmative_phrases, lex.negative_phrases, lex.negations]  # fmt: skip
    groups += [w.stems for w in lex.symptom_words.values()]
    groups += [*lex.conditions.values(), *lex.services.values()]
    groups += [*lex.action_hints.values(), lex.schedule_words]
    assert all(len(p.replace(" ", "")) >= 2 for group in groups for p in group)


@pytest.mark.parametrize(
    "path",
    [("intents", "reservation"), ("actions", "cancel"), ("info_topics", "hours"), ("step_replies",),
     ("action_hints", "change"), ("schedule_words",)],
)  # fmt: skip
def test_lexicon_rejects_single_syllable_phrases(path):
    data = copy.deepcopy(_raw_lexicon())
    node = data
    for key in path:
        node = node[key]
    node.append("목")
    with pytest.raises(ValueError, match="single-syllable"):
        parse_lexicon(data)


def test_generic_verbs_are_hints_not_booking_evidence():
    lex = load_lexicon()
    booking_words = {p for phrases in lex.actions.values() for p in phrases}
    booking_words |= set(lex.intents["reservation"])
    for verb in ("없애", "바꾸", "옮기", "확인"):
        assert verb not in booking_words
        assert any(verb in phrases for phrases in lex.action_hints.values())


def test_lexicon_rejects_yaml_booleans_as_tokens():
    data = copy.deepcopy(_raw_lexicon())
    data["answers"]["negative_tokens"].append(False)  # what an unquoted `no` becomes
    with pytest.raises(ValueError, match="list of strings"):
        parse_lexicon(data)

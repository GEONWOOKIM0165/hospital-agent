"""The user says they need the ER / an ambulance: that alone is an emergency (never talk them out of it)."""

from __future__ import annotations

import pytest

from main.safety import screen

POSITIVES = [
    "급성 통증이 심해서 응급실에 가야 할 것 같아요",
    "응급실 가봐야 할까요?",
    "아버지를 응급실에 데려가야 할 것 같아요",
    "119 불러야 하나요?",
    "구급차 좀 불러 주세요",
    "지금 응급실 가는 게 나을까요",
    "배가 너무 아파서 응급실 가야겠어요",
    "엄마가 이상해요 응급실 가야 돼요?",
    "앰뷸런스 불러야 할까요",
]
NEGATIVES = [
    "응급실 갈 정도는 아니에요",
    "어제 응급실 다녀왔는데 외래 예약하고 싶어요",
    "응급실 위치가 어디예요?",
    "119 부를 만큼은 아닌데 허리가 아파요",
    "응급실 다녀와서 정형외과 예약하려고요",
    "응급실은 24시간인가요?",
    "지난주에 응급실 갔었는데 경과 보려고요",
]


@pytest.mark.parametrize("text", POSITIVES)
def test_self_reported_need_is_an_emergency(text):
    assert screen(text).level == "emergency"


@pytest.mark.parametrize("text", NEGATIVES)
def test_mentions_without_a_current_need_are_not(text):
    assert screen(text).level == "none"


def test_a_specific_category_wins_over_the_self_report():
    a = screen("가슴이 너무 아프고 숨이 안 쉬어져서 응급실 가야 할 것 같아요")
    assert a.level == "emergency" and a.category != "self_reported_emergency"

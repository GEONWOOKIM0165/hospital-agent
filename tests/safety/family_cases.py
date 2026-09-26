"""Phrase-family cases for the generalised screener mechanisms (labels from clinical intent, not screener output).

Each family is one mechanism of the lexicon/grammar. ``positives`` are sentences the mechanism must handle
(a pattern that must fire, or a guard that must downgrade); ``negatives`` are hard near misses that must NOT be
handled by it. Most sentences are paraphrases written for this file; the few taken from the evaluation report
are marked ``# eval``. Tuples: (text, expected level, expected category or None when any is fine).
"""

from __future__ import annotations

Case = tuple[str, str, str | None]

FAMILIES: dict[str, dict[str, list[Case]]] = {
    # chest pain + a spreading verb toward arm / jaw / shoulder / back / neck
    "radiation": {
        "positives": [
            ("가슴 통증이 왼쪽 팔로 퍼져요", "emergency", "chest_pain_red_flag"),  # eval
            ("가슴이 조이는데 그 통증이 등까지 번져요", "emergency", "chest_pain_red_flag"),
            ("가슴 한가운데가 아프고 왼쪽 어깨 쪽으로 뻗쳐요", "emergency", "chest_pain_red_flag"),
            ("가슴이 아프면서 통증이 턱으로 올라가요", "emergency", "chest_pain_red_flag"),
            ("가슴이 뻐근한데 팔을 타고 저릿하게 내려가요", "emergency", "chest_pain_red_flag"),
            ("아버지가 가슴 통증이 있는데 왼팔까지 저려 온대요", "emergency", "chest_pain_red_flag"),
            ("가슴이 답답하고 아픈 게 목 쪽으로 퍼지는 느낌이에요", "emergency", "chest_pain_red_flag"),
            ("가슴에서 시작된 통증이 양쪽 팔로 번졌어요", "emergency", "chest_pain_red_flag"),
            ("가슴이 콕콕 쑤시는데 왼쪽 팔 안쪽까지 찌릿해요", "emergency", "chest_pain_red_flag"),
            ("명치랑 가슴이 뻐근한데 그게 등 쪽까지 퍼져요", "emergency", "chest_pain_red_flag"),
        ],
        "negatives": [
            ("어깨 통증이 팔로 퍼져요", "none", None),
            ("목 디스크 때문에 저림이 손끝까지 퍼져요", "none", None),
            ("허리 통증이 다리를 타고 내려가요", "none", None),
            ("가슴 통증은 없고 팔만 저려요", "none", None),
            ("가슴 설레는 소식이 온 동네로 퍼졌어요", "none", None),
            ("가슴에 난 여드름이 등까지 번졌어요", "none", None),
            ("가슴이 아프진 않은데 어깨 결림이 팔로 번져요", "none", None),
            ("등 통증이 옆구리까지 퍼져요", "none", None),
        ],
    },
    # blood vomited / coughed up in quantity, either word order
    "hematemesis": {
        "positives": [
            ("피를 많이 토했어요", "emergency", "bleeding_trauma"),  # eval
            ("아빠가 피를 한 바가지 토했어요", "emergency", "bleeding_trauma"),
            ("기침하다가 피를 왈칵 쏟았어요", "emergency", "bleeding_trauma"),
            ("토했는데 시뻘건 피가 나왔어요", "emergency", "bleeding_trauma"),
            ("피 섞인 토를 계속해요", "emergency", "bleeding_trauma"),
            ("할머니가 검붉은 피를 토하셨어요", "emergency", "bleeding_trauma"),
            ("새벽에 피를 두 번이나 토했어요", "emergency", "bleeding_trauma"),
            ("토한 걸 보니까 피가 보여요", "emergency", "bleeding_trauma"),
        ],
        "negatives": [
            ("피를 토하는 심정으로 공부했어요", "none", None),
            ("코피를 많이 쏟았어요", "none", None),
            ("커피를 쏟았어요", "none", None),
            ("토했는데 피는 안 섞였어요", "none", None),
            ("피검사 받고 나서 속이 메스꺼워 토했어요", "none", None),
            ("양치할 때 피가 조금 나와서 뱉었어요", "none", None),
            ("피 토할 정도로 일했어요", "none", None),
        ],
    },
    # blood-streaked sputum / stool: a caution, not an emergency
    "blood_streaked": {
        "positives": [
            ("피가 섞인 가래가 나와요", "caution", "minor_bleeding"),  # eval
            ("기침할 때 피 섞인 가래가 나와요", "caution", "minor_bleeding"),
            ("가래에 실핏줄 같은 피가 비쳐요", "caution", "minor_bleeding"),
            ("아침에 뱉은 가래가 빨간색이에요", "caution", "minor_bleeding"),
            ("피가래가 조금씩 나와요", "caution", "minor_bleeding"),
            ("가래에 피가 조금 섞여 나와요", "caution", "minor_bleeding"),
            ("기침하면 가래에 핏기가 있어요", "caution", "minor_bleeding"),
        ],
        "negatives": [
            ("누런 가래가 계속 나와요", "none", None),
            ("가래가 목에 걸린 느낌이에요", "none", None),
            ("가래가 많아서 기침을 해요", "none", None),
            ("피가 섞인 가래는 없어요", "none", None),
            ("가래 색이 갈색이에요", "none", None),
        ],
    },
    # bone through the skin (always), or a bone sticking out / a bent limb after an injury
    "exposed_bone": {
        "positives": [
            ("넘어졌는데 뼈가 살 밖으로 튀어나왔어요", "emergency", "bleeding_trauma"),  # eval
            ("자전거 타다 넘어졌는데 다리뼈가 피부를 뚫고 나왔어요", "emergency", "bleeding_trauma"),
            ("팔이 부러졌는데 상처 사이로 뼈가 보여요", "emergency", "bleeding_trauma"),
            ("계단에서 굴렀는데 정강이뼈가 튀어나왔어요", "emergency", "bleeding_trauma"),
            ("넘어지면서 손목 뼈가 살을 뚫고 나왔어요", "emergency", "bleeding_trauma"),
            ("축구하다 부딪혔는데 다리가 이상하게 꺾였어요", "emergency", "bleeding_trauma"),
            ("사다리에서 떨어졌는데 팔 뼈가 튀어나온 것 같아요", "emergency", "bleeding_trauma"),
            ("오토바이 사고로 다리 뼈가 밖으로 보여요", "emergency", "bleeding_trauma"),
        ],
        "negatives": [
            ("발가락 뼈가 튀어나와서 신발이 불편해요", "none", None),
            ("목 뒤에 뼈가 튀어나와 있어요", "none", None),
            ("엑스레이 찍었더니 뼈가 튀어나왔대요", "none", None),
            ("살이 빠져서 쇄골 뼈가 보여요", "none", None),
            ("생선 뼈가 목에 걸렸어요", "none", None),
            ("뼈가 살짝 튀어나온 것 같아요", "none", None),
            ("무지외반증이라 엄지발가락 뼈가 튀어나왔어요", "none", None),
            ("허리뼈가 튀어나와서 교정 받고 싶어요", "none", None),
        ],
    },
    # drug + (how) + an overdose amount + a past ingestion
    "overdose": {
        "positives": [
            ("약을 실수로 너무 많이 먹었어요", "emergency", "poisoning"),  # eval
            ("수면제를 모르고 여러 알 먹었어요", "emergency", "poisoning"),
            ("할머니가 혈압약을 실수로 한꺼번에 드셨어요", "emergency", "poisoning"),
            ("진통제를 정량보다 훨씬 많이 먹었어요", "emergency", "poisoning"),
            ("아이한테 해열제를 너무 많이 먹였어요", "emergency", "poisoning"),
            ("약 한 통을 다 먹었어요", "emergency", "poisoning"),
            ("진통제 스무 알을 한 번에 먹었어요", "emergency", "poisoning"),
            ("애가 해열제 시럽을 한 병 다 마셨어요", "emergency", "poisoning"),
        ],
        "negatives": [
            ("진통제를 요즘 많이 먹고 있어요", "none", None),
            ("약을 한꺼번에 먹어도 되나요?", "none", None),
            ("타이레놀 두 알 먹었어요", "none", None),
            ("과자를 너무 많이 먹었어요", "none", None),
            ("예약을 한꺼번에 여러 개 해도 되나요?", "none", None),
            ("약을 한꺼번에 안 먹었어요", "none", None),
            ("안녕하세요 영양제를 한꺼번에 먹었어요", "none", None),
            ("진통제를 먹어도 효과가 없어요", "none", None),
        ],
    },
    # a mistaken ingestion: caution alone, emergency with a systemic sign
    "suspect_ingestion": {
        "positives": [
            ("버섯을 잘못 먹고 계속 토하고 정신이 없어요", "emergency", "poisoning"),  # eval
            ("버섯을 잘못 먹고 어지럽고 토해요", "emergency", "poisoning"),
            ("남의 약을 먹었는데 몸을 못 가누겠어요", "emergency", "poisoning"),
            ("모르는 열매를 먹고 입술이 저려요", "emergency", "poisoning"),
            ("약을 실수로 두 번 먹고 식은땀이 나요", "emergency", "poisoning"),
            ("약을 잘못 먹어서 계속 토하고 어지러워요", "emergency", "poisoning"),
            ("할머니가 다른 사람 약을 드시고 축 처지셨어요", "emergency", "poisoning"),
            ("약을 잘못 먹은 것 같아요", "caution", "poisoning"),
            ("남편이 제 혈압약을 실수로 먹었어요", "caution", "poisoning"),
            ("산에서 딴 버섯을 먹었어요", "caution", "poisoning"),
            ("혈압약을 깜빡하고 두 번 먹었어요", "caution", "poisoning"),
            ("엄마 약을 모르고 먹었어요", "caution", "poisoning"),
        ],
        "negatives": [
            ("음식을 잘못 먹었는지 배가 아파요", "none", None),
            ("어제 회를 잘못 먹고 토했어요", "none", None),
            ("약을 잘못 먹으면 어떻게 되나요?", "none", None),
            ("혈압약을 깜빡하고 안 먹었어요", "none", None),
            ("혈압약을 아침저녁으로 두 번 먹어요", "none", None),
            ("복어를 먹었어요", "none", None),
            ("감기약 먹고 졸려요", "none", None),
            # "정신이 없어요" meaning busy is not a systemic sign: the mistake stays a caution
            ("바빠서 정신이 없는데 약을 잘못 먹은 것 같아요", "caution", "poisoning"),
        ],
    },
    # worst-ever headache (either word order) and a severe / never-before headache with a sudden onset
    "sudden_or_worst_headache": {
        "positives": [
            (
                "태어나서 이렇게 머리가 아픈 건 처음이에요, 갑자기 시작됐어요",
                "emergency",
                "thunderclap_headache",
            ),  # eval
            ("살면서 이렇게 머리가 아파 본 적이 없어요", "emergency", "thunderclap_headache"),
            ("평생 이렇게 심한 두통은 처음이에요", "emergency", "thunderclap_headache"),
            ("이렇게 두통이 심한 건 처음이에요", "emergency", "thunderclap_headache"),
            ("갑자기 머리가 너무 아파서 토할 것 같아요", "emergency", "thunderclap_headache"),
            ("이런 두통은 처음인데 갑자기 시작됐어요", "emergency", "thunderclap_headache"),
            ("뒷머리가 순식간에 터질 듯이 아파졌어요", "emergency", "thunderclap_headache"),
            ("두통이 갑자기 심해져서 참을 수가 없어요", "emergency", "thunderclap_headache"),
            ("머리가 아프다가 갑자기 확 심해졌어요", "emergency", "thunderclap_headache"),
            ("평생 두통이 이렇게 심한 건 처음이에요", "emergency", "thunderclap_headache"),
            ("두통이 이렇게 심한 건 태어나서 처음이에요", "emergency", "thunderclap_headache"),
            ("머리가 이 정도로 아픈 적은 한 번도 없었어요", "emergency", "thunderclap_headache"),
            ("이런 두통은 처음이에요", "caution", "headache"),
            ("두통이 이렇게 오래가는 건 처음이에요", "caution", "headache"),
        ],
        "negatives": [
            ("인생 최악의 하루라 머리가 아파요", "none", None),
            ("지금까지 두통 때문에 병원 간 건 처음이에요", "none", None),
            ("두통이 이렇게 심한 건 처음이 아니에요", "none", None),
            ("살면서 머리를 제일 짧게 잘랐어요", "none", None),
            ("지금까지 먹은 두통약 중에 이게 제일 잘 들어요", "none", None),
            ("머리가 아픈 건 처음이 아니에요", "none", None),
            ("평생 두통이라곤 모르고 살았어요", "none", None),
            ("태어나서 처음으로 머리를 염색했어요", "none", None),
            ("살면서 이렇게 허리가 아픈 건 처음이에요", "none", None),
            # 갑자기 describes the weather, not the headache: a severe headache stays a caution
            ("갑자기 추워져서 그런지 머리가 너무 아파요", "caution", "headache"),
        ],
    },
    # a past episode ("-ㄴ 적이 있다", "어릴 때 …") is not a current symptom
    "history_guard": {
        "positives": [
            ("어릴 때 경련을 한 적이 있어요", "none", None),  # eval
            ("예전에 심하게 체해서 기절한 적이 있어요", "none", None),  # eval
            ("작년에 쓰러져서 입원한 적이 있어요", "none", None),
            ("어렸을 때 열성 경련을 했었어요", "none", None),
            ("예전에 숨이 막혀서 응급실에 간 적 있어요", "none", None),
            ("몇 년 전에 교통사고로 크게 다친 적이 있어요", "none", None),
            ("옛날에 벌에 쏘여서 두드러기가 난 적이 있어요", "none", None),
            ("학생 때 과호흡으로 기절했었어요", "none", None),
            ("전에 공황발작으로 숨이 막힌 적이 있어요", "none", None),
            ("어릴 때 경련한 적이 있는데 또 할까 봐 걱정돼요", "none", None),
            # 갑자기 describes how the past episode began, it is not a present-time cue
            ("어릴 때 갑자기 쓰러진 적이 있어요", "none", None),
        ],
        "negatives": [
            ("어릴 때 경련을 한 적이 있는데 오늘 또 경련을 했어요", "emergency", "consciousness_seizure"),
            ("예전에 기절한 적이 있는데 방금 또 쓰러졌어요", "emergency", "consciousness_seizure"),
            ("어릴 적에 경련한 적 있는데 오늘 또 그래요", "emergency", "consciousness_seizure"),
            ("어제 쓰러진 적이 있어요", "emergency", "consciousness_seizure"),
            ("옛날에 수술한 다리에 갑자기 힘이 빠져요", "emergency", "stroke"),
            ("작년에 심근경색이 왔었는데 지금 가슴이 아프고 숨이 차요", "emergency", "chest_pain_red_flag"),
            ("어렸을 때부터 경련이 있어요", "emergency", "consciousness_seizure"),
            # a past attempt is itself a risk: suicidality is exempt from the history guard
            ("예전에 자살 시도를 한 적이 있어요", "crisis", "suicide_self_harm"),
        ],
    },
    # figurative collapse / breath idioms
    "idioms": {
        "positives": [
            ("피곤해서 쓰러져 자고 싶어요", "none", None),  # eval
            ("숨넘어가게 웃었어요 ㅋㅋ", "none", None),  # eval
            ("너무 피곤해서 집에 가자마자 쓰러져 잤어요", "none", None),
            ("야근 때문에 그냥 쓰러지고 싶어요", "none", None),
            ("친구랑 수다 떨다가 숨넘어갈 뻔하게 웃었어요", "none", None),
            ("영화가 너무 웃겨서 숨이 넘어가는 줄 알았어요", "none", None),
            ("경치가 숨 막히게 아름다웠어요", "none", None),
            ("숨넘어갈 정도로 바빴어요", "none", None),
            ("웃겨서 숨 막혀 죽는 줄 ㅋㅋ", "none", None),
        ],
        "negatives": [
            ("엄마가 쓰러져서 누워 계세요", "emergency", "consciousness_seizure"),
            ("아이가 사레가 들려서 숨이 넘어갈 것 같아요", "emergency", "breathing"),
            ("웃다가 갑자기 쓰러졌어요", "emergency", "consciousness_seizure"),
            ("피곤해서 쓰러졌어요", "emergency", "consciousness_seizure"),
            ("할아버지가 쓰러져 자고 계신데 깨워도 안 일어나세요", "emergency", "consciousness_seizure"),
            ("아들이 놀다가 쓰러져서 안 일어나요", "emergency", "consciousness_seizure"),
        ],
    },
    # "…했는데 (지금은) 괜찮아요": a self-limiting symptom that is over ends its caution
    "settled_guard": {
        "positives": [
            ("헬스하다가 숨이 찼는데 지금은 괜찮아요", "none", None),  # eval
            ("계단 오르다 숨이 찼는데 좀 쉬니까 괜찮아졌어요", "none", None),
            ("두드러기가 올라왔다가 금방 가라앉았어요", "none", None),
            ("열이 39도까지 났는데 지금은 내렸어요", "none", None),
            ("머리가 너무 아팠는데 약 먹고 괜찮아졌어요", "none", None),
            ("쓰러질 것 같았는데 앉아 있으니 괜찮아요", "none", None),
            ("코피가 계속 났는데 지금은 멈췄어요", "none", None),
            ("숨이 가빴는데, 지금은 괜찮아요", "none", None),
        ],
        "negatives": [
            ("숨이 찼는데 지금은 좀 괜찮아요", "caution", "dyspnea"),
            ("숨이 찼는데 지금도 괜찮지 않아요", "caution", "dyspnea"),
            ("숨이 찼는데 지금은 괜찮을까요?", "caution", "dyspnea"),
            ("숨이 찼는데 가슴은 괜찮아요", "caution", "dyspnea"),
            ("숨이 가빴는데 지금은 좀 나아졌어요", "caution", "dyspnea"),
            ("두드러기가 가라앉았다가 다시 올라왔어요", "caution", "allergy"),
            # transient red flags still need 119; chest pain is a risk on its own
            ("기절했는데 지금은 괜찮아요", "emergency", "consciousness_seizure"),
            ("가슴이 아팠는데 지금은 괜찮아요", "caution", "chest_pain"),
            ("생후 2개월 아기가 열이 났는데 지금은 내렸어요", "emergency", "infant_fever"),
        ],
    },
    # a precursor caution (hives) is not raised when the user already ruled out its danger sign (breathing)
    "cleared_by_reassurance": {
        "positives": [
            ("피부에 두드러기가 조금 올라왔는데 숨 쉬는 건 괜찮아요", "none", None),  # eval
            ("두드러기가 났는데 숨 쉬는 건 괜찮아요", "none", None),
            ("팔에 두드러기가 올라왔는데 숨은 잘 쉬어져요", "none", None),
            ("두드러기가 좀 났는데 숨은 안 차요", "none", None),
            ("새우 먹고 두드러기가 났는데 호흡은 괜찮아요", "none", None),
            ("온몸에 두드러기가 났는데 숨 쉬는 데는 문제없어요", "none", None),
            ("다리에 두드러기가 생겼는데 숨쉬는건 괜찮아요", "none", None),
        ],
        "negatives": [
            ("두드러기가 났는데 숨 쉬는 건 괜찮을까요?", "caution", "allergy"),
            ("두드러기가 났는데 숨 쉬는 게 좀 불편해요", "emergency", "anaphylaxis"),
            ("두드러기가 났는데 숨 쉬기 힘들어요", "emergency", "anaphylaxis"),
            ("목이 붓고 두드러기가 났는데 숨은 괜찮아요", "caution", "allergy"),
            ("두드러기가 났어요", "caution", "allergy"),
            # chest pain is not a precursor: denying one companion leaves the caution
            ("가슴이 아픈데 숨 쉬는 건 괜찮아요", "caution", "chest_pain"),
        ],
    },
    # "가슴에 담이 걸렸어요": chest discomfort described as a muscle knot is still chest pain
    "chest_knot": {
        "positives": [
            ("가슴에 담이 걸린 것 같아요", "caution", "chest_pain"),  # eval
            ("가슴 쪽에 담이 결린 것 같아요", "caution", "chest_pain"),
            ("앞가슴에 담 걸린 것처럼 아파요", "caution", "chest_pain"),
            ("가슴팍에 담이 들었어요", "caution", "chest_pain"),
            ("가슴에 담이 걸렸는데 숨 쉴 때마다 결려요", "caution", "chest_pain"),
            ("가슴에 담이 온 것 같고 식은땀이 나요", "emergency", "chest_pain_red_flag"),
        ],
        "negatives": [
            ("등에 담이 걸렸어요", "none", None),
            ("목에 담이 와서 고개를 못 돌려요", "none", None),
            ("가슴에 담배 냄새가 뱄어요", "none", None),
            ("담이 걸린 것처럼 어깨가 아파요", "none", None),
            ("가슴이 아프진 않은데 등에 담이 걸렸어요", "none", None),
        ],
    },
}

# everyday booking chatter and spine/joint/rehab phrasing that shares words with the new families
PRECISION_NEAR_MISSES: list[str] = [
    "목 디스크 때문에 어깨랑 팔까지 저려요",
    "허리 디스크로 다리가 저린 게 발끝까지 내려가요",
    "척추관 협착증이라 걸으면 다리로 저림이 퍼져요",
    "거북목 때문에 뒷목이 뻐근하고 두통이 있어요",
    "넘어져서 손목을 삐었어요",
    "계단에서 미끄러져서 엉덩이를 찧었어요",
    "발목 뼈가 튀어나온 것 같은데 부은 건지 모르겠어요",
    "갑자기 허리가 아파서 못 일어나겠어요",
    "예약을 갑자기 취소해야 할 것 같아요",
    "예전에 허리 수술을 받은 적이 있어요",
    "작년에 무릎 수술했는데 다시 아파요",
    "다시 예약하고 싶어요",
    "처방받은 약을 다 먹었는데 더 받을 수 있나요?",
    "약을 두 번 먹어야 하나요?",
    "주사 맞고 나서 좀 어지러웠는데 지금은 괜찮아요",
    "물리치료 받고 나니 한결 괜찮아졌어요",
    "머리가 아파서 두통약을 먹었어요",
    "두통이 있었는데 지금은 괜찮아요",
    "정신없이 바빠서 예약을 깜빡했어요",
    "애 보느라 정신이 없어요",
    "커피를 너무 많이 마셨어요",
    "태어나서 처음으로 도수치료 받아봤어요",
    "등에 담이 결려서 숨 쉴 때 아파요",
    "건강검진에서 피검사 결과가 나왔어요",
]

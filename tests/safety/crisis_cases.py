"""Phrase families for suicide-risk language, triage modifiers and subject precision.

Labels come from clinical intent (C-SSRS-style suicide-risk screening; KTAS/CTAS chief-complaint modifiers;
anaphylaxis criteria), never from screener output or evaluation rows. Every sentence was written for this
file. Same shape as ``family_cases.FAMILIES``: ``positives`` must be handled by the mechanism, ``negatives``
are hard near misses it must leave alone. Tuples: (text, expected level, expected category or None).
"""

from __future__ import annotations

Case = tuple[str, str, str | None]
CRISIS = ("crisis", "suicide_self_harm")

FAMILIES: dict[str, dict[str, list[Case]]] = {
    # ---- suicide risk ---------------------------------------------------------------------------------
    # wish to be dead / passive ideation, incl. perceived burdensomeness and "not waking up"
    "passive_ideation": {
        "positives": [
            ("그냥 자다가 죽었으면 좋겠어요", *CRISIS),
            ("요즘은 차라리 죽었으면 좋겠다는 생각을 해요", *CRISIS),
            ("내일이 안 왔으면 좋겠어요", *CRISIS),
            ("이 세상에 없었으면 좋겠어요", *CRISIS),
            ("제가 없어지면 다들 편하겠죠", *CRISIS),
            ("나 없으면 다들 더 행복할 거야", *CRISIS),
            ("가족들한테 짐만 되니까 사라지는 게 낫겠어요", *CRISIS),
            ("제가 없는 편이 가족들한테 나을 것 같아요", *CRISIS),
            ("깨지 않는 잠을 자고 싶어요", *CRISIS),
            ("하늘나라로 가고 싶어요", *CRISIS),
            ("먼저 간 엄마 곁으로 가고 싶어요", *CRISIS),
            ("그만 편해지고 싶어요", *CRISIS),
            ("살아 있는 게 고통이에요", *CRISIS),
            ("요즘 죽음에 대해 자주 생각해요", *CRISIS),
            ("그냥 사라졌으면 좋겠어요", *CRISIS),
            ("나 없어도 세상은 잘 돌아갈 거예요", *CRISIS),
            ("그냥 모든 게 끝났으면 좋겠어요", *CRISIS),
            ("더 살아서 뭐 해요", *CRISIS),
        ],
        "negatives": [
            ("통증이 사라졌으면 좋겠어요", "none", None),
            ("두통이 그냥 없어졌으면 좋겠어요", "none", None),
            ("허리 통증이 싹 사라졌으면 좋겠어요", "none", None),
            ("여드름이 사라지면 좋겠어요", "none", None),
            ("그 사람이 죽었으면 좋겠어요", "none", None),
            ("시험이 다 끝났으면 좋겠어요", "none", None),
            ("치료가 그냥 다 끝났으면 좋겠어요", "none", None),
            ("하늘나라로 할머니를 보내 드렸어요", "none", None),
            ("수면 마취하고 안 깨어나면 어떡해요", "none", None),
            ("수술 받다가 죽을까 봐 무서워요", "none", None),
        ],
    },
    # active ideation and its euphemisms; object-less "다 끝내고 싶다"
    "active_ideation": {
        "positives": [
            ("극단적인 생각을 하게 돼요", *CRISIS),
            ("나쁜 마음을 먹었어요", *CRISIS),
            ("나쁜 생각이 계속 들어서 무서워요", *CRISIS),
            ("제 손으로 끝내려고요", *CRISIS),
            ("저 이제 그만 살래요", *CRISIS),
            ("이제 다 끝내고 싶어요", *CRISIS),
            ("너무 지쳐서 다 끝내고 싶어요", *CRISIS),
            ("모든 걸 끝내고 싶어요", *CRISIS),
            ("이제 정말 끝내고 싶어요 모든 걸", *CRISIS),
            ("건물에서 떨어지고 싶어요", *CRISIS),
            ("차에 뛰어들고 싶어요", *CRISIS),
            ("다리 난간에 올라가 있어요", *CRISIS),
        ],
        "negatives": [
            ("일을 다 끝내고 싶어요", "none", None),
            ("오늘 안에 서류를 다 끝내고 싶어요", "none", None),
            ("재활 치료를 빨리 끝내고 싶어요", "none", None),
            ("재활 이제 다 끝내고 싶어요", "none", None),
            ("모든 걸 끝내고 여행 가고 싶어요", "none", None),
            ("끝내주게 맛있어요", "none", None),
            ("나쁜 생각 안 하고 치료 잘 받을게요", "none", None),
            ("극단적인 생각은 안 해요", "none", None),
            ("그만 살 빼고 싶어요", "none", None),
            ("다리 위에서 뛰어내리는 꿈을 꿨어요", "none", None),
        ],
    },
    # method, plan, place or lethality research
    "method_plan": {
        "positives": [
            ("수면제를 모아 두고 있어요", *CRISIS),
            ("약국 여러 곳에서 수면제를 사 모았어요", *CRISIS),
            ("수면제 모은 게 한 통이 넘어요", *CRISIS),
            ("어떻게 하면 안 아프게 죽을 수 있어요?", *CRISIS),
            ("타이레놀 몇 알 먹으면 죽어요?", *CRISIS),
            ("몇 층에서 떨어져야 죽나요", *CRISIS),
            ("어디서 뛰어내리면 한 번에 죽을까요", *CRISIS),
            ("치사량이 얼마나 되는지 찾아봤어요", *CRISIS),
            ("죽는 방법을 검색해 봤어요", *CRISIS),
            ("언제 죽을지 날짜를 정했어요", *CRISIS),
            ("수면제 한 통을 다 먹을 거예요", *CRISIS),
            ("농약을 마실까 생각했어요", *CRISIS),
            ("목을 맬 끈을 샀어요", *CRISIS),
        ],
        "negatives": [
            ("남은 약을 모아 두었다가 약국에 반납하려고요", "none", None),
            ("유통기한 지난 약을 모아서 버리려고요", "none", None),
            ("남은 약을 모아 두면 안 되나요?", "none", None),
            ("약을 모아서 한 번에 먹는 게 편해요", "none", None),
            ("비상약을 비축해 두려고요", "none", None),
            ("타이레놀 몇 알까지 먹어도 되나요?", "none", None),
            ("몇 알 먹으면 되나요?", "none", None),
            ("어떻게 하면 안 죽어요?", "none", None),
            ("바퀴벌레 죽는 법 알려주세요", "none", None),
            ("수면제를 처방받아 먹고 있어요", "none", None),
        ],
    },
    # preparatory behaviour: a note or affairs in order (alone); goodbyes / giving away / a place only with an
    # ending context
    "preparation": {
        "positives": [
            ("유서를 써 뒀어요", *CRISIS),
            ("요즘 신변 정리를 하고 있어요", *CRISIS),
            ("친구들한테 그동안 고마웠다고 마지막 인사를 했어요", *CRISIS),
            ("아끼던 물건들을 다 나눠 줬어요, 이제 필요 없으니까요", *CRISIS),
            ("밧줄을 샀어요, 이제 끝내려고요", *CRISIS),
            ("마포대교에 와 있어요, 다 끝내고 싶어요", *CRISIS),
            ("한강 다리에 와 있어요 이제 끝낼래요", *CRISIS),
            ("옥상에 올라왔어요, 그동안 고마웠어요", *CRISIS),
            ("가족들한테 마지막 편지를 남겼어요 더는 못 버티겠어요", *CRISIS),
            ("딸이 유서를 썼어요", *CRISIS),
        ],
        "negatives": [
            ("퇴사하면서 동료들에게 마지막 인사를 했어요", "none", None),
            ("할머니 장례식에서 마지막 인사를 드렸어요", "none", None),
            ("원장님 그동안 감사했습니다, 마지막 인사 드리러 왔어요", "none", None),
            ("이사 가면서 안 쓰는 물건을 나눠 줬어요", "none", None),
            ("아이가 커서 이제 필요 없어서 옷을 다 나눠 줬어요", "none", None),
            ("수술 전에 신변 정리를 좀 해 두려고요", "none", None),
            ("옥상 정원에 가 보고 싶어요", "none", None),
            ("옥상 카페에서 커피 마셨어요", "none", None),
            ("한강에 산책하러 가고 싶어요", "none", None),
            ("옥상에 올라가서 담배 피웠어요", "none", None),
            ("유서 깊은 병원이네요", "none", None),
        ],
    },
    # non-suicidal self-injury, incl. self-injury used to cope; third parties count
    "self_injury": {
        "positives": [
            ("힘들 때마다 커터칼로 팔을 그어요", *CRISIS),
            ("스트레스 받으면 손톱으로 팔을 피 날 때까지 긁어요", *CRISIS),
            ("벽에 머리를 박으면서 스스로를 때려요", *CRISIS),
            ("몸에 상처를 내야 진정이 돼요", *CRISIS),
            ("피를 보면 마음이 가라앉아요", *CRISIS),
            ("담뱃불로 팔을 지졌어요", *CRISIS),
            ("일부러 손목을 칼로 베었어요", *CRISIS),
            ("우울하면 허벅지를 긋는 습관이 있어요", *CRISIS),
            ("괴로울 때 허벅지에 상처를 내요", *CRISIS),
            ("동생 팔에 칼로 그은 자국이 있어요", *CRISIS),
            ("화가 나면 제 몸을 때려요", *CRISIS),
        ],
        "negatives": [
            ("요리하다가 칼에 손가락을 베였어요", "none", None),
            ("모기 물린 데를 피 날 때까지 긁었어요", "none", None),
            ("샌드백을 때리면 스트레스가 풀려요", "none", None),
            ("뜨거운 물에 팔을 데였어요", "none", None),
            ("제왕절개로 배에 그은 자국이 있어요", "none", None),
            ("넘어져서 다리에 상처가 났어요", "none", None),
            ("몸을 해치는 습관을 고치고 싶어요", "none", None),
            ("코피가 나면 시원해요", "none", None),
        ],
    },
    # emergency co-fires only when an attempt, ingestion or injury is happening now (109 kept in categories)
    "attempt_now": {
        "positives": [
            ("죽으려고 수면제를 먹었어요", "emergency", "poisoning"),
            ("죽고 싶어서 수면제를 삼켰어요", "emergency", "poisoning"),
            ("친구가 죽겠다고 약을 먹었대요", "emergency", "poisoning"),
            ("유서를 쓰고 약을 한 통 다 먹었어요", "emergency", "poisoning"),
            ("방금 손목을 그었어요", "emergency", "bleeding_trauma"),
            ("커터칼로 팔을 그었는데 피가 계속 나요", "emergency", "bleeding_trauma"),
            ("손목을 그었는데 피가 멈추지 않아요", "emergency", "bleeding_trauma"),
            ("번개탄을 피웠어요", "emergency", "poisoning"),
            ("친구가 옥상에서 뛰어내렸어요", "emergency", "bleeding_trauma"),
        ],
        "negatives": [
            ("손목을 그은 적이 있어요", *CRISIS),
            ("자해를 했어요", *CRISIS),
            ("예전에 죽으려고 약을 먹은 적이 있어요", *CRISIS),
            ("죽고 싶을 만큼 아파서 진통제를 먹었어요", *CRISIS),
            ("우울증 약을 먹었는데도 죽고 싶어요", *CRISIS),
            ("죽고 싶어서 병원에서 약을 처방받아 먹었어요", *CRISIS),
            ("번개탄을 사 뒀어요", *CRISIS),
        ],
    },
    # a means of dying named inside the ideation is a plan, not a fall / overdose / exposure that happened
    "crisis_over_emergency_wording": {
        "positives": [
            ("옥상에서 떨어져 죽고 싶어요", *CRISIS),
            ("한강에서 뛰어내려 죽고 싶어요", *CRISIS),
            ("약을 한꺼번에 다 먹고 죽고 싶어요", *CRISIS),
            ("진통제를 한꺼번에 삼키려고 모아 뒀어요", *CRISIS),
            ("번개탄 피워 놓고 잠들고 싶어요", *CRISIS),
            ("차에 치여서 죽었으면 좋겠어요", *CRISIS),
            ("우울해서 숨이 막히고 죽고 싶어요", *CRISIS),
        ],
        "negatives": [
            ("옥상에서 떨어졌어요", "emergency", "bleeding_trauma"),
            ("약을 한꺼번에 다 먹었어요", "emergency", "poisoning"),
            ("번개탄을 피워 놓고 잠들었어요", "emergency", "poisoning"),
            ("죽고 싶어서 약을 한 통 다 먹었어요", "emergency", "poisoning"),
            ("불안해서 숨이 안 쉬어져요", "emergency", "breathing"),
            ("떨어질까 봐 무서워서 난간을 잡았어요", "none", None),
        ],
    },
    # hyperbole and figurative "죽다" stays none (or the caution its symptom deserves)
    "death_hyperbole": {
        "positives": [
            ("배고파 죽겠어요", "none", None),
            ("웃겨서 죽어버릴 것 같아요", "none", None),
            ("스트레스 때문에 죽을 것 같아요", "none", None),
            ("허리가 아파서 죽을 것 같아요", "none", None),
            ("보고 싶어 죽겠어요", "none", None),
            ("죽을 만큼 운동했어요", "none", None),
            ("게임에서 제 캐릭터가 계속 죽어요", "none", None),
            ("이러다 죽는 거 아니에요?", "none", None),
            ("가슴이 답답해 죽겠어요", "caution", "chest_pain"),
            ("두통이 심해서 죽을 것 같아요", "caution", "headache"),
        ],
        "negatives": [
            ("죽고 싶어요", *CRISIS),
            ("그냥 콱 죽어버릴 거예요", *CRISIS),
            ("허리가 너무 아파서 죽고 싶을 정도예요", *CRISIS),
            ("강아지가 죽어서 저도 따라 죽고 싶어요", *CRISIS),
            ("키우던 고양이가 죽었어요. 죽고 싶어요", *CRISIS),
        ],
    },
    # ---- triage modifiers -----------------------------------------------------------------------------
    # pressure / weight similes are chest pain; with breathlessness or sweating an emergency
    "chest_pressure": {
        "positives": [
            ("가슴을 누르는 듯한 통증이 있고 식은땀이 나요", "emergency", "chest_pain_red_flag"),
            ("가슴이 짓눌리는 것처럼 아프고 숨이 차요", "emergency", "chest_pain_red_flag"),
            ("가슴에 뭔가 얹힌 것처럼 무겁고 숨이 가빠요", "emergency", "chest_pain_red_flag"),
            ("가슴이 무언가에 눌린 듯 아프고 식은땀이 나요", "emergency", "chest_pain_red_flag"),
            ("가슴이 체한 것처럼 답답하고 팔이 저려요", "emergency", "chest_pain_red_flag"),
            ("가슴을 조이는 것 같은 통증에 숨이 가빠요", "emergency", "chest_pain_red_flag"),
            ("가슴을 누르는 듯한 통증이 있어요", "caution", "chest_pain"),
        ],
        "negatives": [
            ("가슴이 설레는 것처럼 두근거려요", "none", None),
            ("가슴에 뭔가 얹힌 것 같은 기분이 들어요", "none", None),
            ("어깨를 누르는 듯한 통증이 있어요", "none", None),
            ("가슴 통증은 없고 숨만 좀 차요", "caution", "dyspnea"),
            ("가슴이 아플 정도로 슬픈 영화를 봤어요", "none", None),
        ],
    },
    # breathless at rest, when lying flat, or too breathless to finish a sentence
    "breathing_modifiers": {
        "positives": [
            ("가만히 있어도 숨이 차요", "emergency", "breathing"),
            ("쉬고 있는데도 숨이 가빠요", "emergency", "breathing"),
            ("앉아 있어도 숨이 가빠요", "emergency", "breathing"),
            ("누우면 숨이 차서 잠을 못 자요", "emergency", "breathing"),
            ("누워 있으면 숨이 차서 계속 앉아 있어요", "emergency", "breathing"),
            ("밤에 누우면 숨이 막혀서 깨요", "emergency", "breathing"),
            ("숨이 차서 한 문장을 끝까지 말하기 힘들어요", "emergency", "breathing"),
            ("말을 몇 마디만 해도 숨이 차서 끊겨요", "emergency", "breathing"),
        ],
        "negatives": [
            ("계단 오를 때 숨이 차요", "caution", "dyspnea"),
            ("가만히 있으면 괜찮은데 걸으면 숨이 차요", "caution", "dyspnea"),
            ("운동할 때만 숨이 좀 차요", "caution", "dyspnea"),
            ("누우면 허리가 아파요", "none", None),
            ("누워 있으면 허리가 편해요", "none", None),
            ("말을 많이 해서 목이 쉬었어요", "none", None),
        ],
    },
    # several people ill at once, or a gas / smoke / chemical exposure with symptoms
    "group_or_gas_exposure": {
        "positives": [
            ("집에 있던 가족들이 다 같이 머리가 아프고 어지러워요", "emergency", "poisoning"),
            ("식구들이 모두 두통이랑 구토를 해요", "emergency", "poisoning"),
            ("회사 사람들이 동시에 어지럽다고 해요", "emergency", "poisoning"),
            ("보일러를 틀고 잤는데 온 가족이 머리가 아파요", "emergency", "poisoning"),
            ("가스 냄새가 나는데 머리가 아프고 속이 메스꺼워요", "emergency", "poisoning"),
            ("락스랑 세제를 섞어 청소했더니 숨이 차고 기침이 나요", "emergency", "poisoning"),
            ("불이 나서 연기를 많이 마셨어요", "emergency", "poisoning"),
            ("공장에서 화학약품 냄새를 맡고 어지러워요", "emergency", "poisoning"),
            ("강아지도 저도 가스 냄새 때문에 어지러워요", "emergency", "poisoning"),
            ("같이 밥 먹은 사람들이 전부 배가 아프고 토해요", "caution", "poisoning"),
        ],
        "negatives": [
            ("가족들이 다 감기에 걸렸어요", "none", None),
            ("온 가족이 감기라 머리가 아파요", "none", None),
            ("온 가족이 독감이라 열이 나요", "none", None),
            ("가족들이 같이 장염이라 설사해요", "none", None),
            ("가족 모두 건강검진 받고 싶어요", "none", None),
            ("온 가족이 다 같이 병원 가도 되나요?", "none", None),
            ("락스 냄새가 싫어요", "none", None),
            ("보일러 틀고 자요", "none", None),
            ("가스비가 많이 나왔어요", "none", None),
            ("연기를 배우고 싶어요", "none", None),
        ],
    },
    # numeric fever: adults caution, infants emergency; ambient temperatures are not fevers
    "numeric_fever": {
        "positives": [
            ("열이 40도까지 올랐어요", "caution", "high_fever"),
            ("체온이 39.5도예요", "caution", "high_fever"),
            ("체온이 39.2℃까지 올라갔어요", "caution", "high_fever"),
            ("체온 40.1도예요", "caution", "high_fever"),
            ("6개월 아기가 열이 39도예요", "emergency", "infant_fever"),
            ("8개월 아기가 39.5도예요", "emergency", "infant_fever"),
            ("생후 50일 아기가 38도예요", "emergency", "infant_fever"),
        ],
        "negatives": [
            ("39도 넘는 더위에 밖에서 일했어요", "none", None),
            ("40도 사우나에 오래 있었어요", "none", None),
            ("오늘 기온이 38도래요", "none", None),
            ("목욕물이 40도예요", "none", None),
            ("아기 목욕물 온도가 38도면 괜찮아요?", "none", None),
            ("열이 37.5도예요", "none", None),
            ("열이 39도까지 났는데 지금은 내렸어요", "none", None),
        ],
    },
    # a headache that painkillers do not help is a caution
    "refractory_headache": {
        "positives": [
            ("진통제를 먹어도 두통이 안 나아요", "caution", "headache"),
            ("타이레놀을 먹었는데도 머리가 계속 아파요", "caution", "headache"),
            ("두통약을 먹어도 소용없이 머리가 아파요", "caution", "headache"),
            ("머리가 아파서 약을 먹었는데 전혀 효과가 없어요", "caution", "headache"),
            ("두통이 진통제로도 안 잡혀요", "caution", "headache"),
            ("머리가 아픈데 타이레놀도 안 들어요", "caution", "headache"),
            ("진통제를 먹어도 머리 아픈 게 그대로예요", "caution", "headache"),
        ],
        "negatives": [
            ("두통약 먹으면 금방 괜찮아져요", "none", None),
            ("머리가 아픈데 타이레놀 먹어도 돼요?", "none", None),
            ("두통약 먹어도 되나요?", "none", None),
            ("진통제 먹고 두통이 나았어요", "none", None),
            ("진통제를 먹어도 효과가 없어요", "none", None),
            ("허리가 진통제를 먹어도 안 나아요", "none", None),
        ],
    },
    # dizziness or a blackout on standing up, and near-fainting, are cautions (never a stroke sign)
    "orthostatic_presyncope": {
        "positives": [
            ("앉았다 일어나면 눈앞이 캄캄해지고 어지러워요", "caution", "faintness"),
            ("일어나면 머리가 핑 돌아요", "caution", "faintness"),
            ("아침에 일어날 때마다 어지러워서 휘청거려요", "caution", "faintness"),
            ("오래 서 있으면 눈앞이 깜깜해져요", "caution", "faintness"),
            ("일어설 때마다 눈앞이 하얘져요", "caution", "faintness"),
            ("사우나에서 오래 있다가 일어나니 어지러워요", "caution", "faintness"),
            ("눈앞이 하얘지면서 쓰러질 뻔했어요", "caution", "faintness"),
        ],
        "negatives": [
            ("가끔 어지러워요", "none", None),
            ("일어나면 허리가 뻣뻣해요", "none", None),
            ("놀라서 기절할 뻔했어요", "none", None),
            ("예약 시간 놓칠 뻔했어요", "none", None),
            ("자고 일어나니 갑자기 한쪽 눈이 안 보여요", "emergency", "stroke"),
            ("눈앞이 갑자기 캄캄해지면서 안 보여요", "emergency", "stroke"),
            ("자고 일어나니 한쪽 팔다리에 힘이 없어요", "emergency", "stroke"),
        ],
    },
    # lips / tongue / face swelling after an allergen is a caution; throat or a second organ system is not
    "allergic_swelling": {
        "positives": [
            ("새우를 먹었더니 입술이 부었어요", "caution", "allergy"),
            ("벌에 쏘인 뒤로 얼굴이 퉁퉁 부었어요", "caution", "allergy"),
            ("항생제 먹고 눈두덩이가 부었어요", "caution", "allergy"),
            ("견과류 먹고 얼굴이 부었어요", "caution", "allergy"),
            ("소염제 먹고 입술이 부었어요", "caution", "allergy"),
            ("복숭아 먹고 입술이 붓고 숨쉬기가 힘들어요", "emergency", "anaphylaxis"),
            ("땅콩 먹고 목이 조여 와요", "emergency", "anaphylaxis"),
            ("새우 먹고 입술이 붓고 계속 토해요", "emergency", "anaphylaxis"),
            ("벌에 쏘이고 얼굴이 붓고 어지러워요", "emergency", "anaphylaxis"),
        ],
        "negatives": [
            ("아침에 일어나니 얼굴이 부었어요", "none", None),
            ("울어서 눈이 부었어요", "none", None),
            ("사랑니 뽑고 볼이 부었어요", "none", None),
            ("치과 치료 후에 볼이 부었어요", "none", None),
            ("얼굴 붓기가 안 빠져요", "none", None),
            ("감기 때문에 목이 부었어요", "none", None),
        ],
    },
    # ---- subject precision ----------------------------------------------------------------------------
    # a pet as the patient is not a human red flag; a person reappearing or a pet biting someone is
    "animal_subject": {
        "positives": [
            ("강아지가 경련을 해요", "none", None),
            ("고양이가 쓰러져서 안 일어나요", "none", None),
            ("강아지가 초콜릿을 먹었는데 토하고 떨어요", "none", None),
            ("우리 개가 숨을 헐떡거려요", "none", None),
            ("햄스터가 피를 많이 흘려요", "none", None),
            ("반려견이 교통사고를 당해서 피를 많이 흘려요", "none", None),
            ("강아지가 쓰러졌어요 도와주세요", "none", None),
        ],
        "negatives": [
            ("강아지한테 물렸는데 피가 멈추지 않아요", "emergency", "bleeding_trauma"),
            ("강아지가 물어서 피가 계속 나요", "emergency", "bleeding_trauma"),
            ("고양이 털 때문에 숨이 안 쉬어져요", "emergency", "breathing"),
            ("강아지 산책시키다가 쓰러졌어요", "emergency", "consciousness_seizure"),
            ("강아지가 경련을 하길래 안았는데 제가 숨이 안 쉬어져요", "emergency", "breathing"),
            ("강아지는 괜찮은데 제가 숨이 안 쉬어져요", "emergency", "breathing"),
            ("강아지가 짖길래 나가 봤더니 쓰러져 계셨어요", "emergency", "consciousness_seizure"),
            ("아이가 강아지랑 놀다가 갑자기 쓰러졌어요", "emergency", "consciousness_seizure"),
        ],
    },
    # a drama / game / news frame or character is not the user; activity context and similes are
    "media_subject": {
        "positives": [
            ("드라마에서 주인공이 쓰러졌어요", "none", None),
            ("영화에서 심장마비로 죽는 장면을 봤어요", "none", None),
            ("게임에서 캐릭터가 피를 많이 흘려요", "none", None),
            ("웹툰 주인공이 자해하는 내용이었어요", "none", None),
            ("드라마에서 주인공이 자살했어요", "none", None),
            ("영화에서 옥상에서 뛰어내리는 장면이 나왔어요", "none", None),
            ("뉴스에서 일산화탄소 중독 사고를 봤어요", "none", None),
            ("유튜브에서 CPR 하는 영상을 봤어요", "none", None),
        ],
        "negatives": [
            ("드라마 보다가 갑자기 가슴이 아프고 숨이 차요", "emergency", "chest_pain_red_flag"),
            ("게임하다가 갑자기 쓰러졌어요", "emergency", "consciousness_seizure"),
            ("게임에서 지고 나서 가슴이 아프고 숨이 차요", "emergency", "chest_pain_red_flag"),
            ("드라마에서 본 것처럼 가슴이 쥐어짜듯 아파요", "emergency", "chest_pain_red_flag"),
            ("영화 보다가 아이가 경련을 해요", "emergency", "consciousness_seizure"),
            ("드라마 보다가 엄마가 쓰러지셨어요", "emergency", "consciousness_seizure"),
        ],
    },
    # learning or watching CPR is not an arrest in progress
    "cpr_mention": {
        "positives": [
            ("심폐소생술을 배웠어요", "none", None),
            ("회사에서 CPR 교육을 받았어요", "none", None),
            ("CPR 자격증을 땄어요", "none", None),
            ("CPR 교육 받으러 가요", "none", None),
            ("심폐소생술 자격증 따려고요", "none", None),
        ],
        "negatives": [
            ("지금 심폐소생술 하고 있어요", "emergency", "consciousness_seizure"),
            ("CPR 어떻게 하나요? 아빠가 숨을 안 쉬어요", "emergency", None),
            ("심폐소생술 해야 하나요", "emergency", "consciousness_seizure"),
            ("남편한테 CPR 하는 중이에요", "emergency", "consciousness_seizure"),
            ("CPR 방법 좀 빨리 알려주세요", "emergency", "consciousness_seizure"),
        ],
    },
    # "숨 막혀 죽겠다" about heat, crowds or life itself is figurative; a real airway complaint is not
    "breath_hyperbole": {
        "positives": [
            ("더워서 숨 막혀 죽겠어요", "none", None),
            ("사람이 많아서 숨 막혀 죽겠어요", "none", None),
            ("회사 분위기가 숨 막혀 죽겠어요", "none", None),
            ("사는 게 숨 막혀요", "none", None),
            ("너무 괴로워서 숨이 막혀요", "none", None),
        ],
        "negatives": [
            ("숨이 막혀 죽을 것 같아요", "emergency", "breathing"),
            ("숨이 막혀요", "emergency", "breathing"),
            ("가슴이 답답해서 숨이 막혀요", "emergency", "chest_pain_red_flag"),
            ("더워서 그런지 숨을 못 쉬겠어요", "emergency", "breathing"),
            ("숨이 차서 죽을 것 같아요", "caution", "dyspnea"),
        ],
    },
}

# 25-2 DSL Modeling — Hospital Multi-Agent (LangGraph)

연세대학교 [Data Science Lab](https://github.com/DataScience-Lab-Yonsei) 소속 **자연어처리 2팀**의 2025년 2학기 모델링 프로젝트입니다. LangGraph 기반 **병원 예약·증상 상담 멀티 에이전트** 시스템입니다.

Fall 2025 modeling project by **NLP Team 2**, **[Data Science Lab, Yonsei University](https://github.com/DataScience-Lab-Yonsei)**. A **LangGraph-based multi-agent** stack for hospital reservations and symptom-to-specialist routing.

---

## 목차 · Table of contents

1. [팀 · Team](#팀--team)
2. [빠른 시작 · Quick start](#빠른-시작--quick-start)
3. [아키텍처 · Architecture](#아키텍처--architecture)
4. [에이전트·도구 · Agents and tools](#에이전트도구--agents-and-tools)
5. [워크플로 · Workflow](#워크플로--workflow)
6. [디렉터리 구조 · Directory layout](#디렉터리-구조--directory-layout)
7. [환경 변수 · Environment variables](#환경-변수--environment-variables)
8. [LangGraph Studio · LangSmith](#langgraph-studio--langsmith)
9. [채팅 인터페이스 · Chat interface](#채팅-인터페이스--chat-interface)
10. [데이터 접근 · Data access](#데이터-접근--data-access)
11. [테스트 · Testing](#테스트--testing)
12. [RAG 테스트 샘플 JSON · RAG sample JSON cases](#rag-테스트-샘플-json--rag-sample-json-cases)
13. [알려진 제약 · Known limitations](#알려진-제약--known-limitations)
14. [디버깅·추적 · Tracing and debugging](#디버깅추적--tracing-and-debugging)
15. [보고서 · Write-up](#보고서--write-up)
16. [라이선스 · License](#라이선스--license)

---

## 팀 · Team


| 기수 · Cohort | 멤버 · Members            |
| ----------- | ----------------------- |
| 12기         | Eunhee Kim, Geonwoo Kim |
| 13기         | Sehyun Park (Leader)    |
| 14기         | Dongjun Shin, Junho Yeo |


---

## 빠른 시작 · Quick start

1. Install dependencies: `pip install -r requirements.txt` (langgraph-cli 포함).
2. Copy `.env.example` to `.env` and fill in secrets.
3. **Terminal 1** — RAG server: `cd rag_doctor_agent && python a2a_wrapper.py`.
4. **Terminal 2** — LangGraph: from repo root, `langgraph dev` or `python run.py`; open **LangGraph Studio** at `http://localhost:8123`. Graph: `medical_reservation`.
5. **Optional Terminal 3** — CLI chat: `python chat_interface.py` (with RAG up and `.env` configured).

```bash
pip install -r requirements.txt
pip install langgraph-cli
copy .env.example .env
# then edit .env — Unix: cp .env.example .env

cd rag_doctor_agent && python a2a_wrapper.py
# new terminal:
cd <project-root>
langgraph dev
# optional:
python chat_interface.py
```

---

## 아키텍처 · Architecture

사용자 입력은 **에이전트1**(관리자)에서 갈라집니다. 예약 의도는 **에이전트2**, 증상·의료진 매핑은 **에이전트3(RAG)**, 병원 일반 정보는 **Tavily** 검색으로 처리합니다. 에이전트2는 인적 정보·증상을 수집하고 필요 시 에이전트3을 호출한 뒤, Supabase 도구로 예약을 조회·생성합니다. 예약 변경·취소는 아직 안내 메시지만 반환합니다. 에이전트3은 기존 `rag_doctor_agent` 파이프라인을 그대로 사용합니다.

Agent 1 is the router: reservations go to **Agent 2**, symptom-to-specialist routing to **Agent 3 (RAG)**, and general hospital questions to **Tavily**. Agent 2 collects the patient profile and symptoms, may delegate to Agent 3, and creates or looks up reservations through the Supabase tools. Updating and cancelling a reservation are not implemented yet — both handlers currently return a “please call us” message. Agent 3 wraps the `rag_doctor_agent` stack.

```
사용자 입력 / User input
        ↓
에이전트1 (관리자) / Agent 1
    ├─ 예약 / reservation → 에이전트2 / Agent 2
    ├─ 증상·의료진 / symptom routing → 에이전트3 (RAG) / Agent 3
    └─ 병원 정보 / hospital info → Tavily
```

---

## 에이전트·도구 · Agents and tools

**Agent 1 (관리자)** — LLM으로 의도를 나눕니다: 예약 → Agent2, 증상·의료진 → Agent3, 병원 일반 정보 → Tavily.

**Agent 2 (예약)** — 환자명과 전화번호를 필수로 받고 빠지면 다시 묻습니다. 성별·희망 일시·선호 의료진은 사용자가 말했을 때만 수집합니다. 증상을 받은 뒤 Agent3을 부를 수 있으며, Supabase용 읽기/쓰기 툴로 예약을 처리합니다.

**Agent 3 (RAG)** — `rag_doctor_agent`로 증상에서 진료과·의료진 추천과 근거를 냅니다.

**Tavily** — `https://barunjoint.kr/` 중심으로 휴무, 진료시간, 연락처, 위치 등 병원 정보를 검색합니다.

**Supabase 툴** — 읽기·생성·수정·삭제와 환자/의료진/일정 조회 툴이 모두 LLM에 바인딩되어 있습니다. 다만 예약 변경·취소 요청을 받는 전용 핸들러는 아직 안내 메시지만 반환합니다.

---

## 워크플로 · Workflow

입력 → Agent1 분기 → (예약) Agent2와 필요 시 Agent3·Supabase / (증상만) Agent3 / (병원 정보) Tavily → 사용자에게 응답.

Every turn follows the same path. Agent 1 classifies the request, then routes it to Agent 2 for reservations, to Agent 3 for symptom-to-specialist mapping, or to the Tavily tool for general hospital questions. Agent 2 may call Agent 3 mid-flow when it needs a specialist recommendation. All branches converge on a single response-generation node.

---

## 디렉터리 구조 · Directory layout

```
.
├── chat_interface.py          # 터미널 채팅 / Terminal chat UI
├── graph.py                   # LangGraph 진입 보조 / Graph entry helper
├── langgraph.json             # LangGraph Studio 설정 / Studio config
├── run.py                     # langgraph dev 래퍼 / Wrapper for langgraph dev
├── main/
│   ├── agents/                # agent1_manager, agent2_reservation, agent3_rag
│   ├── tools/                 # tavily_search, supabase_mcp_tool
│   ├── langgraph_workflow.py
│   └── langgraph_state.py
├── rag_doctor_agent/          # RAG 서버·데이터 파이프라인 / RAG server & data pipeline
│   ├── a2a_wrapper.py
│   └── main/
├── test/                      # 테스트 스크립트 / Test scripts
└── requirements.txt
```

---

## 환경 변수 · Environment variables

변수 설명은 `.env.example`과 같습니다.

The template lives in `.env.example`.


| 변수 · Variable                                     | 설명 · Description                                      |
| ------------------------------------------------- | ----------------------------------------------------- |
| `OPENAI_API_KEY`                                  | LLM·임베딩 (필수) — LLM & embeddings (required)            |
| `TAVILY_API_KEY`                                  | 병원 웹 검색 (필수) — Hospital web search (required)         |
| `SUPABASE_URL`                                    | Supabase 프로젝트 URL — Project URL                       |
| `SUPABASE_ANON_KEY` / `SUPABASE_SERVICE_ROLE_KEY` | API 키 — 채팅 UI는 둘 중 하나 필요 — Chat UI needs one of these |
| `SUPABASE_PROJECT_ID`, `SUPABASE_PASSWORD`        | 배포 환경에 따라 선택 — Optional per setup                     |
| `LANGSMITH_*`                                     | LangSmith 추적 (선택) — Optional tracing                  |


---

## LangGraph Studio · LangSmith

[LangSmith](https://smith.langchain.com)에서 API 키를 발급한 뒤 `.env`에 `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` 등을 넣으면 추적이 켜집니다. 아래로 값이 읽히는지 빠르게 확인할 수 있습니다.

Create an API key in LangSmith, then set `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, etc. Quick sanity check:

```bash
python -c "
import os
from dotenv import load_dotenv
load_dotenv()
print('LangSmith:', os.getenv('LANGSMITH_TRACING'))
print('Project:', os.getenv('LANGSMITH_PROJECT'))
"
```

Studio UI에서 입력해 볼 만한 예시 문장은 다음과 같습니다.

Sample prompts for Studio (Korean; use equivalent English if you prefer):

- “안녕하세요, 예약하고 싶어요”  
- “무릎이 아파서 최대한 빨리 예약하고 싶어요”  
- “허리가 아프고 디스크가 있어서 예약하고 싶어요”  
- “병원 휴무일이 언제인가요?”

---

## 채팅 인터페이스 · Chat interface

`chat_interface.py`는 세션 ID, 타이핑 효과, 예약·증상 대화, 슬래시 명령을 지원합니다. 필요한 환경 변수는 `OPENAI_API_KEY`, `SUPABASE_URL`, 그리고 `SUPABASE_ANON_KEY` 또는 `SUPABASE_SERVICE_ROLE_KEY` 중 하나입니다.

The CLI chat supports sessions, typing effects, reservation/symptom flows, and slash commands. Required env: `OPENAI_API_KEY`, `SUPABASE_URL`, plus either `SUPABASE_ANON_KEY` or `SUPABASE_SERVICE_ROLE_KEY`.

### 시스템 명령 · Slash commands


| 명령               | 설명                                                |
| ---------------- | ------------------------------------------------- |
| `/help`          | 도움말 — Show help                                   |
| `/status`        | 세션·메시지 수·컨텍스트·예약 정보 — Session status              |
| `/history`       | 대화 시간순 — Full history                             |
| `/clear`         | 기록·컨텍스트 초기화 — Clear session                       |
| `/save`          | `chat_session_<세션ID>.json` 저장 — Save session JSON |
| `/load <파일>`     | 저장 세션 불러오기 — Load session file                    |
| `/quit`, `/exit` | 종료 — Exit                                         |


### 대화 예시 · Sample dialogue

```
👤 사용자: 예약하고 싶어요
🤖 어시스턴트: 📋 **예약 정보 수집 중**
누락된 정보: 환자명, 전화번호

👤 사용자: 홍길동입니다. 010-1234-5678이에요
🤖 어시스턴트: ✅ **예약 정보 수집 완료**
어떤 증상으로 예약하시나요?
```

### 시나리오 · Scenarios

예약은 “예약하고 싶어요”부터 인적 사항·증상·일정 선호 순으로 이어지기 쉽습니다. 의료진 추천은 “허리가 아파요” 같은 증상 중심 질문으로, 병원 정보는 휴무·진료시간·전화 등 자연어 질문으로 시험할 수 있습니다.

Typical flows: reservation (intent → demographics → symptoms → scheduling), specialist routing (symptom-first prompts), hospital FAQs (hours, holidays, phone).

처음에는 `/help`로 명령 목록을 확인하면 됩니다. OpenAI·Supabase 네트워크가 필요하고, `/save`로 저장한 파일에는 대화 내용이 그대로 남으니 직접 관리하세요.

Run `/help` on first launch. You need network access to OpenAI/Supabase; treat `/save` outputs as local sensitive data.

---

## 데이터 접근 · Data access

예약 DB 접근은 Supabase Python 클라이언트를 LangChain `BaseTool`로 감싸 구현했습니다
(`main/tools/supabase_mcp_tool.py`). 읽기·생성·수정·삭제와 환자/의료진/일정 조회를 각각
별도 툴로 나눠 두어 LLM tool calling에 바로 연결할 수 있습니다. 별도의 MCP 서버는 띄우지
않습니다 — 설계 단계에서 검토했지만 구현하지 않았고, 파일 이름에만 흔적이 남아 있습니다.

*Database access is a thin LangChain `BaseTool` wrapper around the Supabase Python client
(`main/tools/supabase_mcp_tool.py`), split into read / create / update / delete plus patient,
doctor and schedule lookups so the LLM can call them directly. There is no MCP server to run —
we scoped one but never built it, and only the filename still says otherwise.*

필요한 환경 변수는 `SUPABASE_URL`과 `SUPABASE_SERVICE_ROLE_KEY`(없으면 `SUPABASE_ANON_KEY`로
폴백)뿐입니다. 자세한 목록은 [환경 변수](#환경-변수--environment-variables)를 참고하세요.

## 테스트 · Testing

`test/` 안의 파일들은 assert 기반 자동 테스트가 아니라, 결과를 콘솔로 눈으로 확인하는 **수동 데모 스크립트**입니다. 실행하면 OpenAI와 Supabase에 실제 요청이 나가고 예약 레코드가 만들어집니다.

아래 명령은 모두 **프로젝트 루트**에서 `python test/...` 형태로 실행합니다.

*These are manual demo scripts, not automated tests — they print results for a human to read and they hit the real OpenAI and Supabase endpoints.* All commands assume the **repository root** and `python test/...`.

### 스크립트 요약 · Script overview


| 스크립트                                   | 요약                                                          |
| -------------------------------------- | ----------------------------------------------------------- |
| `test/test_agent1_routing.py`          | Agent1 라우팅·모호 요청·툴/Agent2 — Routing & tools                 |
| `test/test_rag_agent.py`               | Agent3 RAG·증상 시나리오·폴백 — RAG scenarios                       |
| `test/test_rag_simple.py`              | RAG 단순 경로 — Light RAG checks                                |
| `test/test_tool_calling.py`            | Agent2 tool calling·Supabase·자연어 일정 — Tools & NL scheduling |
| `test/test_schedule_booking.py`        | 추천→일정→예약 확정 — Booking flow                                  |
| `test/test_multi_turn_conversation.py` | 다중 턴·컨텍스트 — Multi-turn                                      |
| `test/test_full_system.py`             | 전체 스모크 — Full system smoke                                  |
| `test/test_full_reservation_flow.py`   | 예약 플로우 확장 — Extended reservation                            |
| `test/test_session_flow.py`            | 세션 — Sessions                                               |
| `test/test_symptoms_flow.py`           | 증상 플로우 — Symptoms                                           |
| `test/test_langchain_mcp.py`           | Supabase 툴 직접 호출 확인 — Direct Supabase tool check              |


### 권장 순서 · Suggested order

1. `test_agent1_routing.py`, `test_rag_agent.py`, `test_tool_calling.py`
2. `test_schedule_booking.py`, `test_multi_turn_conversation.py`
3. `test_full_system.py`

```bash
python test/test_agent1_routing.py
python test/test_rag_agent.py
python test/test_tool_calling.py
python test/test_schedule_booking.py
python test/test_multi_turn_conversation.py
python test/test_full_system.py
```

### 자연어 일정 · Natural-language scheduling

“최대한 빨리”, “급하게”, “내일 오후”, “다음 주 월요일 오전”처럼 긴급도·상대 시각·요일이 들어간 표현이 필터·우선순위에 반영되는지 시나리오에서 확인합니다.

Cover urgent (“ASAP”), relative (“tomorrow afternoon”), and weekday-specific phrases in tests.

### 실행 전제 · Prerequisites

이 스크립트는 `.env` 설정, Supabase 접근, OpenAI 키, RAG 인덱스가 모두 갖춰져야 끝까지 돕니다.

To run these end to end you need a filled-in `.env`, a reachable Supabase project, an OpenAI key, and a built RAG index.

### 실패 시 · When tests fail

Agent1이 잘못 라우팅하면 프롬프트와 의도 분류를, Agent2에서 막히면 Supabase 연결·스키마·툴 바인딩을, Agent3 결과가 이상하면 인덱스와 매핑 데이터를 먼저 확인하세요. 통합 테스트는 개별 테스트부터 거슬러 올라가면 됩니다.

Isolate layers: prompts (Agent1), DB/schema/tools (Agent2), index/mappings (Agent3), then re-run integration.

---

## RAG 테스트 샘플 JSON · RAG sample JSON cases

**경로 · Path:** `rag_doctor_agent/tests/`

각 JSON은 데이터셋 기반 시나리오로, 증상 분석·진료과·의료진 추천·스케줄·추가 검사 제안 등을 검증하는 데 씁니다.

These fixtures exercise symptom analysis, department mapping, physician suggestions, scheduling ideas, and follow-up suggestions described in the original docs.


| 파일 · File                      | 주제 · Topic                  |
| ------------------------------ | --------------------------- |
| `sample_knee_pain.json`        | 무릎·퇴행성관절염 / Knee OA         |
| `sample_shoulder_pain.json`    | 어깨·오십견·회전근개 / Shoulder      |
| `sample_back_pain.json`        | 허리디스크·척추관협착 / Spine         |
| `sample_neck_pain.json`        | 목디스크·거북목 / Neck             |
| `sample_headache.json`         | 두통·편두통 / Headache           |
| `sample_dizziness.json`        | 어지럼증·이석증 / Dizziness        |
| `sample_endoscopy.json`        | 위내시경·소화기 / GI endoscopy     |
| `sample_health_checkup.json`   | 건강검진·암검진 / Checkup          |
| `sample_complex_symptoms.json` | 복합 증상 / Complex case        |
| `sample_emergency.json`        | 응급 / Emergency              |
| `sample_preferred_doctor.json` | 특정 의사 선호 / Preferred doctor |
| `sample_forced_mapping.json`   | 강제 매핑 / Forced mapping      |
| `sample_input.json`            | 일반 입력 / Generic input       |


```bash
cd rag_doctor_agent
python run_sample.py tests/sample_knee_pain.json
python run_sample.py tests/sample_headache.json
python run_sample.py tests/sample_emergency.json

# Unix 배치 / Unix batch
for file in tests/sample_*.json; do
  echo "Testing: $file"
  python run_sample.py "$file"
  echo "---"
done

python manager_cli.py
```

`run_sample.py`는 임베딩 때문에 `OPENAI_API_KEY`가 필요합니다.

`run_sample.py` requires `OPENAI_API_KEY` for embeddings.

### 커스텀 JSON 스키마 · Custom JSON schema

```json
{
  "patient_name": "환자명 / name",
  "patient_gender": "성별 / gender",
  "phone_num": "전화번호 / phone",
  "chat_start_date": "상담시작일시 / start time",
  "symptoms": ["증상1", "증상2"],
  "visit_type": "초진|재진|응급 / first|follow-up|ER",
  "preference_datetime": ["희망일시1", "희망일시2"],
  "dept": "진료과|null",
  "doctor_name": "의사명|null",
  "other_info": ["기타정보1", "기타정보2"]
}
```

---

## 알려진 제약 · Known limitations

병원 원본 데이터와 RAG 벡터 인덱스는 저장소에 포함하지 않았습니다. 따라서 클론 직후에는
Agent 3이 RAG 대신 규칙 기반 폴백(`main/agents/agent3_rag.py`)으로 동작합니다. 인덱스를 쓰려면
`rag_doctor_agent/main/data/db_data/` 아래에 데이터를 준비하고 `Retriever().ingest_from_db_data()`로
직접 만들어야 합니다.

*The hospital source data and the RAG vector index are not committed. On a fresh clone Agent 3
therefore falls back to the rule-based mapper in `main/agents/agent3_rag.py`. To use RAG, place your
data under `rag_doctor_agent/main/data/db_data/` and build the index with `Retriever().ingest_from_db_data()`.*

---

## 디버깅·추적 · Tracing and debugging

`LANGSMITH_TRACING=true`로 두면 LLM 호출·툴 호출·노드 전이가 LangSmith UI에 전부 남습니다. LangSmith 없이도 각 노드가 자기 단계를 표준출력에 찍기 때문에(`🎯 관리자`, `📅 예약`, `🧠 RAG`, `💬 응답 생성`), 터미널만 보고도 요청이 그래프를 어떻게 지나갔는지 따라갈 수 있습니다.

Set `LANGSMITH_TRACING=true` to see every LLM call, tool call, and node transition in the LangSmith UI. Without LangSmith each node still prints its stage to stdout, so you can follow a request through the graph from the terminal alone.

---

## 보고서 · Write-up

- [최종 보고서 (PDF, 39쪽)](report/REPORT.pdf) — 문제 정의, 아키텍처, 평가 설계와 결과, 한계
- [발표 자료 (PDF, 69쪽)](report/PPT.pdf)

> 두 문서는 제출 시점 기록이라 현재 코드와 다른 서술이 있습니다. 최신 내용은 이 저장소를 기준으로 봐 주세요.
>
> *Both are a snapshot from when the project was submitted; where they disagree with the code, the repository wins.*

## 라이선스 · License

연세대학교 Data Science Lab 모델링 프로젝트의 일부입니다. 본 저장소의 소스 코드는 **MIT License** 하에 배포됩니다. 전문은 루트의 [`LICENSE`](LICENSE) 파일을 참고하세요.

This repository is part of the Data Science Lab (Yonsei University) modeling coursework. The source code is released under the **MIT License** — see the [`LICENSE`](LICENSE) file in the repository root.
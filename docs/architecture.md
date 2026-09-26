# 아키텍처와 설계 결정 · Architecture & design decisions

v2(`tech-upgrade` 브랜치)의 구조와, 각 설계를 그렇게 정한 이유를 정리한 문서입니다.
v1 원본은 `main` 브랜치와 `v0-original` 태그에 그대로 있습니다.

## 1. 그래프

```mermaid
flowchart LR
    S([START]) --> G[safety_guard]
    G -->|응급·위기| R[response_generation]
    G --> M[manager_agent]
    M -->|reservation| RA
    M -->|symptom_doctor| RAG[rag_agent]
    M -->|hospital_info| HI[hospital_info]
    M -->|greeting/general| R
    subgraph RA [reservation_agent · subgraph]
        direction LR
        I[interpret] --> CI[collect_info]
        CI --> REC[recommend] --> OS[offer_slots]
        I --> OS
        I --> CB[confirm_booking<br/>interrupt]
        CB --> BK[book]
        CI --> LK[lookup_reservations] --> CC[confirm_cancel<br/>interrupt]
        LK --> OS
        I --> AB[abort]
    end
    RA --> R
    RAG --> R
    HI --> R
    R --> E([END])
```

| 노드 | 하는 일 |
|---|---|
| `safety_guard` | 턴 시작 시 턴 단위 상태 초기화 + 응급 적신호 선별(문구·동시출현 규칙). 응급이면 라우팅·예약 없이 119/109 안내로 직행 |
| `manager_agent` | 의도 분류(`RouteDecision`, strict JSON schema). LLM 실패·미설정 시 규칙 기반 라우터로 대체. DB 접근 없음 |
| `reservation_agent` | 예약 서브그래프. 사용자 메시지 1개 = 1회 통과, 진행 상황은 `state["reservation"]["step"]` |
| `rag_agent` | 증상 → 진료과 → 의료진 추천(`DoctorRecommender`) |
| `hospital_info` | 휴진일 등 병원 정보. Tavily(도메인 제한) + 정적 사실(`config/hospital.yaml`)에만 근거 |
| `response_generation` | 턴 결과를 AI 메시지 1개로 확정(주의 문구·면책 문구 포함) |

## 2. 설계 결정 (ADR 요약)

1. **기술 기준일 2025-09-30.** 원본 커밋 시점 이후 기술은 쓰지 않는다. `pyproject.toml`의
   `[tool.uv] exclude-newer = "2025-09-30T13:08:51Z"`와 `requirements.lock.txt`로 강제한다
   (langgraph 0.6.8 · langchain-core 0.3.76 · openai 1.109.1 · pydantic 2.11.9). v1에 있던 `gpt-5.2`(2025-12 출시)는
   설정값 `gpt-4.1-mini`로 교체했다. LangGraph/LangChain 1.0, openai 2.x는 사용하지 않는다.
2. **상태와 메모리는 LangGraph에 맡긴다.** v1은 CLI·서버·Studio가 각자 세션 dict를 손으로 넘겨 서로 다르게 동작했다.
   v2는 그래프를 한 번 컴파일하고 체크포인터(InMemorySaver / SqliteSaver)에 `thread_id = session_id`로 저장한다.
   `messages`는 `add_messages` 리듀서, 턴 단위 키는 진입 노드에서 초기화한다.
3. **쓰기 전에 반드시 사람 확인(HITL).** 예약·취소·변경은 `interrupt()`로 그래프를 멈추고, 다음 사용자 메시지를
   `Command(resume=...)`로 전달받아 "예"일 때만 DB에 쓴다. 노드 한 번 실행에 `interrupt()`는 **한 번만** 부른다 —
   재개 시 노드는 처음부터 다시 실행되므로, 두 interrupt 사이의 LLM 호출이 이전 답을 다시 해석해 결정을 뒤집을 수 있기
   때문이다. 다시 물어야 하면 노드가 자기 자신으로 `Command(goto=...)`해 새 슈퍼스텝에서 묻는다. 거절 표현은 항상 먼저
   검사하고("취소하지 말아주세요"), "괜찮아요"처럼 애매한 답이나 "네, 근데 3시로…" 같은 수정 요청으로는 쓰지 않는다.
4. **LLM 출력은 스키마로 받는다.** 모든 LLM 호출은 `StructuredLLM.invoke(schema, messages)` 포트를 거친다
   (`with_structured_output(method="json_schema", strict=True)`). v1의 자유 텍스트 JSON 정규식 파싱을 없앴다.
   LLM이 낸 값은 화이트리스트 필드만 상태로 복사한다(mass assignment 방지).
5. **규칙 먼저, LLM은 나머지.** 전화번호·번호 선택·한국어 날짜("다음 주 화요일 오후 3시 이후")는 결정적 파서가 처리하고,
   이름·증상처럼 규칙이 약한 부분만 LLM이 맡는다. API 키가 없으면 전 과정이 규칙 기반 *degraded mode*로 동작한다.
6. **LLM은 DB에 쓰지 못한다.** v1은 LLM에 삭제까지 가능한 범용 CRUD 도구를 service-role 키로 바인딩했다.
   v2는 저장소 포트(`HospitalRepository`) 뒤에 DB를 두고, 쓰기는 확인을 거친 결정적 노드에서만 한다.
   본인 확인은 이름+전화번호를 함께 대조하고, 응답의 개인정보는 마스킹한다. 프롬프트에는 전화번호가 들어가지 않는다.
7. **추천은 근거 있는 의료진만.** RAG 코퍼스를 병원 DB의 의사 목록에서 만들어 doc_id가 구조적으로 일치한다.
   문자 n-gram BM25 + (선택) 임베딩을 RRF로 결합하고, LLM은 검색된·진료 가능한 의사 중에서만 고를 수 있다.
   꾸며낸 "신뢰도 %"는 없앴고, 추천 사유는 사용자가 실제로 한 말에 근거할 때만 "관련 있음"을 말한다.
8. **응급 안전장치를 맨 앞에.** 흉통+호흡곤란, 뇌졸중 징후, 의식 소실, 자해 생각 등은 LLM 라우팅 전에 문구·절 단위
   규칙으로 선별한다(과거 병력·이미 나은 증상·동물/드라마 주어·관용 표현은 제외). 규칙이 놓치고 LLM 라우터만
   `emergency`/`crisis`로 본 메시지는 `SafetyReview` 2차 판정을 거쳐 격상한다 — 척추병원에서 흔한 과장("허리가 끊어질 것
   같아요")에 119 안내가 나가지 않게 하되, 검토가 실패하면 안전한 쪽(격상)을 택한다. 자해·자살 생각은 119가 아니라
   109(자살예방상담전화)로 안내한다. 응급·위기 판정 시 예약은 진행하지 않는다.
9. **외부 API는 멱등 캐시.** 키 = 응답에 영향을 주는 모든 입력(모델·파라미터·메시지·스키마·엔드포인트)의 SHA256.
   `off | rw | replay` 모드. 평가는 replay 모드로 네트워크 없이 결정적으로 재현된다.
10. **검증은 독립적으로.** 평가 정답 라벨은 구현 코드를 보지 않고 작성했고(`dev/eval/datasets`), 단계별(라우팅·슬롯 추출·
    추천·안전·대화 완주)로 따로 측정한다.

## 3. 디렉터리

```
main/                  # 프로덕션 코드
  agents/              # 그래프 노드 (safety_guard, agent1_manager, agent2_reservation 서브그래프, agent3_rag, response)
  nlu/                 # 스키마, 정규화기, 한국어 날짜 파서, 규칙 라우터
  safety/              # 응급 적신호 선별 + 고정 안내 문구
  repository/          # HospitalRepository 포트 + InMemory/Supabase 구현
  services/            # DoctorRecommender, HospitalInfoService, ConversationService
  infra/               # SHA256 캐시, 개인정보 마스킹·로깅
  llm/                 # StructuredLLM/Embedder 포트 + OpenAI 구현
  server/              # FastAPI
rag_doctor_agent/      # 의료진 추천 RAG 서브에이전트 (독립 실행 가능)
dev/eval/              # 평가 하네스 + 독립 라벨 데이터셋
tests/                 # 오프라인 테스트 (네트워크 차단)
data/sample/           # 가상의 샘플 병원 (의사·진료 일정)
supabase/              # 참고용 DDL/RLS/예약 함수
archive/v1/            # v2로 대체된 v1 코드 (실행 대상 아님)
```

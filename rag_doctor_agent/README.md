# rag_doctor_agent — 증상 기반 의료진 추천

## 핵심 목적
환자가 말한 증상으로 **실제 명단에 있는, 예약 가능한** 의료진을 추천합니다. 추천된 의사는 모두 검색된 의료진 카드의 `doctor_id` 로 확인되며, 명단에 없는 의사·가짜 신뢰도 수치는 만들지 않습니다. 의학적 진단이 아닌 진료과 안내입니다.

## 처리 흐름
1. **증상 분석** — `main/config/rules.yaml` 의 `symptom_departments`(증상 → 진료과 규칙)로 진료과 점수를 계산합니다. 한 글자 신체 부위(목·등·배)는 증상 표현과 함께 있을 때만 인정합니다.
2. **검색** — 의료진 카드(전문 분야·소개)를 문자 2-gram BM25 + (선택) 임베딩 + 증상 규칙으로 찾아 Reciprocal Rank Fusion 으로 합칩니다.
3. **선택** — LLM 이 있으면 검색된 후보 중에서 고르게 하고, 없거나 실패하면 규칙(점수 → 직함 우선순위)으로 고릅니다.
4. **검증** — 후보에 없는 ID·예약 불가 의사·중복을 버리고, 남은 것이 없으면 규칙 결과로 복구합니다. 결과에 `method`(llm|rules), `fallback_reason`, `errors` 가 남습니다.

애플리케이션에서는 `main.services.recommender.DoctorRecommender` 가 이 에이전트를 감싸 사용합니다.

## 실행 명령어 (저장소 루트에서)
```powershell
# 샘플 입력 1건 실행 (LLM·임베딩 없이)
.venv\Scripts\python -m rag_doctor_agent.run_sample rag_doctor_agent\tests\sample_knee_pain.json --rules-only

# 추천 규칙 수정 (자연어)
.venv\Scripts\python -m rag_doctor_agent.manager_cli "홍길동 선생님 예약 중단"
.venv\Scripts\python -m rag_doctor_agent.manager_cli "센터장 다음 교수 다음 전문의 순으로"

# 인덱스 생성·저장 (임베딩 재사용용, 선택) — data\rag_index (RAG_DATA_DIR 설정 시 <RAG_DATA_DIR>\index) 에 저장되고 에이전트가 재사용
.venv\Scripts\python -m rag_doctor_agent.ingest --embedder hashing

# HTTP 서버 (포트 5001)
.venv\Scripts\python -m rag_doctor_agent.a2a_wrapper

# 테스트
.venv\Scripts\python -m pytest tests\rag -q
```

## 주요 설정
| 항목 | 설명 |
|---|---|
| `OPENAI_API_KEY` | 있으면 LLM 선택·임베딩 사용, 없으면 규칙 + BM25 |
| `CHAT_MODEL` / `EMBED_MODEL` | 기본 `gpt-4.1-mini` / `text-embedding-3-small` |
| `RAG_DATA_DIR` | 외부 의료진 코퍼스(`*.json`, `*.jsonl`)와 `index/` 폴더 위치. 없으면 `data/sample/doctors.json` |
| `TOP_K` | 단독 실행 시 추천 인원 (기본은 `rules.yaml` 의 `top_k`). 메인 앱(CLI/API/Studio)은 3명 고정이라 읽지 않습니다 |
| `RAG_A2A_TOKEN` | 설정 시 `/a2a/process` 에 `Authorization: Bearer <token>` 필요 |

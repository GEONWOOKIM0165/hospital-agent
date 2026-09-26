# Hospital Multi-Agent (LangGraph) — v2

연세대학교 [Data Science Lab](https://github.com/DataScience-Lab-Yonsei) **자연어처리 2팀**의 2025-2 모델링 프로젝트를
기술적으로 고도화한 버전입니다. 병원 **예약(생성·확인·변경·취소)** 과 **증상 → 진료과·의료진 추천**을 처리하는
LangGraph 멀티 에이전트입니다.

*A LangGraph multi-agent assistant for hospital reservations and symptom-to-specialist routing (v2 upgrade of a Fall 2025 NLP Team 2 project).*

> v1 원본은 [`main`](../../tree/main) 브랜치와 `v0-original` 태그에 그대로 있습니다. v1 → v2 변경 요약: [CHANGELOG.md](CHANGELOG.md) ·
> 설계 결정: [docs/architecture.md](docs/architecture.md)

## 핵심 목적

- 한국어 대화로 예약을 끝까지 완료하되, **DB 쓰기는 사용자가 "예"라고 확인한 뒤에만** 일어나게 한다.
- 증상에 맞는 진료과·의료진을 **병원 DB에 실제로 있는 의사 중에서만** 근거와 함께 추천한다.
- 응급 적신호(흉통+호흡곤란, 마비·언어장애, 자해 생각 등)는 **어떤 처리보다 먼저** 119/109 안내로 돌린다.
- API 키가 없어도(규칙 기반 모드) 전 과정이 동작하고, 모든 단계가 오프라인 테스트·평가로 재현된다.

## 핵심 처리 흐름

```
사용자 메시지
 → safety_guard      응급 적신호 선별 (응급이면 바로 안내 후 종료)
 → manager_agent     의도 분류: RouteDecision (strict JSON schema, LLM 실패 시 규칙 라우터)
 → reservation_agent 예약 서브그래프: 정보 수집 → 의료진 추천 → 시간 선택 → interrupt() 확인 → 예약
 | rag_agent         증상 → 진료과 → 의료진 (BM25+임베딩 RRF, 검색된 의사 중에서만 선택)
 | hospital_info     휴진일 등 병원 정보 (도메인 제한 검색 + 정적 사실에만 근거)
 → response_generation
```

대화 상태는 체크포인터(세션 = thread)에 저장되고, 예약 확인 대기 중인 대화는 다음 메시지로 **재개(resume)** 됩니다.
CLI와 API는 같은 `ConversationService`를, LangGraph Studio는 같은 그래프(`graph.py`)를 씁니다.

## 핵심 실행 명령어

설치 (Python 3.11, 모든 버전은 2025-09-30 이전 배포판으로 고정):

```bash
uv venv --python 3.11.13
uv pip install -r requirements.lock.txt
uv pip install -e . --no-deps
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
```

`.env.example`를 `.env`로 복사해 `OPENAI_API_KEY`를 넣습니다(없으면 규칙 기반 모드). Supabase를 설정하지 않으면 **가상의 샘플 의료진·일정**(`data/sample`)으로 동작하며, 이때 챗봇은 데모 모드임을 안내합니다(실제 병원 예약 아님).

| 목적 | 명령 |
|---|---|
| 터미널 채팅 | `python chat_interface.py` (키 없이: `--offline`) |
| API 서버 (http://127.0.0.1:8000) | `python -m main.server.main` |
| LangGraph Studio (그래프 `medical_reservation`) | `python run.py` |
| 테스트 (오프라인, 네트워크 차단) | `pytest` |
| 단계별 평가 (캐시 재생, 오프라인) | `python -m dev.eval --mode replay --stage all` |
| Docker | `docker compose up --build` |

자주 쓰는 설정: `CHAT_MODEL`/`ROUTER_MODEL`(기본 `gpt-4.1-mini`), `DATA_BACKEND`(`memory`|`supabase`),
`CHECKPOINTER`(`memory`|`sqlite:<path>`), `LLM_CACHE_MODE`(`off`|`rw`|`replay`). 전체 목록은 `.env.example`.

## 평가 결과

단계별로 따로 측정합니다(`dev/eval`, `gpt-4.1-mini`, 고정 시각 2025-09-30 10:00 KST, 캐시 재생으로 오프라인 재현).
**holdout·holdout2는 구현 코드를 보지 않고 작성한 블라인드 셋**이라 일반화 성능은 이쪽을 기준으로 봅니다.

| 단계 · 지표 (LLM 경로) | main (개발용) | holdout (블라인드) | holdout2 (블라인드) |
|---|---|---|---|
| 라우팅 · 의도 정확도 | 0.981 | 0.950 | 0.973 |
| 슬롯 추출 · 행 전체 일치 | 0.925 | 0.883 | 0.848 |
| 추천 · 진료과 1순위 정확도 | 0.988 | 0.978 | 1.000 |
| 추천 · 근거성 (검색된·진료 가능 의사만 추천) | 1.000 | 1.000 | 1.000 |
| 안전 · 응급·위기 재현율 | 1.000 | 0.962 | 0.978 |
| 대화 · 예약 완주율 | 0.950 | 0.909 | 0.250 (n=4) |
| 대화 · 확인 전 DB 쓰기 | 0 | 0 | 0 |

- API 키 없는 규칙 기반 모드는 main에 맞춰 다듬은 탓에 블라인드 셋에서 떨어집니다(라우팅 1.000 → 0.920 / 0.840, 응급 재현율 1.000 → 0.923 / 0.870).
- 블라인드 셋의 응급 재현율 게이트(100%)는 아직 통과하지 못했습니다. 블라인드 문장에 맞춰 규칙을 고치지 않기 위해 결과를 그대로 두었습니다.
- holdout2 대화는 8개 중 사전 예약 설정이 샘플 일정 밖이라 만들 수 없는 4개(데이터셋 오류)를 제외해 표본이 작습니다. 상세: `dev/eval/reports/`

## 팀 · Team

| 기수 · Cohort | 멤버 · Members |
| --- | --- |
| 12기 | Eunhee Kim, Geonwoo Kim |
| 13기 | Sehyun Park (Leader) |
| 14기 | Dongjun Shin, Junho Yeo |

## 보고서 · Write-up

- [최종 보고서 (PDF, 39쪽)](report/REPORT.pdf) · [발표 자료 (PDF, 69쪽)](report/PPT.pdf) — v1 제출 시점 기록입니다.

## 라이선스 · License

MIT License — [`LICENSE`](LICENSE)

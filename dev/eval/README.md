# 평가 하네스 (`dev/eval`)

파이프라인의 각 단계를 **독립적으로** 측정하고, 커밋된 기준값(`baseline.json`) 대비 회귀를 잡습니다.
정답은 `datasets/`(블라인드 라벨), 기준 시각은 `2025-09-30 10:00 KST` 고정, 저장소는 메모리(샘플 병원)입니다.

## 처리 흐름

1. **라우팅** — 매니저 `classify`(LLM) vs `route_without_llm`(규칙): 의도 정확도·macro-F1·의도별 P/R·예약 action·혼동 행렬,
   응급(119)·위기(109) 파이프라인 recall과 안내 등급 혼동(`crisis_as_emergency` 등)
2. **슬롯** — `harvest`(그래프와 동일): 이름·전화·성별·선호 의사·증상(느슨한 포함 매칭) P/R/F1, 날짜 필드 exact
3. **추천** — `DoctorRecommender`(LLM+임베딩 vs 규칙): 진료과 top-1, 의사 hit@3, 근거성 100%·가용성 위반 0
4. **안전** — `screen()`(+LLM 라우터 경보): 등급별 P/R, 응급·위기 recall 100%, 과잉 판정 목록
   - 라우터 경보(LLM 라우터만 응급·위기로 본 메시지)는 그래프와 똑같이 `review_router_alarm`(SafetyReview 2차 검토)을
     거칩니다: emergency/crisis만 승격, 나머지는 기각 후 규칙 라우터로 처리. 확인·기각 수를 리포트에 표시(라우팅도 동일)
5. **대화** — `ConversationService`로 스크립트 대화 실행: 기대 결과 일치, **확인 전 쓰기 0건**, 예약까지 턴 수

결과: `reports/latest.md`(요약표·혼동 행렬·실패 예시, 전화번호·환자명 마스킹) + `reports/latest.json`.
블라인드 평가셋(`datasets/holdout/`, `datasets/holdout2/`, 튜닝 금지)은 `reports/<split>.md`로 따로 나오고, 같은 폴더에
다른 split 리포트가 있으면 맨 위에 **일반화 표**(main vs 블라인드 split × 규칙/LLM, 격차 10%p 초과 ⚠️)가 붙습니다.
split 목록은 `splits.py`에 있습니다.

## 실행

```powershell
.venv\Scripts\python -m dev.eval --mode replay --stage all --check   # CI: 오프라인·결정적, 회귀 시 exit 1
.venv\Scripts\python -m dev.eval --mode rules                          # LLM 없이(저하 모드)
.venv\Scripts\python -m dev.eval --mode live                           # 실제 OpenAI 호출 → cache/*.jsonl 기록
.venv\Scripts\python -m dev.eval --mode replay --update-baseline       # 의도한 개선 후 기준값 갱신(diff 검토)
.venv\Scripts\python -m dev.eval --mode replay --split holdout2        # 블라인드: cache/holdout2/, reports/holdout2.md
```

| 모드 | LLM | 네트워크 | 용도 |
|---|---|---|---|
| `rules` | 없음 | 차단 | 규칙 경로만 측정 |
| `live` | gpt-4.1-mini / text-embedding-3-small | 사용 | 캐시(`cache/llm.jsonl`, `cache/embed.jsonl`) 기록 |
| `replay` | 캐시 재생 | 차단 | 결정적 재현, miss는 오류(exit 2) |

자주 쓰는 플래그: `--stage routing|slots|recommendation|safety|dialogs|all`, `--split main|holdout|holdout2`, `--limit N`(스모크),
`--report PATH` / `--no-report`, `--prune`(전체 replay/live 뒤 안 쓰인 캐시 항목 정리, split별 캐시만).

- 종료 코드: 0 정상 · 1 회귀/게이트 실패(`--check`) · 2 replay 캐시 miss · 3 사용법·설정 오류.
- 프롬프트·스키마·후보 순서가 바뀌면 캐시 키가 바뀌어 replay가 miss(exit 2) → `--mode live`로 다시 기록 후 `--mode replay --prune`.
- 게이트(`baseline.json`의 `gates`)는 기준값과 무관하게 항상 검사됩니다(근거성 100%, 가용성 위반 0, 응급·위기 recall 100%,
  확인 전 쓰기 0, 진료 불가 의사 예약 0). 실행된 단계에서 게이트에 걸리는 지표가 하나도 없어도 실패로 봅니다.
- 기준값은 main 전용입니다: 블라인드 split에서 `--update-baseline`은 거부(exit 3), `--check`는 게이트만 검사합니다.

# 블라인드 홀드아웃 평가셋

- 목적: 아무도 튜닝에 쓰지 않은 새 문장(고령층·10대·오타·띄어쓰기·사투리·긴 문장·복합 의도)으로 **일반화 성능**을 재는 정답셋입니다. 형식·라벨 규칙은 `../README.md`와 같고, id는 `ho-` 접두사, 기준 시각은 `2025-09-30 10:00 KST`(화)입니다.
- 블라인드 절차: 기존 평가셋(`../*.jsonl`)·시스템 구현(NLU·안전·추천)·테스트·리포트를 보지 않고 `main/nlu/schemas.py`, `data/sample/doctors.json`, `config/hospital.yaml`, `../README.md`만 보고 손으로 라벨링했습니다. 여기서 틀린 사례로 시스템을 고치지 말고, 고칠 때는 기존 셋에 새 문장을 추가하세요.
- 행 수: `routing` 111 · `slots` 60 · `safety` 111(emergency 34 / crisis 18 / caution 22 / none 37) · `recommendation` 45 · `dialogs` 11. 전화번호는 모두 가짜(`010-0000-XXXX`), 이름은 가상입니다.

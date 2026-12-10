# Week 10 결과 파일 복구 기록

- rl_log.csv: Week10_demo.ipynb의 기존 실행 출력에서 원본 로그 31행 추출.
- rl_result.json: 기존 시작 정책과 ppo_best.onnx를 동일한 평가 조건으로 재평가.
- ONNX 재평가로 인해 원래 PyTorch 평가와 미세한 수치 차이가 발생할 수 있음.
- 추가 학습 없이 기존 모델 사용.

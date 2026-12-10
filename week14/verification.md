# 최종 모델 검증 기록

- 검증일: 2026-12-10
- 모델: v54_epoch10
- 파일: week14/my_policy_best.onnx
- TinyTrack: 0.3.1
- NumPy: 2.2.6
- ONNX: 1.23.2
- ONNX Runtime: 1.23.2

## 성능 재현성

| Level | Score | Completion | Offtrack |
|---|---:|---:|---:|
| L1 | 90.69 | 100% | 0% |
| L2 | 85.96 | 100% | 0% |
| L3 | 90.68 | 100% | 0% |
| L4 | 89.86 | 100% | 0% |
| L5 | 83.14 | 100% | 10% |

- L1~L4 평균: 89.30
- 전체 레벨 평균: 88.07
- 기존 self_eval.json과 표시 점수 일치

## ONNX 배포 검사

| 항목 | 결과 |
|---|---|
| ONNX 그래프 | PASS |
| 입력 이름 | PASS |
| 입력 크기 | PASS |
| 입력 자료형 | PASS |
| 출력 이름 | PASS |
| 출력 자료형 | PASS |
| Batch 1 | PASS |
| Batch 8 | PASS |
| 유한값 검사 | PASS |
| 출력 범위 | PASS |
| 지연시간 | PASS |

## 추론 성능

- Model size: 2335 KiB
- CPU inference threads: 2
- Warm-up: 50회
- Measurement: 1000회
- P50 latency: 0.196 ms
- P99 latency: 0.216 ms
- P99 latency budget: 33 ms
- 최종 검사 결과: PASS

## 검증 범위 및 한계

제출용 저장소에 포함된 ONNX 모델을 직접 평가하여
기존 최종 점수의 재현성을 확인하였다.

배포 지연시간은 실험 PC에서 측정한 값으로,
하드웨어 및 시스템 상태에 따라 달라질 수 있다.

전체 학습 과정의 독립적인 재현성과
최종 PyTorch 모델과의 출력 일치 여부는
이번 검증 범위에 포함하지 않았다.

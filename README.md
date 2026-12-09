# ai-application-2026

AI Application 수업에서 진행한 실습 및 과제를 정리한 저장소입니다.

## 실습
- `Week01_demo.ipynb` : 1, 2주차 실습
- `Week02_demo.ipynb` : 1, 2주차 실습

## 과제
- `과제1_202412315박소현.ipynb` : 과제 1

## 사용 환경
- Google Colab
- Python
- GitHub

## 목적
AI Application 수업에서 작성한 실습 코드와 과제를 저장하고 관리하기 위해 만든 저장소입니다.

## Files

```text
ai-application-2026/
├── .gitignore
├── README.md
├── Week01_demo.ipynb
├── Week02_demo.ipynb
└── 과제1_202412315박소현.ipynb

---

# Week 14. 자율주행 정책 성능 개선

## 프로젝트 목표

TinyTrack 시뮬레이션 환경에서 카메라 기반 자율주행 정책을 개선하고, 외란 및 외관 변화, 고속 주행 환경에 대한 강건성을 검증한다.

## 적용 기술

- Behavior Cloning (BC)
- DAgger
- Domain Randomization
- PPO Reinforcement Learning
- Multi-task Learning
- Geometry CNN
- Adaptive Controller
- Residual PPO
- Oracle 기반 성능 저하 원인 분석

## 최종 모델 구조

RGB Image → Geometry CNN → Adaptive Controller + Residual PPO → Steering

최종 모델: **v54_epoch10**

## 최종 확정 평가 결과

| Level | Score |
|---|---:|
| L1 | 90.69 |
| L2 | 85.96 |
| L3 | 90.68 |
| L4 | 89.86 |
| L5 (Bonus) | 83.14 |
| L1-L4 평균 | 89.30 |
| 전체 평균 | 88.07 |

평가 조건: 공개 트랙 A, B, C 및 랜덤 트랙 101, 202, Style seed 7, 평가 시드 0/1/2, 시드별 에피소드 2회.

## 주요 개선 결과

Oracle 실험을 통해 CNN의 상태 추정 오차가 L5 성능 저하의 주요 원인임을 확인하였다.

기존 Residual PPO Actor를 동결하고 학습 이미지 30,000장과 검증 이미지 5,000장을 활용하여 Geometry CNN을 집중적으로 미세조정하였다. 총 12 Epoch를 학습하였으며, Epoch 10 모델을 최종 선정하였다.

| Metric | v44 | v54 |
|---|---:|---:|
| L5 점수 | 63.08 | 83.14 |
| L5 완주도 | 91.79% | 100% |
| L5 이탈률 | 43.33% | 10.00% |
| 조향 MAE | 0.0485 | 0.0361 |

## 실험 결과 시각화

### 전체 개선 곡선

![Improvement Curve](week14/improvement_curve.png)

### Oracle 기반 원인 분석

![Oracle Analysis](week14/figures/geometry_oracle_comparison.png)

### Geometry CNN 학습 결과

![Geometry Training](week14/figures/geometry_learning_curve.png)

### 최종 확정 평가

![Final Evaluation](week14/figures/confirmed_comparison.png)

## ONNX 배포 검증

| Item | Result |
|---|---|
| Input | image (N, 3, 66, 200) |
| Output | steer (N, 1) |
| Model Size | 2335 KB |
| P99 Latency | 0.384 ms |
| Deployment Check | PASS |

추론 지연시간은 실험 PC에서 측정하였다.

## 제출 파일

| File | Description |
|---|---|
| week14/improve.ipynb | 개선 실험 노트북 |
| week14/experiments.csv | 주요 실험 기록 |
| week14/improvement_curve.png | 성능 개선 곡선 |
| week14/my_policy_best.onnx | 최종 배포 모델 |
| week14/self_eval.json | 최종 평가 결과 |
| week14/figures/ | 주요 실험 그래프 |
| week14/logs/ | 세부 실험 기록 |

전체 학습 재실행에는 이전 실험 데이터 및 중간 체크포인트가 필요하다. 독립적인 전체 학습 재현성은 아직 검증하지 않았다.

탐색 평가와 확정 평가를 구분하였으며, 개별 진단 실험 및 실패 사례는 logs 폴더에 보존하였다.
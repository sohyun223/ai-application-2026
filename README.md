# AI Application 2026

인공지능응용 수업의 주차별 실습, 과제 및
TinyTrack 기반 자율주행 정책 성능 개선 프로젝트입니다.

- 학번: 202412315
- 이름: 박소현
- 개발 환경: Ubuntu / VS Code / Python / PyTorch
- 배포 환경: ONNX Runtime / CPU
- 시뮬레이터: TinyTrack 0.3.1

## 최종 성과

최종 모델: **v54_epoch10**

- 공식 평가 대상 L1~L4 평균: **89.30**
- L1~L5 전체 평균: **88.07**
- 전체 레벨 평균 완주도: **100%**
- L1~L4 이탈률: **0%**
- ONNX 배포 규격 검사: **PASS**
- 제출 모델 평가 점수 재현 완료 (2026-12-10)

## 과제

| 과제 | 내용 | 제출 파일 |
|---|---|---|
| 1 | NumPy 및 Pandas 기초 | [Notebook](과제1_202412315_박소현.ipynb) |
| 2 | 데이터 정제 및 증강 | [hw2](hw2/) |
| 3 | 미세조정 및 ONNX 배포 | [hw3](hw3/) |
| 4 | 강화학습 및 PPO 구현 | [과제4](과제4/) |

## 주차별 실습

| 주차 | 주요 내용 | 결과 |
|---|---|---|
| 1~2 | Python 및 인공지능 기초 | [Week01](Week01_demo.ipynb) / [Week02](Week02_demo.ipynb) |
| 3 | 조향 모델 및 폐루프 평가 | [week03](week03/) |
| 4 | 전문가 데이터 수집 | [week04](week04/) |
| 5 | 데이터 정제 및 증강 | [week05](week05/) |
| 6 | Behavior Cloning 및 Fine-tuning | [week06](week06/) |
| 7 | DAgger 및 정책 v2 | [week07](week07/) |
| 8 | 모듈형과 E2E 비교 | [week08](week08/) |
| 10 | PPO 강화학습 | [week10](week10/) |
| 11 | 백본 모델 및 도메인 랜덤화 | [week11](week11/) |
| 12 | Attention 및 자가 평가 | [week12](week12/) |
| 13 | 양자화, OOD 및 배포 검사 | [week13](week13/) |
| 14 | 최종 자율주행 정책 개선 | [week14](week14/) |

## 최종 모델 실행 방법

### 1. 저장소 다운로드

```bash
git clone https://github.com/sohyun223/ai-application-2026.git
cd ai-application-2026
```

### 2. 평가 환경 구축

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_eval.txt
```

### 3. 최종 모델 평가

```bash
python -u evaluate_final.py
```

기대 결과:

```text
L1: 90.69 | Completion=100.00% | Offtrack=0.00%
L2: 85.96 | Completion=100.00% | Offtrack=0.00%
L3: 90.68 | Completion=100.00% | Offtrack=0.00%
L4: 89.86 | Completion=100.00% | Offtrack=0.00%
L5: 83.14 | Completion=100.00% | Offtrack=10.00%
L1-L4 Mean: 89.3
All Levels Mean: 88.07
```

최종 ONNX 모델 평가에는 GPU와 별도의 학습 데이터가
필요하지 않습니다.

전체 학습을 다시 수행하는 경우에는 기존 실습 순서에
따라 데이터셋과 중간 체크포인트를 준비해야 합니다.
대용량 학습 데이터와 체크포인트는 GitHub에서 제외하였습니다.

## 주요 파일

```text
ai-application-2026/
├── README.md
├── requirements_lab.txt
├── requirements_eval.txt
├── tinytrack.py
├── evaluate_final.py
├── Week*_demo.ipynb
├── hw2/
├── hw3/
├── 과제4/
├── week03/ ~ week13/
└── week14/
    ├── improve.ipynb
    ├── experiments.csv
    ├── improvement_curve.png
    ├── my_policy_best.onnx
    ├── self_eval.json
    ├── verification.md
    ├── figures/
    └── logs/
```

최종 검증 상세 기록: [verification.md](week14/verification.md)

---

## Week 14. 자율주행 정책 성능 개선

### 프로젝트 목표

TinyTrack 시뮬레이션 환경에서 카메라 기반 자율주행 정책을 개선하고, 외란 및 외관 변화, 고속 주행 환경에 대한 강건성을 검증한다.

### 적용 기술

- Behavior Cloning (BC)
- DAgger
- Domain Randomization
- PPO Reinforcement Learning
- Multi-task Learning
- Geometry CNN
- Adaptive Controller
- Residual PPO
- Oracle 기반 성능 저하 원인 분석

### 최종 모델 구조

RGB Image → Geometry CNN → Adaptive Controller + Residual PPO → Steering

최종 모델: **v54_epoch10**

### 최종 확정 평가 결과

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

### 주요 개선 결과

Oracle 실험을 통해 CNN의 상태 추정 오차가 L5 성능 저하의 주요 원인임을 확인하였다.

기존 Residual PPO Actor를 동결하고 학습 이미지 30,000장과 검증 이미지 5,000장을 활용하여 Geometry CNN을 집중적으로 미세조정하였다. 총 12 Epoch를 학습하였으며, Epoch 10 모델을 최종 선정하였다.

| Metric | v44 | v54 |
|---|---:|---:|
| L5 점수 | 63.08 | 83.14 |
| L5 완주도 | 91.79% | 100% |
| L5 이탈률 | 43.33% | 10.00% |
| 조향 MAE | 0.0485 | 0.0361 |

### 실험 결과 시각화

#### 전체 개선 곡선

![Improvement Curve](week14/improvement_curve.png)

#### Oracle 기반 원인 분석

![Oracle Analysis](week14/figures/geometry_oracle_comparison.png)

#### Geometry CNN 학습 결과

![Geometry Training](week14/figures/geometry_learning_curve.png)

#### 최종 확정 평가

![Final Evaluation](week14/figures/confirmed_comparison.png)

### ONNX 배포 검증

| Item | Result |
|---|---|
| Input | image (N, 3, 66, 200) |
| Output | steer (N, 1) |
| Model Size | 2335 KB |
| P99 Latency | 0.384 ms |
| Deployment Check | PASS |

추론 지연시간은 실험 PC에서 측정하였다.

### 제출 파일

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

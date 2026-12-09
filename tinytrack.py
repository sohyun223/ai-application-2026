# -*- coding: utf-8 -*-
"""
tinytrack — E2E 자율주행 수업용 경량 시뮬레이터 (순수 Python + numpy)

    카메라 이미지(66×200) → 조향(-1~1) 정책을 학습·배포·폐루프 평가하기 위한 최소 환경.
    3주차 합성 트랙 렌더러를 트랙·차량 운동학·데이터 수집·평가·ONNX 정책까지 확장한 것.

주요 API
    Track.preset("A"|"B"|"C") / Track.random(seed)        트랙(곡률 프로파일)
    Env(track, style, noise, disturb)                      Gym 스타일 환경: reset() / step(steer)
    render(d, psi, kappa, ...)                             상태 → 카메라 이미지
    expert_steer(d, psi, kappa)                            상태를 아는 전문가 규칙
    collect(policy, track, n_steps, noise_inject=...)      (이미지, 조향, 상태) 데이터셋 수집
    save_npz / load_npz / merge / split_by_run             데이터셋 입출력·분할
    OnnxPolicy(path) / TorchPolicy(model) / ExpertPolicy() 정책 래퍼 (obs, state) -> steer
    evaluate(policy, tracks, ...)                          폐루프 평가: 완주율·이탈·평균|d|
    make_model() / train_bc(...) / export_onnx(...)        (torch 필요) PilotNet 학습·내보내기
    dagger_collect(policy, track, ...)                     정책이 방문한 상태에 전문가 라벨 (7주차)

단위: 도로 반폭 0.5 m, 속도 0.5 m/s, 최대 요레이트 1 rad/s, 시간 간격 0.1 s.
torch 는 make_model/train_bc/export_onnx/TorchPolicy 에서만 지연 import 됨.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

__version__ = "0.3.1"

# ---------------------------------------------------------------- 상수 (물리 단위계)
H, W = 66, 200                 # 카메라 이미지 크기
ROAD_HALF = 0.5                # 도로 반폭 (m)
V = 0.5                        # 속도 (m/s)
OMEGA_MAX = 1.0                # 조향 ±1 에 해당하는 최대 요레이트 (rad/s)
DT = 0.1                       # 시뮬레이션 시간 간격 (s)
KAPPA_MAX = 0.25               # 최대 도로 곡률 (1/m)
F_PX, CAM_H, Y_HORIZON = 160.0, 0.2, 10   # 초점거리(px), 카메라 높이(m), 지평선 행

DEFAULT_STYLE = dict(
    sky=(0.55, 0.70, 0.90), grass=(0.35, 0.55, 0.30), road=(0.42, 0.42, 0.45),
    lane=(0.95, 0.95, 0.95), dash=(0.90, 0.80, 0.20),
    brightness=1.0,            # 전체 밝기 배율 (도메인 랜덤화용)
    lane_width=0.04,           # 차선 폭 (m)
    shadow=0.0,                # 0.3.1: 노면 위 그림자 띠 강도 (0~1) — 프레임마다 위치 무작위
    lane_gap=0.0,              # 0.3.1: 차선이 끊기는 비율 (행 단위 dropout, 0~1) — 마모된 차선
)

DEFAULT_DISTURB = dict(every=50, d=0.35, psi=0.3)   # 폐루프 평가용 외란 (웅덩이·돌풍)

# 챌린지 난이도 레벨 (0.3.x). L1~L4 는 규칙 전문가가 완주하는 범위(전문가 83~90점) 안에서만 올린 것 — 외란 배율 상한 1.2 (1.5 는 어떤 정책도 완주 불가),
# 속도 1.3× 는 외란 주기 50 과 함께(주기 40 이면 전문가도 미완주). L5 는 전문가도 완주 못 하는 '보너스' 구간 (RL 정책만 살아남음) — 공식 점수에 넣지 않는다.
# L3 는 외란을 1.0× 로 두고 '저조도(밝기 0.35) + 센서 노이즈 0.12 + 색 랜덤화' — 색·그림자·차선 끊김만으로는 PilotNet 이 이미 강건해 변별력이 없었고,
# 외란 1.2× 와 겹치면 모든 정책이 무너져 축이 섞였음(2026-09 검증). 각 레벨은 한 축씩: L2 복구, L3 저조도·노이즈, L4 속도.
CHALLENGE_LEVELS = {
    "L1": dict(name="기본",      disturb_scale=1.0, every=50, style_strength=0.0, noise=0.02, kmax=0.25, speed=1.0, official=True),
    "L2": dict(name="외란 강화", disturb_scale=1.2, every=40, style_strength=0.0, noise=0.02, kmax=0.25, speed=1.0, official=True),
    "L3": dict(name="저조도·노이즈", disturb_scale=1.0, every=50, style_strength=1.0, noise=0.12, kmax=0.25, speed=1.0, official=True, brightness=0.35),
    "L4": dict(name="고속",      disturb_scale=1.2, every=50, style_strength=1.0, noise=0.05, kmax=0.25, speed=1.3, official=True),
    "L5": dict(name="극한(보너스)", disturb_scale=1.2, every=40, style_strength=1.0, noise=0.05, kmax=0.25, speed=1.5, official=False),
}


def _rng(seed):
    return np.random.RandomState(seed) if not isinstance(seed, np.random.RandomState) else seed


# ================================================================ Track
class Track:
    """구간별 곡률로 정의된 트랙. segments = [(길이 m, 곡률 1/m), ...] 이 주기적으로 반복된다."""

    def __init__(self, segments, name="custom"):
        self.segments = [(float(L), float(k)) for L, k in segments]
        self.name = name
        self.length = float(sum(L for L, _ in self.segments))
        self._cum = np.cumsum([0.0] + [L for L, _ in self.segments])

    def kappa_at(self, s):
        s = s % self.length
        i = int(np.searchsorted(self._cum, s, side="right") - 1)
        return self.segments[min(max(i, 0), len(self.segments) - 1)][1]

    def profile(self, ds=0.1):
        ss = np.arange(0, self.length, ds)
        return ss, np.array([self.kappa_at(s) for s in ss])

    def centerline(self, ds=0.05):
        """곡률을 적분해 트랙 중심선 (x, y) 좌표를 만든다 (시각화용)."""
        ss, ks = self.profile(ds)
        th = np.cumsum(ks) * ds
        xs = np.cumsum(np.cos(th)) * ds
        ys = np.cumsum(np.sin(th)) * ds
        return xs, ys

    @staticmethod
    def preset(name="A"):
        name = str(name).upper()
        if name == "A":     # 완만한 타원형: 직선 + 좌회전
            return Track([(4, 0.0), (6.28, 0.25), (4, 0.0), (6.28, 0.25)], "A")
        if name == "B":     # S자 포함: 좌우 번갈아
            return Track([(3, 0.0), (5, 0.2), (2, 0.0), (5, -0.2), (2, 0.0), (4, 0.15), (3, 0.0), (6, -0.1)], "B")
        if name == "C":     # 급커브 + 짧은 직선
            return Track([(2, 0.0), (4, 0.25), (1, 0.0), (4, -0.25), (2, 0.0), (3, 0.25), (1.5, 0.0), (5, -0.2), (2, 0.1)], "C")
        raise ValueError(f"unknown preset {name!r} (A/B/C)")

    @staticmethod
    def random(seed=0, n_seg=8, kmax=KAPPA_MAX):
        """미공개 변형 트랙 생성용. 같은 seed 면 같은 트랙."""
        rng = _rng(seed)
        segs = []
        for _ in range(n_seg):
            L = rng.uniform(1.5, 5.0)
            k = rng.choice([0.0, rng.uniform(-kmax, kmax)], p=[0.35, 0.65])
            segs.append((L, float(np.clip(k, -kmax, kmax))))
        return Track(segs, f"rand{seed}")

    def __repr__(self):
        return f"Track({self.name}, length={self.length:.1f}m, segments={len(self.segments)})"


# ================================================================ 렌더러
def render(d, psi, kappa, noise=0.0, style=None, rng=None):
    """차량 상태 (d, psi, kappa) → 66×200×3 uint8 카메라 이미지."""
    st = dict(DEFAULT_STYLE, **(style or {}))
    rng = _rng(rng) if rng is not None else np.random
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:Y_HORIZON + 1] = st["sky"]
    img[Y_HORIZON + 1:] = st["grass"]
    rows = np.arange(Y_HORIZON + 4, H)
    z = F_PX * CAM_H / (rows - Y_HORIZON)                  # 각 행이 보는 거리 (m)
    xc = -d - z * np.tan(psi) + 0.5 * kappa * z ** 2       # 차선 중앙의 옆 위치 (m)

    def to_px(x):
        return W / 2 + F_PX * x / z

    left, right, center = to_px(xc - ROAD_HALF), to_px(xc + ROAD_HALF), to_px(xc)
    cols = np.arange(W)[None, :]
    road = (cols >= left[:, None]) & (cols <= right[:, None])
    lane_w = np.clip(F_PX * st["lane_width"] / z, 1.0, 12.0)[:, None]
    lane = (np.abs(cols - left[:, None]) < lane_w) | (np.abs(cols - right[:, None]) < lane_w)
    dash = (np.abs(cols - center[:, None]) < lane_w * 0.6) & ((z[:, None] // 0.5).astype(int) % 2 == 0)
    if st.get("lane_gap", 0) > 0:                          # 0.3.1: 차선 끊김 — 행 블록(4행) 단위로 차선 픽셀 제거
        gap = np.repeat(rng.rand((len(rows) + 3) // 4) < st["lane_gap"], 4)[:len(rows)]
        lane[gap] = False
        dash[gap] = False
    block = img[rows]
    block[road] = st["road"]
    block[lane] = st["lane"]
    block[dash] = st["dash"]
    if st.get("shadow", 0) > 0:                            # 0.3.1: 그림자 띠 1~3개 — 노면·차선 모두 어두워짐 (색이 아니라 형태를 보게)
        for _ in range(rng.randint(1, 4)):
            r0 = rng.randint(0, max(1, len(rows) - 6)); r1 = min(len(rows), r0 + rng.randint(4, 16))
            block[r0:r1] *= (1.0 - st["shadow"] * rng.uniform(0.5, 0.9))
    img[rows] = block
    img *= st["brightness"]
    if noise > 0:
        img += rng.normal(0, noise, img.shape).astype(np.float32)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def random_style(seed=0, strength=1.0):
    """도메인 랜덤화: 색·밝기·차선 폭을 무작위로 바꾼 스타일 (11주차)."""
    rng = _rng(seed)
    jit = lambda c, s: tuple(float(np.clip(v + rng.uniform(-s, s), 0, 1)) for v in c)
    return dict(
        sky=jit(DEFAULT_STYLE["sky"], 0.25 * strength), grass=jit(DEFAULT_STYLE["grass"], 0.25 * strength),
        road=jit(DEFAULT_STYLE["road"], 0.15 * strength), lane=jit(DEFAULT_STYLE["lane"], 0.15 * strength),
        dash=jit(DEFAULT_STYLE["dash"], 0.25 * strength),
        brightness=float(np.clip(1.0 + rng.uniform(-0.35, 0.35) * strength, 0.25, 1.4)),
        lane_width=float(np.clip(0.04 + rng.uniform(-0.02, 0.03) * strength, 0.015, 0.08)),
        shadow=float(np.clip(rng.uniform(0.4, 0.8) * strength, 0.0, 1.0)),          # 0.3.1
        lane_gap=float(np.clip(rng.uniform(0.15, 0.35) * strength, 0.0, 0.6)),      # 0.3.1
    )


# ================================================================ 전문가
def expert_steer(d, psi, kappa, kd=2.0, kpsi=1.5, speed=1.0):
    """상태를 정확히 아는 규칙 기반 전문가: 중앙 복귀 피드백 + 곡률 피드포워드 (speed = 속도 배율)."""
    return float(np.clip(-(kd * d + kpsi * psi) + V * speed * kappa / OMEGA_MAX, -1.0, 1.0))


def level_eval_kwargs(level="L1", style_seed=None):
    """챌린지 레벨 → evaluate() 키워드 (disturb, noise, style, speed). 미공개 트랙은 level_hidden_tracks() 로."""
    L = CHALLENGE_LEVELS[level]
    style = random_style(style_seed if style_seed is not None else 0, strength=L["style_strength"]) if L["style_strength"] > 0 else None
    if L.get("brightness") is not None:                     # 저조도 레벨: 밝기를 고정값으로 (색 랜덤화 위에)
        style = dict(style or {}); style["brightness"] = L["brightness"]
    return dict(disturb=dict(every=L["every"], d=0.35 * L["disturb_scale"], psi=0.3 * L["disturb_scale"]),
                noise=L["noise"], style=style, speed=L["speed"])


def level_hidden_tracks(level="L1", seeds=(101, 202)):
    """챌린지 레벨의 미공개 트랙 (급곡률 레벨은 kmax 를 올린 랜덤 트랙)."""
    return [Track.random(s, kmax=CHALLENGE_LEVELS[level]["kmax"]) for s in seeds]


# ================================================================ Env
class Env:
    """Gym 스타일 환경.  obs = 카메라 이미지(uint8 66×200×3), action = 조향 스칼라 (-1~1)."""

    def __init__(self, track=None, style=None, noise=0.02, seed=0, max_steps=1500, disturb=None, speed=1.0):
        self.track = track if track is not None else Track.preset("A")
        self.style = style
        self.noise = noise
        self.max_steps = max_steps
        self.disturb = disturb          # None 또는 dict(every, d, psi)
        self.speed = float(speed)       # 속도 배율 (실제 속도 = V × speed). 이미지에는 안 보임 — 0.3.0
        self.rng = _rng(seed)
        self.reset(seed=seed)

    # ---- 상태 ----
    @property
    def state(self):
        return (self.d, self.psi, self.track.kappa_at(self.s), self.s)

    def _obs(self):
        return render(self.d, self.psi, self.track.kappa_at(self.s), self.noise, self.style, self.rng)

    def reset(self, seed=None, d0=0.0, psi0=0.0, s0=0.0):
        if seed is not None:
            self.rng = _rng(seed)
        self.d, self.psi, self.s, self.t = float(d0), float(psi0), float(s0), 0
        self.progress = 0.0
        return self._obs()

    def step(self, steer):
        steer = float(np.clip(steer, -1.0, 1.0))
        self.t += 1
        if self.disturb and self.t % self.disturb["every"] == 0:
            self.d = float(np.clip(self.d + self.rng.choice([-1, 1]) * self.disturb["d"], -ROAD_HALF, ROAD_HALF))
            self.psi = float(np.clip(self.psi + self.rng.choice([-1, 1]) * self.disturb["psi"], -1.0, 1.0))
        kappa = self.track.kappa_at(self.s)
        v = V * self.speed
        self.psi = float(np.clip(self.psi + DT * (OMEGA_MAX * steer - v * kappa), -1.0, 1.0))
        self.d += DT * v * math.sin(self.psi)
        ds = DT * v * math.cos(self.psi)
        self.s += ds
        self.progress += ds
        off = abs(self.d) > ROAD_HALF
        reward = 1.0 - abs(self.d) / ROAD_HALF - 0.1 * abs(steer) - (5.0 if off else 0.0)
        terminated = bool(off)
        truncated = self.t >= self.max_steps
        info = dict(d=self.d, psi=self.psi, kappa=kappa, s=self.s, progress=self.progress, offtrack=off)
        return self._obs(), reward, terminated, truncated, info


# ================================================================ 정책 래퍼
class ExpertPolicy:
    """상태를 보는 전문가 (이미지는 무시)."""
    def __init__(self, kd=2.0, kpsi=1.5, speed=1.0):
        self.kd, self.kpsi, self.speed = kd, kpsi, speed    # speed: 환경 속도 배율과 맞추면 곡률 피드포워드가 정확

    def __call__(self, obs, state):
        d, psi, kappa = state[0], state[1], state[2]
        return expert_steer(d, psi, kappa, self.kd, self.kpsi, self.speed)


def preprocess(img):
    """uint8 (H,W,3) → float32 (1,3,H,W) 0~1.  학습·추론 모두 이 함수 하나를 쓴다 (전처리 불일치 방지)."""
    x = img.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class OnnxPolicy:
    """ONNX 파일로 만든 정책 (이미지만 본다). state 는 무시.

    threads: 추론 스레드 수를 명시한다. 명시하지 않으면 onnxruntime 이 코어 affinity 를 설정하는데,
             일부 코어가 꺼진 보드(Jetson Orin 전원 모드 등)에서는 그 단계에서 crash 한다. 노트북에서도 2 가 적당.
    """
    def __init__(self, path, providers=("CPUExecutionProvider",), threads=2):
        import onnxruntime as ort
        self.path = str(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.path, so, providers=list(providers))
        self.in_name = self.sess.get_inputs()[0].name

    def __call__(self, obs, state=None):
        return float(self.sess.run(None, {self.in_name: preprocess(obs)})[0].ravel()[0])


class TorchPolicy:
    """torch 모델로 만든 정책 (이미지만 본다)."""
    def __init__(self, model, device="cpu"):
        import torch
        self.torch, self.model, self.device = torch, model.to(device).eval(), device

    def __call__(self, obs, state=None):
        with self.torch.no_grad():
            x = self.torch.from_numpy(preprocess(obs)).to(self.device)
            return float(self.model(x).cpu().numpy().ravel()[0])


# ================================================================ 데이터 수집
def collect(policy, track, n_steps, seed=0, noise_inject=0.0, style=None, img_noise=0.0,
            disturb=None, expert=None, reset_spread=0.15, noise_hold=8, verbose=False, speed=1.0):
    """정책으로 주행하며 (이미지, 전문가 조향, 상태)를 기록한다.

    noise_inject : 실행하는 조향에 더하는 가우시안 노이즈 σ (라벨은 깨끗한 전문가 조향) — 복구 데이터 생성용
    noise_hold   : 노이즈 값을 유지하는 스텝 수 (기본 8 = 0.8 s). 매 스텝 독립이면 평균이 0으로 상쇄되어 차가 안 밀린다
    img_noise    : 저장 이미지의 노이즈 (기본 0 — 노이즈는 학습 시 증강으로 넣는다. 0이면 npz 가 50배 작아짐)
    expert       : 라벨을 만드는 전문가 (기본 ExpertPolicy). policy 가 전문가면 그대로.
    reset_spread : 이탈로 에피소드가 끝나면 이 퍼짐으로 새 시작 상태를 뽑는다
    반환         : dict(images uint8 (N,66,200,3), steers f32 (N,), states f32 (N,4)=(d,psi,kappa,s), run_id i64 (N,))
    """
    expert = expert or ExpertPolicy()
    rng = _rng(seed)
    env = Env(track, style=style, noise=img_noise, seed=int(rng.randint(1 << 30)), max_steps=10 ** 9, disturb=disturb, speed=speed)
    images = np.zeros((n_steps, H, W, 3), dtype=np.uint8)
    steers = np.zeros(n_steps, dtype=np.float32)
    states = np.zeros((n_steps, 4), dtype=np.float32)
    run_id = np.zeros(n_steps, dtype=np.int64)
    obs = env.reset(d0=rng.normal(0, reset_spread * 0.5), psi0=rng.normal(0, reset_spread * 0.5))
    run, cur_noise = 0, 0.0
    for i in range(n_steps):
        st = env.state
        label = expert(obs, st)
        a = policy(obs, st)
        if noise_inject > 0:
            if i % max(1, noise_hold) == 0:
                cur_noise = float(rng.normal(0, noise_inject))
            a = float(np.clip(a + cur_noise, -1, 1))
        images[i], steers[i], states[i], run_id[i] = obs, label, st, run
        obs, _, term, _, _ = env.step(a)
        if term:
            run += 1
            obs = env.reset(d0=float(np.clip(rng.normal(0, reset_spread), -0.45, 0.45)),
                            psi0=float(np.clip(rng.normal(0, reset_spread), -0.5, 0.5)))
        if verbose and (i + 1) % 500 == 0:
            print(f"  collected {i + 1}/{n_steps}")
    return dict(images=images, steers=steers, states=states, run_id=run_id)


def dagger_collect(policy, track, n_steps, seed=0, **kw):
    """DAgger: '학습된 정책'이 방문한 상태에 전문가 라벨을 붙인 데이터 (7주차)."""
    return collect(policy, track, n_steps, seed=seed, noise_inject=0.0, **kw)


def merge(*datasets):
    out = {}
    offset = 0
    parts = {k: [] for k in ("images", "steers", "states", "run_id")}
    for ds in datasets:
        for k in ("images", "steers", "states"):
            parts[k].append(ds[k])
        parts["run_id"].append(ds["run_id"] + offset)
        offset += int(ds["run_id"].max()) + 1 if len(ds["run_id"]) else 0
    for k, v in parts.items():
        out[k] = np.concatenate(v) if v else np.zeros(0)
    return out


def save_npz(path, ds, **meta):
    np.savez_compressed(path, meta=json.dumps(meta), **ds)
    return os.path.getsize(path)


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    ds = {k: z[k] for k in ("images", "steers", "states", "run_id")}
    ds["meta"] = json.loads(str(z["meta"])) if "meta" in z else {}
    return ds


def split_by_run(ds, val_frac=0.2, seed=0):
    """주행(run) 단위 분할 — 프레임을 섞어 나누면 데이터 누수."""
    runs = np.unique(ds["run_id"])
    rng = _rng(seed)
    rng.shuffle(runs)
    n_val = max(1, int(round(len(runs) * val_frac))) if len(runs) > 1 else 0
    val_runs = set(runs[:n_val].tolist())
    va = np.array([r in val_runs for r in ds["run_id"]])
    pick = lambda m: {k: ds[k][m] for k in ("images", "steers", "states", "run_id")}
    return pick(~va), pick(va)


def summarize(ds):
    st = ds["states"]
    return dict(n=int(len(ds["steers"])), runs=int(len(np.unique(ds["run_id"]))),
                straight_frac=float((np.abs(ds["steers"]) < 0.1).mean()),
                abs_d_max=float(np.abs(st[:, 0]).max()), abs_d_mean=float(np.abs(st[:, 0]).mean()),
                edge_frac=float((np.abs(st[:, 0]) > 0.3).mean()))


# ================================================================ 평가
def evaluate(policy, tracks=("A", "B", "C"), n_episodes=1, max_steps=1500, seed=0,
             disturb=DEFAULT_DISTURB, noise=0.02, style=None, verbose=False, speed=1.0):
    """폐루프 평가. 에피소드는 이탈하거나 max_steps 에 도달하면 끝난다.

    completion : 1바퀴(트랙 길이) 대비 이탈 전 진행 거리 비율 (1.0 = 완주)
    반환 : dict(per_track={name: {...}}, completion, offtrack_rate, mean_abs_d, score)
    """
    per = {}
    for tr in tracks:
        track = Track.preset(tr) if isinstance(tr, str) else tr
        comps, offs, absd = [], 0, []
        for ep in range(n_episodes):
            env = Env(track, style=style, noise=noise, seed=seed + ep, max_steps=max_steps, disturb=disturb, speed=speed)
            obs = env.reset(seed=seed + ep)
            done = False
            while not done:
                a = policy(obs, env.state)
                obs, _, term, trunc, info = env.step(a)
                absd.append(abs(info["d"]))
                done = term or trunc
            comps.append(min(1.0, info["progress"] / track.length))
            offs += int(term)
        per[track.name] = dict(completion=float(np.mean(comps)), offtrack_rate=offs / n_episodes,
                               mean_abs_d=float(np.mean(absd)), steps=int(len(absd) / n_episodes))
        if verbose:
            print(f"  {track.name}: completion={per[track.name]['completion']:.2f} off={per[track.name]['offtrack_rate']:.2f} |d|={per[track.name]['mean_abs_d']:.3f}")
    comp = float(np.mean([v["completion"] for v in per.values()]))
    off = float(np.mean([v["offtrack_rate"] for v in per.values()]))
    mad = float(np.mean([v["mean_abs_d"] for v in per.values()]))
    score = 100.0 * comp * (1.0 - 0.5 * off) * (1.0 - min(mad / ROAD_HALF, 1.0) * 0.5)
    return dict(per_track=per, completion=comp, offtrack_rate=off, mean_abs_d=mad, score=score)


def leaderboard(results):
    """{이름: evaluate() 결과} → score 내림차순 리스트"""
    rows = [(name, r["score"], r["completion"], r["offtrack_rate"], r["mean_abs_d"]) for name, r in results.items()]
    return sorted(rows, key=lambda x: -x[1])


# ================================================================ 시각화
def plot_track(track, ax=None, title=None):
    import matplotlib.pyplot as plt
    xs, ys = track.centerline()
    ax = ax or plt.gca()
    ax.plot(xs, ys, color="#2563A8", lw=2)
    ax.plot(xs[0], ys[0], "o", color="#B05C10")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title or repr(track), fontsize=9)
    return ax


def show_frames(images, steers=None, n=10, title=None, idx=None):
    import matplotlib.pyplot as plt
    idx = np.linspace(0, len(images) - 1, n).astype(int) if idx is None else np.asarray(idx)
    if len(idx) == 0:
        print("(표시할 프레임이 없습니다)"); return None
    cols = min(5, len(idx)); rows = int(math.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 1.25 * rows + 0.6))
    for ax, i in zip(np.atleast_1d(axes).ravel(), idx):
        ax.imshow(images[i]); ax.axis("off")
        if steers is not None:
            ax.set_title(f"steer={steers[i]:+.2f}", fontsize=8)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    return fig


# ================================================================ torch (지연 import)
def make_model():
    """TinyPilotNet — NVIDIA PilotNet 골격 (conv5 + fc4), 입력 3×66×200, 출력 1."""
    import torch.nn as nn

    class TinyPilotNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 24, 5, stride=2), nn.ReLU(),
                nn.Conv2d(24, 36, 5, stride=2), nn.ReLU(),
                nn.Conv2d(36, 48, 5, stride=2), nn.ReLU(),
                nn.Conv2d(48, 64, 3), nn.ReLU(),
                nn.Conv2d(64, 64, 3), nn.ReLU())
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(64 * 1 * 18, 100), nn.ReLU(),
                nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10), nn.ReLU(), nn.Linear(10, 1))

        def forward(self, x):
            return self.head(self.features(x))

    return TinyPilotNet()


def load_model(path, device="cpu"):
    import torch
    m = make_model()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def _make_loader(ds, batch, shuffle, augment=None):
    import torch
    from torch.utils.data import Dataset, DataLoader

    class DS(Dataset):
        def __len__(self):
            return len(ds["steers"])

        def __getitem__(self, i):
            img, s = ds["images"][i], float(ds["steers"][i])
            if augment is not None:
                img, s = augment(img, s)
            x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            return x, torch.tensor([s], dtype=torch.float32)

    return DataLoader(DS(), batch_size=batch, shuffle=shuffle)


make_loader = _make_loader     # 공개 별칭: 학생이 직접 학습 루프를 쓸 때 사용


def train_bc(model, train_ds, val_ds=None, epochs=10, lr=1e-3, batch=64, device="cpu",
             augment=None, save_path=None, weights=None, verbose=True, freeze_features=False):
    """행동 복제 학습 루프 (forward → loss → zero_grad → backward → step).  history 를 반환."""
    import torch
    import torch.nn as nn
    model = model.to(device)
    if freeze_features:
        for p in model.features.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    crit = nn.MSELoss(reduction="none")
    if len(train_ds["steers"]) == 0:
        raise ValueError("train_ds 가 비어 있습니다 — 분할 비율 또는 run 수를 확인하세요")
    tl = _make_loader(train_ds, batch, True, augment)
    vl = _make_loader(val_ds, 256, False) if (val_ds is not None and len(val_ds["steers"]) > 0) else None   # run 이 1개면 검증셋이 빌 수 있음
    hist, best = dict(train=[], val=[]), float("inf")
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        hist["train"].append(tot / n)
        if vl is not None:
            model.eval(); vt, vn = 0.0, 0
            with torch.no_grad():
                for x, y in vl:
                    vt += crit(model(x.to(device)), y.to(device)).mean().item() * len(x); vn += len(x)
            v = vt / vn; hist["val"].append(v)
            if save_path and v < best:
                best = v; torch.save(model.state_dict(), save_path)
        elif save_path:
            torch.save(model.state_dict(), save_path)
        if verbose:
            vs = f"  val={hist['val'][-1]:.5f}" if vl is not None else ""
            print(f"epoch {ep + 1}/{epochs}  train={hist['train'][-1]:.5f}{vs}  ({time.time() - t0:.0f}s)")
    if save_path and vl is not None and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
    return hist


def export_onnx(model, path, opset=17):
    """레거시 exporter 로 ONNX 저장 (추가 패키지 불필요). 입력 'image' (N,3,66,200) float32 0~1, 출력 'steer'."""
    import torch
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, H, W)
    kw = dict(input_names=["image"], output_names=["steer"], dynamic_axes={"image": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kw)
    return str(path)


def offline_mae(policy, ds, n=None):
    """오프라인 지표: 데이터셋 이미지에 대한 예측 vs 전문가 라벨 MAE."""
    idx = np.arange(len(ds["steers"])) if n is None else np.linspace(0, len(ds["steers"]) - 1, n).astype(int)
    pred = np.array([policy(ds["images"][i], None) for i in idx])
    return float(np.abs(pred - ds["steers"][idx]).mean()), pred, idx


# ================================================================ 증강 (5주차)
def aug_flip(img, steer, p=0.5, rng=np.random):
    """좌우 반전: 이미지를 뒤집고 조향 부호를 바꾼다."""
    if rng.rand() < p:
        return img[:, ::-1], -steer
    return img, steer


def aug_shift(img, steer, max_px=20, gain=0.006, rng=np.random):
    """수평 시프트 (DAVE-2 의 좌우 카메라 흉내).

    이미지를 오른쪽(dx>0)으로 밀면 차선이 오른쪽에 보인다 = 차가 왼쪽으로 치우친 상황(d<0)
    → 전문가는 오른쪽(+)으로 꺾으므로 라벨을 +gain·dx 만큼 보정한다.
    이론값: 바닥 행 1 px ≈ z/F_PX ≈ 0.0037 m, Δsteer = −kd·Δd ≈ 2.0 × 0.0037 ≈ 0.0075/px (보수적으로 0.006)
    """
    dx = int(rng.randint(-max_px, max_px + 1))
    out = np.roll(img, dx, axis=1)
    if dx > 0:
        out[:, :dx] = img[:, :1]
    elif dx < 0:
        out[:, dx:] = img[:, -1:]
    return out, float(np.clip(steer + gain * dx, -1, 1))


def aug_brightness(img, steer, low=0.6, high=1.4, rng=np.random):
    f = rng.uniform(low, high)
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8), steer


def aug_noise(img, steer, sigma=5.0, rng=np.random):
    """센서 노이즈: 저장은 깨끗하게, 학습 때만 노이즈를 더한다 (평가 환경의 noise=0.02 ≈ 5/255)."""
    out = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), steer


def make_augment(flip=True, shift=True, brightness=True, noise=True, seed=0):
    rng = _rng(seed)

    def aug(img, steer):
        if flip:
            img, steer = aug_flip(img, steer, rng=rng)
        if shift:
            img, steer = aug_shift(img, steer, rng=rng)
        if brightness:
            img, steer = aug_brightness(img, steer, rng=rng)
        if noise:
            img, steer = aug_noise(img, steer, rng=rng)
        return img, steer

    return aug


def rebalance(ds, n_bins=21, max_per_bin=None, seed=0):
    """조향 히스토그램을 평평하게: 과다한 구간(직진)을 max_per_bin 으로 잘라낸다."""
    rng = _rng(seed)
    bins = np.linspace(-1, 1, n_bins + 1)
    which = np.clip(np.digitize(ds["steers"], bins) - 1, 0, n_bins - 1)
    counts = np.bincount(which, minlength=n_bins)
    cap = int(np.median(counts[counts > 0]) * 2) if max_per_bin is None else int(max_per_bin)
    keep = []
    for b in range(n_bins):
        idx = np.where(which == b)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return {k: ds[k][keep] for k in ("images", "steers", "states", "run_id")}


if __name__ == "__main__":     # 간단 자가 점검
    for name in "ABC":
        r = evaluate(ExpertPolicy(), [name], n_episodes=1, max_steps=800)
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r["per_track"][name].items()})

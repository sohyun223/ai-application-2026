# Week 14: high-speed PPO, adapted from course Week10_demo.ipynb (PPO definition cell).
# Training: public tracks A/B/C, L4 dynamics, style seeds 250..257.
# Checkpoint screening: public tracks, seed 1506, style 350 (not final evaluation).
# The best post-warmup actor is returned even if it fails to improve.
import copy, time
import numpy as np
import torch
import torch.nn as nn
import tinytrack as tt

PUBLIC = ["A", "B", "C"]

def to_tensor(obs_batch):                                          # (N,66,200,3) uint8 → (N,3,66,200) float
    return torch.from_numpy(np.concatenate([tt.preprocess(o) for o in obs_batch]))

class VecTinyTrack:
    def __init__(self, n, tracks, disturb, seed=0, reset_spread=0.15):
        self.rng = np.random.RandomState(seed); self.spread = reset_spread
        self.envs = [tt.Env(tt.Track.preset(tracks[i % len(tracks)]), seed=seed + i, max_steps=1500, **dict(tt.level_eval_kwargs("L4", style_seed=250+i), disturb=disturb)) for i in range(n)]
        self.ep_ret = np.zeros(n); self.ep_len = np.zeros(n, int); self.finished = []       # (리턴, 진행/트랙길이)
    def _reset(self, i):
        e = self.envs[i]
        return e.reset(d0=float(np.clip(self.rng.normal(0, self.spread), -0.4, 0.4)), psi0=float(np.clip(self.rng.normal(0, self.spread), -0.5, 0.5)))
    def reset(self):
        return np.stack([self._reset(i) for i in range(len(self.envs))])
    def step(self, actions):
        obs, rews, dones = [], [], []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, info = e.step(float(a)); self.ep_ret[i] += r; self.ep_len[i] += 1
            if term or trunc:
                self.finished.append((self.ep_ret[i], info["progress"] / e.track.length)); self.ep_ret[i] = 0; self.ep_len[i] = 0; o = self._reset(i)
            obs.append(o); rews.append(r); dones.append(float(term or trunc))   # reset 이후 다른 에피소드의 가치가 섞이지 않도록 차단
        return np.stack(obs), np.array(rews, np.float32), np.array(dones, np.float32)

class Agent(nn.Module):
    def __init__(self, start_model, init_log_std=-1.5):
        super().__init__()
        self.actor = copy.deepcopy(start_model)                                # 시작 정책 (features + head)
        c = tt.make_model(); self.critic = nn.Sequential(c.features, nn.Flatten(), nn.Linear(64 * 18, 100), nn.ReLU(), nn.Linear(100, 1))
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std)))
    def dist(self, x):
        mean = self.actor(x).squeeze(-1); return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean)), mean
    def value(self, x):
        return self.critic(x).squeeze(-1)

class ActorPolicy:                                                              # 결정적 μ 로 폐루프 평가
    def __init__(self, actor): self.actor = actor
    def __call__(self, obs, state=None):
        with torch.no_grad(): return float(np.clip(self.actor(torch.from_numpy(tt.preprocess(obs))).item(), -1, 1))

def ppo_finetune(start_model, total_steps=16000, n_envs=8, T=64, lr_actor=1e-4, lr_critic=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=2, minibatches=2, reward_scale=0.1, critic_warmup=4, bc_coef=0.3, disturb=None, eval_every=4, seed=0, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    if disturb is None: disturb = tt.level_eval_kwargs("L4", style_seed=250)["disturb"]
    venv = VecTinyTrack(n_envs, PUBLIC, disturb, seed=seed)
    agent = Agent(start_model); prior = copy.deepcopy(agent.actor).eval()
    for p in prior.parameters(): p.requires_grad_(False)
    actor_params = list(agent.actor.parameters()) + [agent.log_std]
    opt = torch.optim.Adam([dict(params=actor_params, lr=lr_actor), dict(params=agent.critic.parameters(), lr=lr_critic)], eps=1e-5)
    batch = n_envs * T; n_iters = max(1, total_steps // batch)
    obs_buf = torch.zeros((T, n_envs, 3, tt.H, tt.W)); act_buf = torch.zeros((T, n_envs)); logp_buf = torch.zeros((T, n_envs))
    rew_buf = torch.zeros((T, n_envs)); done_buf = torch.zeros((T, n_envs)); val_buf = torch.zeros((T, n_envs))
    next_obs = to_tensor(venv.reset()); next_done = torch.zeros(n_envs); log = [] if log is None else log
    best = (-1.0, None); t0 = time.time()
    for it in range(1, n_iters + 1):
        # ---- 롤아웃
        agent.eval()
        for t in range(T):
            with torch.no_grad():
                dist_, _ = agent.dist(next_obs); a = dist_.sample(); v = agent.value(next_obs)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t], done_buf[t] = next_obs, a, dist_.log_prob(a), v, next_done
            o, r, dn = venv.step(a.numpy())
            rew_buf[t] = torch.from_numpy(r) * reward_scale; next_obs = to_tensor(o); next_done = torch.from_numpy(dn)
        # ---- GAE (뒤에서 앞으로)
        with torch.no_grad():
            next_v = agent.value(next_obs); adv = torch.zeros_like(rew_buf); last = torch.zeros(n_envs)
            for t in reversed(range(T)):
                nonterm = 1.0 - (next_done if t == T - 1 else done_buf[t + 1]); nv = next_v if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nonterm - val_buf[t]
                adv[t] = last = delta + gamma * lam * nonterm * last
            ret = adv + val_buf
        # ---- 업데이트
        agent.train()
        b_obs, b_act, b_logp, b_adv, b_ret, b_val = (x.reshape(-1, *x.shape[2:]) for x in (obs_buf, act_buf, logp_buf, adv, ret, val_buf))
        idx = np.arange(batch); mb = batch // minibatches; clipfracs = []
        for _ in range(epochs):
            np.random.shuffle(idx)
            for s in range(0, batch, mb):
                m = idx[s:s + mb]
                dist_, mean = agent.dist(b_obs[m]); newlogp = dist_.log_prob(b_act[m]); newv = agent.value(b_obs[m])
                ratio = (newlogp - b_logp[m]).exp(); madv = (b_adv[m] - b_adv[m].mean()) / (b_adv[m].std() + 1e-8)
                pg = torch.max(-madv * ratio, -madv * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
                v_clipped = b_val[m] + torch.clamp(newv - b_val[m], -clip, clip)
                vl = 0.5 * torch.max((newv - b_ret[m]) ** 2, (v_clipped - b_ret[m]) ** 2).mean()
                if it <= critic_warmup:
                    loss = 0.5 * vl                                              # 워밍업: critic 만
                else:
                    with torch.no_grad(): pm = prior(b_obs[m]).squeeze(-1)
                    loss = pg + 0.5 * vl + bc_coef * ((mean - pm) ** 2).mean()  # 클립 + 가치 + BC 정규화
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
                clipfracs.append(((ratio - 1).abs() > clip).float().mean().item())
        # ---- 로그·평가
        fin = venv.finished[-20:]
        row = dict(iter=it, steps=it * batch, sec=round(time.time() - t0), warmup=it <= critic_warmup, std=round(agent.log_std.exp().item(), 3),
                   clipfrac=round(float(np.mean(clipfracs)), 3), ep_progress=round(float(np.mean([f[1] for f in fin])), 2) if fin else None)
        if it % eval_every == 0 or it == n_iters:
            agent.eval(); r = tt.evaluate(ActorPolicy(agent.actor), PUBLIC, n_episodes=1, seed=1506, **dict(tt.level_eval_kwargs("L4", style_seed=350), disturb=disturb))
            row["score_hard"] = round(r["score"], 1)
            if it > critic_warmup and r["score"] > best[0]: best = (r["score"], copy.deepcopy(agent.actor))
        log.append(row); print(row, flush=True)
    return best, log, agent

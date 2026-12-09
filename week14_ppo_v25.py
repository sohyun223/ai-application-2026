"""Week 10 PPO adapted for Week 14 multi-domain fine-tuning.
Training uses images only; simulator state is never passed to the actor.
"""
import copy
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import tinytrack as tt


class DeploymentPolicy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, x):
        return self.actor(x).clamp(-1, 1)


class VecEnv:
    def __init__(self, n, seed):
        self.rng = np.random.RandomState(seed)
        self.n = n
        self.tracks = [tt.Track.preset(x) for x in ('A', 'B', 'C')]
        self.tracks += [tt.Track.random(s) for s in (4101, 4102, 4103)]
        self.envs = [None] * n
        self.finished = []

    def reset_one(self, i):
        rng = self.rng
        track = self.tracks[rng.randint(len(self.tracks))]
        # Keep some normal-looking environments to protect L1/L2.
        normal = i % 4 == 0
        style = None if normal else tt.random_style(int(rng.randint(10000, 2**30)), 1.0)
        if style is not None:
            style['brightness'] = float(rng.uniform(.3, 1.0))
        extreme = i % 4 == 2
        speed = 1.5 if extreme else (
            float(rng.uniform(1.0, 1.3)) if not normal else 1.0
        )
        e = tt.Env(track, style=style, noise=.02 if normal else (.05 if extreme else .1),
                   speed=speed, seed=int(rng.randint(2**30)), max_steps=1500,
                   disturb=dict(every=40 if i % 2 == 0 else 50, d=.42, psi=.36))
        self.envs[i] = e
        return e.reset(d0=float(rng.uniform(-.15,.15)),
                       psi0=float(rng.uniform(-.15,.15)),
                       s0=float(rng.uniform(0,track.length)))

    def reset(self):
        return np.stack([self.reset_one(i) for i in range(self.n)])

    def step(self, actions):
        obs, rewards, done, terminal_obs = [], [], [], []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, info = e.step(float(a))
            r -= 0.5 * abs(float(info["psi"]))
            if term or trunc:
                self.finished.append((int(term), min(1., info['progress']/e.track.length)))
                if trunc and not term:
                    terminal_obs.append((i, o))
                o = self.reset_one(i)
            obs.append(o); rewards.append(r); done.append(term or trunc)
        return np.stack(obs), np.asarray(rewards, np.float32), np.asarray(done, np.float32), terminal_obs


def run_ppo_v18(start_model, save_dir, total_steps=60000, seed=1418,
                n_envs=16, T=64, warmup=8, eval_every=12, device='cuda'):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.manual_seed(seed); np.random.seed(seed)
    if device == 'cuda': torch.cuda.manual_seed_all(seed)
    actor = copy.deepcopy(start_model).to(device).eval()
    prior = copy.deepcopy(actor).eval().requires_grad_(False)
    critic = nn.Sequential(tt.make_model().features, nn.Flatten(),
                           nn.Linear(64*18,100), nn.ReLU(), nn.Linear(100,1)).to(device)
    log_std = nn.Parameter(torch.full((1,), math.log(0.10), device=device))
    actor_params = list(actor.parameters()) + [log_std]
    opt = torch.optim.Adam([dict(params=actor_params, lr=3e-5),
                            dict(params=critic.parameters(), lr=3e-4)], eps=1e-5)
    batch = n_envs*T
    n_iters = math.ceil(total_steps/batch)
    def tensor(obs):
        return torch.from_numpy(np.ascontiguousarray(obs.transpose(0,3,1,2))).to(device, dtype=torch.float32)/255.
    def dist(x):
        mean = actor(x).squeeze(-1)
        return torch.distributions.Normal(mean, log_std.exp().expand_as(mean)), mean
    def value(x): return critic(x).squeeze(-1)
    def screen(path):
        # Selection-only tracks/styles, not official evaluation or training tracks.
        p = tt.OnnxPolicy(path)
        scores = {}
        for L in ('L1','L2','L3','L4','L5'):
            tracks = tt.level_hidden_tracks(L, seeds=(5301,5302))
            styles = (5401,5402) if L in ('L3','L4','L5') else (5401,)
            scores[L] = float(np.mean([tt.evaluate(p, tracks, n_episodes=1, seed=81,
                                      **tt.level_eval_kwargs(L, style_seed=s))['score'] for s in styles]))
        scores['mean'] = float(np.mean([scores[L] for L in ('L1','L2','L3','L4')]))
        return scores
    def export(path):
        return tt.export_onnx(DeploymentPolicy(copy.deepcopy(actor)).cpu().eval(), path)
    base_path = export(save_dir/'v18_screen_base.onnx')
    base = screen(base_path)
    print('Selection baseline:', {k:round(v,2) for k,v in base.items()}, flush=True)
    venv = VecEnv(n_envs, seed)
    obs = tensor(venv.reset())
    ob = torch.empty((T,n_envs,3,tt.H,tt.W),device=device)
    a, lp, r, done, val = [torch.empty((T,n_envs),device=device) for _ in range(5)]
    logs, candidates = [], []
    start = time.time()
    for it in range(1,n_iters+1):
        actor.eval(); critic.eval()
        with torch.no_grad():
            for t in range(T):
                ob[t] = obs
                d, _ = dist(obs); a[t] = d.sample(); lp[t] = d.log_prob(a[t]); val[t] = value(obs)
                new, rew, dn, timeouts = venv.step(a[t].cpu().numpy())
                r[t] = torch.as_tensor(rew,device=device)*.1
                done[t] = torch.as_tensor(dn,device=device)
                # Correct time-limit bootstrap from the final observation, not reset observation.
                if timeouts:
                    inds, frames = zip(*timeouts)
                    r[t,list(inds)] += .99 * value(tensor(np.stack(frames)))
                obs = tensor(new)
            adv = torch.zeros_like(r); last = torch.zeros(n_envs,device=device)
            next_v = value(obs)
            for t in reversed(range(T)):
                nv = next_v if t==T-1 else val[t+1]
                nonterm = 1.-done[t]
                delta = r[t]+.99*nv*nonterm-val[t]
                last = delta+.99*.95*nonterm*last
                adv[t] = last
            ret = adv+val
        bx = ob.flatten(0,1); ba=a.flatten(); blp=lp.flatten(); bv=val.flatten(); br=ret.flatten()
        badv=adv.flatten(); badv=(badv-badv.mean())/(badv.std()+1e-8)
        actor.train(); critic.train()
        for _ in range(2):
            for m in torch.randperm(batch,device=device).split(128):
                newv = value(bx[m]); vc = bv[m]+(newv-bv[m]).clamp(-.2,.2)
                vl = .5*torch.maximum((newv-br[m]).square(),(vc-br[m]).square()).mean()
                loss=.5*vl
                if it>warmup:
                    d, mean=dist(bx[m]); ratio=(d.log_prob(ba[m])-blp[m]).exp()
                    pg=torch.maximum(-badv[m]*ratio,-badv[m]*ratio.clamp(.8,1.2)).mean()
                    with torch.no_grad(): pm=prior(bx[m]).squeeze(-1)
                    loss=loss+pg+.1*(mean-pm).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(actor_params+list(critic.parameters()),.5); opt.step()
                with torch.no_grad(): log_std.clamp_(-3.,-.5)
        fin=venv.finished[-40:]
        row=dict(iter=it,steps=it*batch,warmup=it<=warmup,std=float(log_std.exp().item()),
                 offtrack=float(np.mean([f[0] for f in fin])) if fin else None,
                 progress=float(np.mean([f[1] for f in fin])) if fin else None,
                 sec=round(time.time()-start,1))
        if it>warmup and (it%eval_every==0 or it==n_iters):
            pt=save_dir/f'v18_iter{it:03d}.pt'; onnx=save_dir/f'v18_iter{it:03d}.onnx'
            torch.save(actor.state_dict(),pt); export(onnx)
            sc=screen(onnx); row.update(sc)
            candidates.append(dict(iter=it,steps=it*batch,pt=str(pt),onnx=str(onnx),**sc))
            pd.DataFrame(candidates).to_csv(save_dir/'v18_checkpoint_scores.csv',index=False)
        logs.append(row)
        pd.DataFrame(logs).to_csv(save_dir/'v18_ppo_log.csv',index=False)
        print({k:round(v,3) if isinstance(v,float) else v for k,v in row.items()},flush=True)
    if not candidates: raise RuntimeError('No post-warmup checkpoints; increase total_steps')
    df=pd.DataFrame(candidates)
    eligible=df[
        (df.L1>=base['L1']-1)
        &(df.L2>=base['L2']-1)
        &(df.L3>=base['L3']-1)
        &(df.L4>=base['L4']-1)
        &(df.L5>base['L5']+2)
    ]
    pool=eligible if not eligible.empty else df
    best=pool.sort_values(['L5','mean'],ascending=False).iloc[0]
    print('Passed selection guards:',not eligible.empty,flush=True)
    return best, pd.DataFrame(logs), base, not eligible.empty

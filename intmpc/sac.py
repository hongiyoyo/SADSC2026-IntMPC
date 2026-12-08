"""SAC (§5.3, §6): tanh-Gaussian actor mapped to v_ref in [0, vref_max], twin critics with
targets, automatic entropy tuning, replay buffer on the training device.

Critic inputs are (obs, v_ref) with v_ref the value passed to the MPCC (§5.3: replay action).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SACConfig


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Scaler(nn.Module):
    """D-14: fixed (obs - offset) / scale."""

    def __init__(self, obs_dim, offset=None, scale=None):
        super().__init__()
        self.register_buffer("off", torch.tensor(offset if offset is not None else [0.0] * obs_dim,
                                                 dtype=torch.float32))
        self.register_buffer("sc", torch.tensor(scale if scale is not None else [1.0] * obs_dim,
                                                dtype=torch.float32))

    def forward(self, obs):
        return (obs - self.off) / self.sc


class Actor(nn.Module):
    def __init__(self, obs_dim=14, hidden=256, vref_max=5.0, log_std_min=-20.0, log_std_max=2.0,
                 obs_offset=None, obs_scale=None):
        super().__init__()
        self.kwargs = dict(obs_dim=obs_dim, hidden=hidden, vref_max=vref_max, log_std_min=log_std_min,
                           log_std_max=log_std_max, obs_offset=obs_offset, obs_scale=obs_scale)
        self.scale = Scaler(obs_dim, obs_offset, obs_scale)
        self.net = mlp(obs_dim, 2, hidden)
        self.half = vref_max / 2
        self.lo, self.hi = log_std_min, log_std_max

    def forward(self, obs):
        mu, log_std = self.net(self.scale(obs)).chunk(2, -1)
        return mu.squeeze(-1), log_std.squeeze(-1).clamp(self.lo, self.hi)

    def sample(self, obs):
        """Reparameterised v_ref and log pi(v_ref | obs) incl. tanh and affine Jacobians."""
        mu, log_std = self(obs)
        std = log_std.exp()
        z = mu + std * torch.randn_like(mu)
        logp = (-0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi))
        logp = logp - 2 * (math.log(2) - z - F.softplus(-2 * z))       # log(1 - tanh(z)^2)
        logp = logp - math.log(self.half)                              # v = half * (u + 1)
        return self.half * (torch.tanh(z) + 1), logp

    @torch.no_grad()
    def deterministic(self, obs):
        mu, _ = self(obs)
        return self.half * (torch.tanh(mu) + 1)


class Critic(nn.Module):
    def __init__(self, obs_dim=14, hidden=256, obs_offset=None, obs_scale=None):
        super().__init__()
        self.scale = Scaler(obs_dim, obs_offset, obs_scale)
        self.q1, self.q2 = mlp(obs_dim + 1, 1, hidden), mlp(obs_dim + 1, 1, hidden)

    def forward(self, obs, act):
        x = torch.cat([self.scale(obs), act[:, None]], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Replay:
    def __init__(self, capacity, obs_dim, device, seed=0):
        self.cap, self.device, self.n, self.i = int(capacity), device, 0, 0
        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=device)  # noqa: E731
        self.obs, self.next_obs = z(self.cap, obs_dim), z(self.cap, obs_dim)
        self.act, self.rew, self.done = z(self.cap), z(self.cap), z(self.cap)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def add(self, obs, act, rew, next_obs, done):
        k = len(act)
        idx = (self.i + torch.arange(k)) % self.cap
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        self.obs[idx], self.act[idx], self.rew[idx] = t(obs), t(act), t(rew)
        self.next_obs[idx], self.done[idx] = t(next_obs), t(done)
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b):
        idx = torch.randint(0, self.n, (b,), device=self.device, generator=self.gen)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]

    def state_dict(self):
        n = self.n                                  # clone: a saved view would keep the full storage
        cp = lambda t: t[:n].detach().to("cpu", copy=True)  # noqa: E731
        return {"obs": cp(self.obs), "act": cp(self.act), "rew": cp(self.rew),
                "next_obs": cp(self.next_obs), "done": cp(self.done), "i": self.i, "n": n,
                "gen": self.gen.get_state()}

    def load_state_dict(self, d):
        n = d["n"]
        for k in ("obs", "act", "rew", "next_obs", "done"):
            getattr(self, k)[:n] = d[k].to(self.device)
        self.i, self.n = d["i"], n
        self.gen.set_state(d["gen"])


class SAC:
    def __init__(self, cfg: SACConfig, obs_dim: int, vref_max: float, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        off, sc = list(cfg.obs_offset), list(cfg.obs_scale)
        self.actor = Actor(obs_dim, cfg.hidden, vref_max, cfg.log_std_min, cfg.log_std_max, off, sc).to(self.device)
        self.critic = Critic(obs_dim, cfg.hidden, off, sc).to(self.device)
        self.target = Critic(obs_dim, cfg.hidden, off, sc).to(self.device)
        self.target.load_state_dict(self.critic.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), device=self.device, requires_grad=True)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        a = self.actor.deterministic(o) if deterministic else self.actor.sample(o)[0]
        return a.cpu().numpy().astype(np.float64)

    def update(self, batch):
        cfg = self.cfg
        obs, act, rew, nxt, done = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(nxt)
            q1t, q2t = self.target(nxt, a2)
            y = rew + cfg.gamma * (1 - done) * (torch.min(q1t, q2t) - alpha * logp2)
        q1, q2 = self.critic(obs, act)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        self.opt_critic.step()
        a_new, logp = self.actor.sample(obs)
        q1p, q2p = self.critic(obs, a_new)
        loss_pi = (alpha * logp - torch.min(q1p, q2p)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        self.opt_actor.step()
        loss_a = -(self.log_alpha * (logp.detach() + cfg.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_a.backward()
        self.opt_alpha.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.mul_(1 - cfg.tau).add_(p, alpha=cfg.tau)
        self.updates += 1
        return {"loss_q": loss_q.item(), "loss_pi": loss_pi.item(), "alpha": alpha.item(),
                "entropy": -logp.mean().item(), "q": q1.mean().item()}

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "actor_kwargs": self.actor.kwargs,
                "critic": self.critic.state_dict(), "target": self.target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(), "opt_actor": self.opt_actor.state_dict(),
                "opt_critic": self.opt_critic.state_dict(), "opt_alpha": self.opt_alpha.state_dict(),
                "updates": self.updates}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.target.load_state_dict(d["target"])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"].to(self.device))
        self.opt_actor.load_state_dict(d["opt_actor"])
        self.opt_critic.load_state_dict(d["opt_critic"])
        self.opt_alpha.load_state_dict(d["opt_alpha"])
        self.updates = d["updates"]

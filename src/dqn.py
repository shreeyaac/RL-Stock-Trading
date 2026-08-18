"""A small Double-DQN agent with a uniform experience replay buffer.

Shared by the CartPole-v1 sanity check and the trading agent so both runs
exercise the same learning code.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DQNConfig:
    state_dim: int
    n_actions: int
    hidden: tuple[int, ...] = (128, 128)
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup: int = 1_000
    target_sync: int = 500          # gradient steps between target-network copies
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    grad_clip: float = 10.0
    seed: int = 0


class ReplayBuffer:
    """Fixed-capacity uniform replay — decorrelates the sequential samples."""

    def __init__(self, capacity: int, seed: int = 0):
        self.buffer: deque = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.as_tensor(np.array(s), dtype=torch.float32),
            torch.as_tensor(a, dtype=torch.int64).unsqueeze(1),
            torch.as_tensor(r, dtype=torch.float32).unsqueeze(1),
            torch.as_tensor(np.array(s2), dtype=torch.float32),
            torch.as_tensor(d, dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def mlp(state_dim: int, n_actions: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = state_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_actions))
    return nn.Sequential(*layers)


class DQNAgent:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)

        self.online = mlp(cfg.state_dim, cfg.n_actions, cfg.hidden)
        self.target = mlp(cfg.state_dim, cfg.n_actions, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(cfg.buffer_size, cfg.seed)
        self.rng = random.Random(cfg.seed)
        self.steps = 0
        self.updates = 0

    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.cfg.n_actions)
        with torch.no_grad():
            q = self.online(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def remember(self, *transition) -> None:
        self.memory.push(*transition)
        self.steps += 1

    def learn(self) -> float | None:
        c = self.cfg
        if len(self.memory) < max(c.warmup, c.batch_size):
            return None

        s, a, r, s2, d = self.memory.sample(c.batch_size)
        q = self.online(s).gather(1, a)

        with torch.no_grad():
            # Double DQN: online net picks the action, target net scores it.
            best = self.online(s2).argmax(dim=1, keepdim=True)
            target_q = r + c.gamma * (1.0 - d) * self.target(s2).gather(1, best)

        loss = self.loss_fn(q, target_q)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.opt.step()

        self.updates += 1
        if self.updates % c.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save(self.online.state_dict(), path)

    def load(self, path: str) -> None:
        self.online.load_state_dict(torch.load(path))
        self.target.load_state_dict(self.online.state_dict())

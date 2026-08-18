"""Train the DQN agent to trade the index, then roll it out on unseen data.

The first version of this module trained on one fixed pass over the full price
history and selected the final weights. It reached an absurd ~1e9x equity in
sample and a negative Sharpe out of sample: the network was memorising a single
trajectory. Two changes fix that, and both matter more than the architecture:

  * episodes are random contiguous windows of the training split, so the agent
    sees many different market paths instead of replaying one;
  * the checkpoint is chosen by Sharpe on a validation split the agent never
    trains on, which is what stops us from shipping a memoriser.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from . import metrics as mx
from .dqn import DQNAgent, DQNConfig
from .trading_env import TradingEnv

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def split_three(series: pd.Series, train: float = 0.6, val: float = 0.2
                ) -> tuple[pd.Series, pd.Series, pd.Series]:
    n = len(series)
    a, b = int(n * train), int(n * (train + val))
    return series.iloc[:a], series.iloc[a:b], series.iloc[b:]


def rollout(agent: DQNAgent, close: pd.Series, norm: tuple[np.ndarray, np.ndarray],
            window: int = 10, cost_bps: float = 5.0, allow_short: bool = True
            ) -> tuple[np.ndarray, np.ndarray]:
    """Greedy evaluation on a held-out series, normalised with train statistics."""
    env = TradingEnv(close, window=window, cost_bps=cost_bps, allow_short=allow_short)
    env.set_normalisation(*norm)
    state, _ = env.reset()
    done = False
    while not done:
        state, _, done, _, _ = env.step(agent.act(state, greedy=True))
    return env.result()


def train_agent(train_close: pd.Series, val_close: pd.Series | None = None,
                episodes: int = 120, window: int = 10, episode_len: int = 252,
                seed: int = 0, cost_bps: float = 5.0, eval_every: int = 10,
                allow_short: bool = True, verbose: bool = True
                ) -> tuple[DQNAgent, tuple[np.ndarray, np.ndarray]]:
    base_env = TradingEnv(train_close, window=window, cost_bps=cost_bps,
                          allow_short=allow_short)
    norm = base_env.normalisation()

    cfg = DQNConfig(
        state_dim=base_env.observation_space.shape[0],
        n_actions=base_env.action_space.n,
        hidden=(64, 64),          # small on purpose: the signal is weak and noisy
        lr=5e-4,
        gamma=0.95,
        batch_size=128,
        warmup=2_000,
        target_sync=500,
        eps_decay_steps=30_000,
        seed=seed,
    )
    agent = DQNAgent(cfg)
    # Mild weight decay on top of the small network — extra pressure against
    # fitting noise in a series where the real signal is faint.
    agent.opt = torch.optim.Adam(agent.online.parameters(), lr=cfg.lr,
                                 weight_decay=1e-5)

    rng = np.random.default_rng(seed)
    values = train_close.to_numpy(dtype=float)
    os.makedirs(RESULTS, exist_ok=True)
    ckpt = os.path.join(RESULTS, "dqn_trader.pt")

    best_val = -np.inf
    history: list[dict] = []
    agent.save(ckpt)

    for ep in range(1, episodes + 1):
        # A fresh random slice each episode — this is what breaks memorisation.
        start = int(rng.integers(0, max(1, len(values) - episode_len - 1)))
        chunk = pd.Series(values[start:start + episode_len])
        env = TradingEnv(chunk, window=window, cost_bps=cost_bps,
                         allow_short=allow_short)
        env.set_normalisation(*norm)

        state, _ = env.reset()
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
            state = next_state

        if val_close is not None and ep % eval_every == 0:
            pnl, pos = rollout(agent, val_close, norm, window, cost_bps, allow_short)
            val_sharpe = mx.sharpe_ratio(pnl)
            history.append({"episode": ep, "val_sharpe": val_sharpe})
            if val_sharpe > best_val:
                best_val = val_sharpe
                agent.save(ckpt)
            if verbose:
                print(f"  ep {ep:4d} | val Sharpe {val_sharpe:6.2f} "
                      f"| best {best_val:6.2f} | eps {agent.epsilon:.3f}", flush=True)

    if val_close is not None:
        agent.load(ckpt)           # restore the best-validation weights
    else:
        agent.save(ckpt)

    agent.val_history = history    # type: ignore[attr-defined]
    agent.best_val_sharpe = float(best_val) if np.isfinite(best_val) else None  # type: ignore[attr-defined]
    return agent, norm

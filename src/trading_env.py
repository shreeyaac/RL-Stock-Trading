"""A Gymnasium environment for long/flat/short index trading.

Observation : a window of recent returns plus technical features and the
              currently-held position.
Action      : 0 = short, 1 = flat, 2 = long. With ``allow_short=False`` the
              space narrows to flat/long, which is the right setting for a
              long-only mandate — and on a structurally rising index it removes
              the single easiest way for the agent to lose money.
Reward      : the position's PnL for the bar, minus transaction costs, with a
              drawdown penalty so the agent is not rewarded for taking on
              unlimited risk to chase return.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

ACTIONS = {0: -1.0, 1: 0.0, 2: 1.0}


def build_features(close: pd.Series) -> pd.DataFrame:
    """Technical features, all causal (no forward-looking windows)."""
    df = pd.DataFrame({"close": close})
    ret = close.pct_change()
    df["ret_1"] = ret
    df["ret_5"] = close.pct_change(5)
    df["ret_21"] = close.pct_change(21)
    df["vol_21"] = ret.rolling(21).std()
    df["sma_ratio"] = close.rolling(10).mean() / close.rolling(50).mean() - 1.0
    df["z_50"] = (close - close.rolling(50).mean()) / close.rolling(50).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))) / 100.0 - 0.5

    return df.bfill().fillna(0.0)


FEATURE_COLS = ["ret_1", "ret_5", "ret_21", "vol_21", "sma_ratio", "z_50", "rsi"]


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, close: pd.Series, window: int = 10, cost_bps: float = 5.0,
                 drawdown_penalty: float = 0.1, reward_scale: float = 100.0,
                 allow_short: bool = True):
        super().__init__()
        self.allow_short = allow_short
        self._actions = ACTIONS if allow_short else {0: 0.0, 1: 1.0}
        self.close = close.reset_index(drop=True)
        self.features = build_features(self.close)[FEATURE_COLS].to_numpy(dtype=np.float32)
        self.market_ret = self.close.pct_change().fillna(0.0).to_numpy(dtype=np.float32)

        # Standardise features on the series being traded; for the test split the
        # caller passes stats fitted on train data via `set_normalisation`.
        self._mu = self.features.mean(axis=0)
        self._sd = self.features.std(axis=0) + 1e-8

        self.window = window
        self.cost = cost_bps / 10_000.0
        self.drawdown_penalty = drawdown_penalty
        self.reward_scale = reward_scale

        obs_dim = window * len(FEATURE_COLS) + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Discrete(len(self._actions))
        self.reset()

    def set_normalisation(self, mu: np.ndarray, sd: np.ndarray) -> None:
        self._mu, self._sd = mu, sd

    def normalisation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._mu, self._sd

    def _observe(self) -> np.ndarray:
        block = self.features[self.t - self.window:self.t]
        block = np.clip((block - self._mu) / self._sd, -5.0, 5.0)
        return np.concatenate([block.ravel(), [self.position]]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.t = self.window
        self.position = 0.0
        self.equity = 1.0
        self.peak = 1.0
        self.history: list[float] = []
        self.positions: list[float] = []
        return self._observe(), {}

    def step(self, action: int):
        target = self._actions[int(action)]
        turnover = abs(target - self.position)
        self.position = target

        # Act on the next bar's return: the observation ends at t-1.
        market = float(self.market_ret[self.t])
        pnl = self.position * market - turnover * self.cost

        self.equity *= (1.0 + pnl)
        self.peak = max(self.peak, self.equity)
        drawdown = self.equity / self.peak - 1.0

        reward = pnl * self.reward_scale + self.drawdown_penalty * drawdown
        self.history.append(pnl)
        self.positions.append(self.position)

        self.t += 1
        terminated = self.t >= len(self.close) - 1
        obs = self._observe() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32)
        return obs, float(reward), bool(terminated), False, {"pnl": pnl, "equity": self.equity}

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.history), np.array(self.positions)

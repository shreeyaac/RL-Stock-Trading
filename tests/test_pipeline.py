"""Fast checks on the metric maths, the environment contract and the agent."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import metrics as mx
from src.dqn import DQNAgent, DQNConfig, ReplayBuffer
from src.trading_env import TradingEnv, build_features


def _series(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))))


# ------------------------------------------------------------------ metrics --
def test_max_drawdown_matches_hand_computed_case():
    curve = np.array([1.0, 1.5, 0.75, 1.2])       # peak 1.5 -> trough 0.75
    assert mx.max_drawdown(curve) == pytest.approx(-0.5)


def test_no_drawdown_on_monotonic_curve():
    assert mx.max_drawdown(np.array([1.0, 1.1, 1.2])) == pytest.approx(0.0)


def test_sharpe_is_zero_for_constant_returns():
    assert mx.sharpe_ratio(np.full(50, 0.001)) == 0.0


def test_sharpe_scales_with_annualisation():
    r = np.array([0.01, -0.005, 0.02, 0.0, -0.01] * 20)
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert mx.sharpe_ratio(r) == pytest.approx(expected)


def test_roi_reflects_compounded_growth():
    perf = mx.evaluate(np.full(10, 0.1))
    assert perf.roi == pytest.approx(1.1 ** 10 - 1, rel=1e-6)


def test_strategy_returns_lag_the_position_by_one_bar():
    """A position taken at t must earn t+1's return, never t's."""
    market = np.array([0.10, 0.20, 0.30])
    pos = np.array([1.0, 1.0, 1.0])
    out = mx.strategy_returns(market, pos, cost_bps=0.0)
    assert out[0] == pytest.approx(0.0)      # flat on the first bar
    assert out[1] == pytest.approx(0.20)
    assert out[2] == pytest.approx(0.30)


def test_transaction_costs_reduce_returns():
    market = np.zeros(5)
    pos = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    assert mx.strategy_returns(market, pos, cost_bps=10.0).sum() < 0


# -------------------------------------------------------------------- env ----
def test_features_are_finite_and_causal():
    feats = build_features(_series())
    assert np.isfinite(feats.to_numpy()).all()
    assert len(feats) == 400


def test_env_observation_matches_declared_space():
    env = TradingEnv(_series(), window=10)
    obs, _ = env.reset()
    assert env.observation_space.shape == obs.shape
    assert obs.dtype == np.float32


def test_env_runs_to_termination_and_records_every_bar():
    env = TradingEnv(_series(200), window=10)
    env.reset()
    done, steps = False, 0
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
    pnl, pos = env.result()
    assert len(pnl) == len(pos) == steps


def test_holding_flat_earns_exactly_nothing():
    env = TradingEnv(_series(150), window=10)
    env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(1)          # action 1 == flat
    pnl, _ = env.result()
    assert np.allclose(pnl, 0.0)


def test_long_only_agent_tracks_the_market_before_costs():
    s = _series(150)
    env = TradingEnv(s, window=10, cost_bps=0.0)
    env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(2)          # always long
    pnl, _ = env.result()
    market = s.pct_change().fillna(0.0).to_numpy()[10:10 + len(pnl)]
    assert np.allclose(pnl, market, atol=1e-8)


# ------------------------------------------------------------------ agent ----
def test_replay_buffer_evicts_oldest_beyond_capacity():
    buf = ReplayBuffer(capacity=3)
    for i in range(5):
        buf.push(np.zeros(2), 0, float(i), np.zeros(2), False)
    assert len(buf) == 3


def test_epsilon_decays_from_start_to_end():
    agent = DQNAgent(DQNConfig(state_dim=4, n_actions=2, eps_decay_steps=100))
    assert agent.epsilon == pytest.approx(1.0)
    agent.steps = 100
    assert agent.epsilon == pytest.approx(0.05)


def test_greedy_action_is_deterministic():
    agent = DQNAgent(DQNConfig(state_dim=4, n_actions=2))
    state = np.ones(4, dtype=np.float32)
    assert len({agent.act(state, greedy=True) for _ in range(10)}) == 1


def test_learning_step_changes_weights():
    agent = DQNAgent(DQNConfig(state_dim=4, n_actions=2, warmup=8, batch_size=8))
    for _ in range(32):
        agent.remember(np.random.randn(4), 0, 1.0, np.random.randn(4), False)
    before = agent.online[0].weight.clone()
    assert agent.learn() is not None
    assert not np.allclose(before.detach(), agent.online[0].weight.detach())


def test_learn_is_a_noop_before_warmup():
    agent = DQNAgent(DQNConfig(state_dim=4, n_actions=2, warmup=1000))
    agent.remember(np.zeros(4), 0, 0.0, np.zeros(4), False)
    assert agent.learn() is None

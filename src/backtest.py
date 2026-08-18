"""Backtest every strategy on the same held-out window and compare them.

Strategies
  buy_and_hold   always long — the benchmark to beat
  sma_crossover  classic 10/50 moving-average trend filter
  arima_signal   long when ARIMA forecasts a higher price
  lstm_signal    long when the LSTM forecasts a higher price
  dqn_agent      the Double-DQN policy trained on the training split

All of them are scored with the same cost model and the same metrics so the
comparison is apples to apples.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import data as data_mod
from . import forecast as fc
from . import metrics as mx
from .dqn_trader import rollout, split_three, train_agent

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
COST_BPS = 5.0
WINDOW = 10
SIGNAL_CACHE = os.path.join(RESULTS, "signal_cache.npz")


def _cached_signals(close: pd.Series, n_sig: int, forecast_epochs: int,
                    verbose: bool) -> tuple[np.ndarray, np.ndarray]:
    """ARIMA/LSTM signals are deterministic and slow; compute them once."""
    if os.path.exists(SIGNAL_CACHE):
        z = np.load(SIGNAL_CACHE)
        if int(z["n_sig"]) == n_sig:
            return z["arima"], z["lstm"]

    if verbose:
        print("  fitting ARIMA signal ...", flush=True)
    a_pred, _, a_last = fc.arima_walk_forward(close, horizon=5, n_test=n_sig)
    arima = (a_pred > a_last).astype(float)

    if verbose:
        print("  fitting LSTM signal ...", flush=True)
    l_pred, _, l_last = fc.lstm_forecast(close, horizon=5, n_test=n_sig,
                                         epochs=forecast_epochs)
    lstm = (l_pred > l_last).astype(float)

    os.makedirs(RESULTS, exist_ok=True)
    np.savez(SIGNAL_CACHE, arima=arima, lstm=lstm, n_sig=n_sig)
    return arima, lstm


def _align(positions: np.ndarray, n: int) -> np.ndarray:
    """Right-align a signal to the last `n` bars, padding the front with flat."""
    out = np.zeros(n)
    k = min(len(positions), n)
    out[n - k:] = positions[-k:]
    return out


def run(episodes: int = 120, forecast_epochs: int = 30, seed: int = 0,
        verbose: bool = True) -> dict:
    price = data_mod.load()
    close = price.close
    train_close, val_close, test_close = split_three(close)

    if verbose:
        print(f"  data source: {price.source} | train {len(train_close)} "
              f"| val {len(val_close)} | test {len(test_close)}", flush=True)

    # The env consumes market returns at indices [window, len-2]; slice the
    # benchmarks identically so every strategy is scored on the same bars.
    test_ret = test_close.pct_change().fillna(0.0).to_numpy()[WINDOW:-1]
    n = len(test_ret)
    strategies: dict[str, np.ndarray] = {}

    # --- benchmark ----------------------------------------------------------
    strategies["buy_and_hold"] = np.ones(n)

    # --- moving-average crossover ------------------------------------------
    fast = test_close.rolling(10).mean()
    slow = test_close.rolling(50).mean()
    sma_pos = (fast > slow).astype(float).to_numpy()[WINDOW:-1]
    strategies["sma_crossover"] = sma_pos

    # --- forecast-driven signals --------------------------------------------
    arima_sig, lstm_sig = _cached_signals(close, min(n, 250), forecast_epochs, verbose)
    strategies["arima_signal"] = _align(arima_sig, n)
    strategies["lstm_signal"] = _align(lstm_sig, n)

    # --- DQN agent ----------------------------------------------------------
    if verbose:
        print(f"  training DQN trader for {episodes} episodes ...", flush=True)
    agent, norm = train_agent(train_close, val_close, episodes=episodes,
                              window=WINDOW, seed=seed, cost_bps=COST_BPS,
                              verbose=verbose)
    dqn_pnl, dqn_pos = rollout(agent, test_close, norm,
                               window=WINDOW, cost_bps=COST_BPS)

    # Long-only variant: the index rose ~5x over the sample, so the ability to
    # short is mostly a way to lose money. This isolates how much of the agent's
    # loss comes from the short side rather than from bad timing.
    if verbose:
        print(f"  training long-only DQN for {episodes} episodes ...", flush=True)
    lo_agent, lo_norm = train_agent(train_close, val_close, episodes=episodes,
                                    window=WINDOW, seed=seed, cost_bps=COST_BPS,
                                    allow_short=False, verbose=verbose)
    lo_pnl, lo_pos = rollout(lo_agent, test_close, lo_norm, window=WINDOW,
                             cost_bps=COST_BPS, allow_short=False)

    # --- score --------------------------------------------------------------
    report: dict = {"source": price.source, "cost_bps": COST_BPS,
                    "test_bars": n,
                    "split": {"train": len(train_close), "val": len(val_close),
                              "test": len(test_close)},
                    "dqn_best_val_sharpe": getattr(agent, "best_val_sharpe", None),
                    "strategies": {}}

    for name, pos in strategies.items():
        rets = mx.strategy_returns(test_ret, pos, cost_bps=COST_BPS)
        report["strategies"][name] = mx.evaluate(rets, pos).as_dict()

    # The env already charges costs and lags the position internally.
    report["strategies"]["dqn_agent"] = mx.evaluate(dqn_pnl, dqn_pos).as_dict()
    report["strategies"]["dqn_long_only"] = mx.evaluate(lo_pnl, lo_pos).as_dict()
    report["dqn_long_only_best_val_sharpe"] = getattr(lo_agent, "best_val_sharpe", None)

    ranked = sorted(report["strategies"].items(),
                    key=lambda kv: kv[1]["sharpe"], reverse=True)
    report["best_by_sharpe"] = ranked[0][0]

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "backtest_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    pd.DataFrame(report["strategies"]).T.to_csv(os.path.join(RESULTS, "backtest_summary.csv"))
    return report


def print_table(report: dict) -> None:
    rows = report["strategies"]
    header = f"{'strategy':<16}{'ROI':>9}{'CAGR':>9}{'Sharpe':>9}{'Sortino':>9}{'MaxDD':>9}{'Trades':>8}"
    print(header)
    print("-" * len(header))
    for name, m in sorted(rows.items(), key=lambda kv: kv[1]["sharpe"], reverse=True):
        print(f"{name:<16}{m['roi']:>8.1%}{m['cagr']:>9.1%}{m['sharpe']:>9.2f}"
              f"{m['sortino']:>9.2f}{m['max_drawdown']:>9.1%}{int(m["n_trades"]):>8d}")


if __name__ == "__main__":
    rep = run()
    print()
    print_table(rep)

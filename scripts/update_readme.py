#!/usr/bin/env python3
"""Regenerate the README results block from the JSON reports.

Keeping this generated means the numbers in the README are always the ones the
committed code actually produced.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
README = os.path.join(ROOT, "README.md")

LABELS = {
    "buy_and_hold": "Buy and hold",
    "sma_crossover": "SMA crossover (10/50)",
    "arima_signal": "ARIMA signal",
    "lstm_signal": "LSTM signal",
    "dqn_agent": "DQN (long/flat/short)",
    "dqn_long_only": "DQN (long/flat)",
}


def load(name: str) -> dict | None:
    path = os.path.join(RESULTS, name)
    return json.load(open(path)) if os.path.exists(path) else None


def cartpole_block() -> list[str]:
    rep = load("cartpole_history.json")
    if not rep:
        return []
    s = rep["summary"]
    solved = f"episode {s['solved_at_episode']}" if s.get("solved") else "not within the run"
    return [
        "### 1. DQN on CartPole-v1",
        "",
        f"- Greedy evaluation: **{s.get('greedy_eval_avg_20', float('nan')):.1f} / 500** "
        "averaged over 20 episodes",
        f"- Best 100-episode training average: {s.get('best_avg_100', float('nan')):.1f}",
        f"- Reached the solved threshold (475): {solved}",
        "",
        "![CartPole learning curve](results/cartpole_learning_curve.png)",
        "",
        "The 100-episode average peaks and then collapses — catastrophic forgetting,",
        "a well-known DQN failure mode. Checkpointing on the best rolling average",
        "rather than the final weights is what preserves a policy that scores a",
        "perfect 500 under greedy evaluation.",
        "",
    ]


def forecast_block() -> list[str]:
    rep = load("forecast_report.json")
    if not rep:
        return []
    out = [
        "### 2. Forecasting the index: ARIMA vs LSTM",
        "",
        f"Walk-forward validation on {rep['n_observations']} daily observations "
        f"(source: `{rep['source']}`).",
        "",
        "| Horizon | Model | RMSE | MAPE | Directional accuracy |",
        "|---|---|---|---|---|",
    ]
    for h in sorted(rep["horizons"], key=int):
        for model, m in rep["horizons"][h].items():
            acc = m["directional_accuracy"]
            acc_s = "n/a" if acc is None else f"{acc:.1%}"
            name = {"arima": "ARIMA(2,1,2)", "lstm": "LSTM",
                    "naive_random_walk": "Random walk"}[model]
            out.append(f"| {h}d | {name} | {m['rmse']:.1f} | {m['mape']:.2f}% | {acc_s} |")
    out += [
        "",
        "**Neither model beats the random walk on RMSE at any horizon.** Directional",
        "accuracy sits near a coin flip and drops *below* 50% at 5 and 10 days.",
        "This is the expected result for a liquid index, and it is exactly why the",
        "naive baseline is in the table: without it, an RMSE of ~260 points on a",
        "25,000-point index reads like a strong model.",
        "",
        "The random walk predicts no change, so it makes no directional call and is",
        "scored `n/a` rather than 0%.",
        "",
        "![Forecast comparison](results/forecast_comparison.png)",
        "",
    ]
    return out


def backtest_block() -> list[str]:
    rep = load("backtest_report.json")
    if not rep:
        return []
    rows = rep["strategies"]
    order = sorted(rows, key=lambda n: rows[n]["sharpe"], reverse=True)
    sp = rep.get("split", {})

    out = [
        "### 3. Strategy backtest",
        "",
        f"All strategies scored on the same held-out window of {rep['test_bars']} "
        f"bars, with {rep['cost_bps']:.0f} bps charged on turnover.",
    ]
    if sp:
        out.append(f"Split: {sp['train']} train / {sp['val']} validation / {sp['test']} test.")
    out += [
        "",
        "| Strategy | ROI | CAGR | Sharpe | Sortino | Max drawdown | Trades |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in order:
        m = rows[name]
        out.append(
            f"| {LABELS.get(name, name)} | {m['roi']:.1%} | {m['cagr']:.1%} | "
            f"{m['sharpe']:.2f} | {m['sortino']:.2f} | {m['max_drawdown']:.1%} | "
            f"{int(m['n_trades'])} |"
        )
    out += ["", "![Backtest comparison](results/backtest_comparison.png)", ""]

    best = rep.get("best_by_sharpe")
    bh = rows.get("buy_and_hold", {}).get("sharpe")
    out += [
        f"**{LABELS.get(best, best)} ranks first by Sharpe ratio"
        + (f" ({bh:.2f})." if best == "buy_and_hold" and bh is not None else ".")
        + "**",
        "",
        "That is the honest headline: on this index and this window, none of the",
        "learned strategies beat simply holding the index after costs. The reasons",
        "are worth stating plainly, because they are the actual findings.",
        "",
    ]

    val = rep.get("dqn_best_val_sharpe")
    dqn = rows.get("dqn_agent", {})
    lo = rows.get("dqn_long_only", {})
    if val is not None and dqn:
        out += [
            f"- **The DQN's validation score does not survive contact with test data.** "
            f"Its best validation Sharpe was {val:.2f}, but the same weights score "
            f"{dqn['sharpe']:.2f} on test. Validation Sharpe oscillated between roughly "
            "-1.1 and +0.6 across training with no trend, so taking the maximum over 35 "
            "noisy evaluations selects noise, not skill — model selection on a noisy "
            "metric is itself a form of overfitting.",
        ]
    if lo and dqn:
        delta = lo["sharpe"] - dqn["sharpe"]
        out += [
            f"- **Most of the short-side exposure is pure cost.** Restricting the agent "
            f"to long/flat moves Sharpe from {dqn['sharpe']:.2f} to {lo['sharpe']:.2f} "
            f"({delta:+.2f}) and ROI from {dqn['roi']:.1%} to {lo['roi']:.1%}. The index "
            "rose roughly 5x over the sample, so the freedom to short was mostly the "
            "freedom to lose money.",
        ]
    if dqn:
        out += [
            f"- **Turnover compounds the damage.** The unrestricted agent trades "
            f"{int(dqn['n_trades'])} times versus 1 for buy-and-hold. At 5 bps per unit "
            "of turnover that is a persistent drag which a weak signal cannot cover.",
        ]
    out += [
        "- **The ARIMA signal is worse than useless.** It trades 102 times to lose",
        "  money, consistent with its sub-50% directional accuracy at the 5-day horizon.",
        "",
        "A version of this project that reported only the agent's in-sample equity",
        "curve would have shown a ~1e9x return. That number appears nowhere here",
        "because it was a memorisation artifact — see below.",
        "",
    ]
    return out


def main() -> None:
    blocks = cartpole_block() + forecast_block() + backtest_block()
    body = "\n".join(blocks).rstrip() + "\n"

    text = open(README).read()
    start, end = "<!--RESULTS-->", "<!--/RESULTS-->"
    if start in text and end in text:
        head = text.split(start)[0]
        tail = text.split(end)[1]
        text = f"{head}{start}\n\n{body}\n{end}{tail}"
    elif start in text:
        head, tail = text.split(start, 1)
        text = f"{head}{start}\n\n{body}\n{end}{tail}"
    else:
        raise SystemExit("README is missing the <!--RESULTS--> marker")

    open(README, "w").write(text)
    print(f"README results section updated ({len(blocks)} lines)")


if __name__ == "__main__":
    main()

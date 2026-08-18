"""Charts written to results/ after a full run."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def cartpole_curve() -> None:
    path = os.path.join(RESULTS, "cartpole_history.json")
    if not os.path.exists(path):
        return
    returns = json.load(open(path))["returns"]
    roll = np.convolve(returns, np.ones(100) / 100, mode="valid")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(returns, alpha=0.3, lw=0.8, label="episode return")
    ax.plot(np.arange(len(roll)) + 99, roll, lw=2, label="100-episode average")
    ax.axhline(475, ls="--", c="crimson", lw=1, label="solved (475)")
    ax.set_xlabel("episode"); ax.set_ylabel("return")
    ax.set_title("DQN on CartPole-v1")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "cartpole_learning_curve.png"), dpi=130)
    plt.close(fig)


def forecast_bars() -> None:
    path = os.path.join(RESULTS, "forecast_report.json")
    if not os.path.exists(path):
        return
    rep = json.load(open(path))["horizons"]
    horizons = sorted(rep, key=int)
    models = ["arima", "lstm", "naive_random_walk"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    width = 0.25
    x = np.arange(len(horizons))
    for i, m in enumerate(models):
        axes[0].bar(x + i * width, [rep[h][m]["rmse"] for h in horizons], width, label=m)
        # The random walk makes no directional call, so it has no bar here.
        acc = [rep[h][m]["directional_accuracy"] or 0.0 for h in horizons]
        axes[1].bar(x + i * width, acc, width, label=m)
    for ax, title, ylab in ((axes[0], "Forecast error", "RMSE (index points)"),
                            (axes[1], "Directional accuracy", "hit rate")):
        ax.set_xticks(x + width); ax.set_xticklabels([f"{h}d" for h in horizons])
        ax.set_title(title); ax.set_ylabel(ylab); ax.legend(); ax.grid(alpha=0.3, axis="y")
    axes[1].axhline(0.5, ls="--", c="grey", lw=1)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "forecast_comparison.png"), dpi=130)
    plt.close(fig)


def backtest_bars() -> None:
    path = os.path.join(RESULTS, "backtest_report.json")
    if not os.path.exists(path):
        return
    rows = json.load(open(path))["strategies"]
    names = sorted(rows, key=lambda n: rows[n]["sharpe"], reverse=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title, pct in (
        (axes[0], "roi", "Return on investment", True),
        (axes[1], "sharpe", "Sharpe ratio", False),
        (axes[2], "max_drawdown", "Maximum drawdown", True),
    ):
        vals = [rows[n][key] for n in names]
        colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in vals]
        if key == "max_drawdown":
            colors = ["#e76f51"] * len(vals)
        ax.barh(names, vals, color=colors)
        ax.set_title(title); ax.grid(alpha=0.3, axis="x")
        ax.invert_yaxis()
        if pct:
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "backtest_comparison.png"), dpi=130)
    plt.close(fig)


def all_plots() -> None:
    cartpole_curve()
    forecast_bars()
    backtest_bars()


if __name__ == "__main__":
    all_plots()
    print("wrote charts to results/")

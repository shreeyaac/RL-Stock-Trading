#!/usr/bin/env python3
"""Run the whole pipeline: CartPole check -> forecasting -> backtest -> charts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from src import backtest, plots
from src import dqn_cartpole, forecast


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep RL for stock trading")
    ap.add_argument("--cartpole-episodes", type=int, default=800)
    ap.add_argument("--trader-episodes", type=int, default=120)
    ap.add_argument("--forecast-epochs", type=int, default=30)
    ap.add_argument("--skip-cartpole", action="store_true")
    args = ap.parse_args()

    t0 = time.time()

    if not args.skip_cartpole:
        print("[1/3] DQN on CartPole-v1")
        summary = dqn_cartpole.train(episodes=args.cartpole_episodes)
        print(json.dumps(summary, indent=2))

    print("\n[2/3] ARIMA vs LSTM forecasting")
    forecast.run(epochs=args.forecast_epochs)

    print("\n[3/3] Strategy backtest")
    report = backtest.run(episodes=args.trader_episodes,
                          forecast_epochs=args.forecast_epochs)
    print()
    backtest.print_table(report)

    plots.all_plots()

    # Keep the README's numbers in sync with the run that just produced them.
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__),
                                                 "scripts", "update_readme.py")],
                   check=False)

    print(f"\nDone in {time.time() - t0:.0f}s — results/ has the JSON reports and charts.")


if __name__ == "__main__":
    main()

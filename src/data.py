"""Price data loading for the Nifty 100 index.

Tries Yahoo Finance first. If the network is unavailable the module falls back to
a reproducible synthetic series so the full pipeline stays runnable offline; the
returned metadata always records which source was used.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

TICKER = "^CNX100"
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "nifty100.csv")


@dataclass
class PriceData:
    frame: pd.DataFrame
    source: str

    @property
    def close(self) -> pd.Series:
        return self.frame["close"]

    @property
    def returns(self) -> pd.Series:
        return self.frame["close"].pct_change().fillna(0.0)


def _from_yahoo(start: str, end: str | None) -> pd.DataFrame | None:
    try:
        import yfinance as yf

        raw = yf.download(TICKER, start=start, end=end, progress=False, auto_adjust=True)
    except Exception:
        return None
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    frame = raw[["Close"]].rename(columns={"Close": "close"})
    frame.index.name = "date"
    return frame.dropna()


def _synthetic(n_days: int, seed: int) -> pd.DataFrame:
    """Regime-switching geometric Brownian motion — bull, bear and choppy phases.

    A single-regime GBM is too easy to trade; alternating drift and volatility
    gives the agent and the baselines something that actually differentiates them.
    """
    rng = np.random.default_rng(seed)
    regimes = np.array([(0.0009, 0.008), (-0.0007, 0.016), (0.0002, 0.011)])
    lengths = rng.integers(120, 320, size=40)

    steps: list[np.ndarray] = []
    idx = 0
    while sum(len(s) for s in steps) < n_days:
        mu, sigma = regimes[idx % len(regimes)]
        steps.append(rng.normal(mu, sigma, size=int(lengths[idx % len(lengths)])))
        idx += 1
    log_ret = np.concatenate(steps)[:n_days]
    close = 10_000.0 * np.exp(np.cumsum(log_ret))

    dates = pd.bdate_range("2010-01-01", periods=n_days, name="date")
    return pd.DataFrame({"close": close}, index=dates)


def load(start: str = "2010-01-01", end: str | None = None, n_days: int = 3200,
         seed: int = 7, offline: bool = False) -> PriceData:
    if not offline:
        if os.path.exists(CACHE):
            frame = pd.read_csv(CACHE, index_col="date", parse_dates=True)
            if len(frame) > 500:
                return PriceData(frame, "yahoo-cache")
        frame = _from_yahoo(start, end)
        if frame is not None and len(frame) > 500:
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            frame.to_csv(CACHE)
            return PriceData(frame, "yahoo")
    return PriceData(_synthetic(n_days, seed), "synthetic")


def split(frame: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(frame) * train_frac)
    return frame.iloc[:cut].copy(), frame.iloc[cut:].copy()


if __name__ == "__main__":
    data = load()
    print(f"source={data.source} rows={len(data.frame)} "
          f"range={data.frame.index[0].date()}..{data.frame.index[-1].date()}")
    print(data.frame.tail())

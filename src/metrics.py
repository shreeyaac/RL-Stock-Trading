"""Risk and performance metrics used to score every strategy."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Performance:
    roi: float                 # total return over the test window
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float        # most negative peak-to-trough move, as a fraction
    calmar: float
    volatility: float
    win_rate: float
    n_trades: int

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def equity_curve(returns: pd.Series | np.ndarray, initial: float = 1.0) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return initial * np.cumprod(1.0 + r)


def max_drawdown(curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    excess = np.asarray(returns, dtype=float) - risk_free / TRADING_DAYS
    sd = excess.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return 0.0
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    excess = np.asarray(returns, dtype=float) - risk_free / TRADING_DAYS
    downside = excess[excess < 0]
    if downside.size == 0:
        return float("inf")
    dd = downside.std(ddof=1)
    if dd == 0 or not np.isfinite(dd):
        return 0.0
    return float(excess.mean() / dd * np.sqrt(TRADING_DAYS))


def evaluate(returns: pd.Series | np.ndarray, positions: np.ndarray | None = None,
             risk_free: float = 0.0) -> Performance:
    r = np.asarray(returns, dtype=float)
    curve = equity_curve(r)
    years = max(len(r) / TRADING_DAYS, 1e-9)
    roi = float(curve[-1] - 1.0)
    cagr = float(curve[-1] ** (1.0 / years) - 1.0) if curve[-1] > 0 else -1.0
    mdd = max_drawdown(curve)

    if positions is None:
        n_trades = 0
    else:
        pos = np.asarray(positions, dtype=float)
        n_trades = int(np.count_nonzero(np.diff(pos, prepend=0.0)))

    active = r[r != 0]
    win_rate = float((active > 0).mean()) if active.size else 0.0

    return Performance(
        roi=roi,
        cagr=cagr,
        sharpe=sharpe_ratio(r, risk_free),
        sortino=sortino_ratio(r, risk_free),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd != 0 else 0.0,
        volatility=float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        win_rate=win_rate,
        n_trades=n_trades,
    )


def strategy_returns(market_returns: np.ndarray, positions: np.ndarray,
                     cost_bps: float = 5.0) -> np.ndarray:
    """Apply yesterday's position to today's move, charging turnover costs.

    Positions are shifted by one bar so a signal built from data up to t is only
    traded at t+1 — without that shift the backtest silently looks ahead.
    """
    pos = np.asarray(positions, dtype=float)
    mkt = np.asarray(market_returns, dtype=float)
    lagged = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(np.diff(pos, prepend=0.0))
    return lagged * mkt - turnover * (cost_bps / 10_000.0)

"""ARIMA and LSTM forecasts of the Nifty 100 index across several horizons.

Both models are evaluated with walk-forward validation on a held-out tail of the
series, so every prediction is made from information available at that point in
time. Scores reported: RMSE, MAE, MAPE and directional accuracy.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import data as data_mod

warnings.filterwarnings("ignore")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
HORIZONS = (1, 5, 10, 21)          # 1 day, 1 week, 2 weeks, 1 month
ARIMA_ORDER = (2, 1, 2)


# ----------------------------------------------------------------- scoring ---
def score(y_true: np.ndarray, y_pred: np.ndarray, last_known: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true

    # Direction is judged against the last observed price, not the previous
    # prediction — that is the call a trader would actually act on. A model that
    # predicts "no change" (the random walk) makes no directional call at all,
    # so those bars are excluded rather than scored as wrong.
    called = y_pred != last_known
    if called.any():
        hit = np.sign(y_pred[called] - last_known[called]) == \
              np.sign(y_true[called] - last_known[called])
        direction = float(np.mean(hit))
    else:
        direction = None

    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "mape": float(np.mean(np.abs(err / y_true)) * 100.0),
        "directional_accuracy": direction,
        "n": int(len(y_true)),
    }


# ------------------------------------------------------------------- ARIMA ---
def arima_walk_forward(series: pd.Series, horizon: int, n_test: int = 120,
                       refit_every: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll an ARIMA(2,1,2) forward, refitting periodically to bound runtime."""
    from statsmodels.tsa.arima.model import ARIMA

    values = series.to_numpy(dtype=float)
    start = len(values) - n_test - horizon
    preds, actuals, last_known = [], [], []
    model_fit = None

    for i in range(n_test):
        cut = start + i
        history = values[:cut]
        if model_fit is None or i % refit_every == 0:
            try:
                model_fit = ARIMA(history, order=ARIMA_ORDER).fit()
            except Exception:
                model_fit = ARIMA(history, order=(1, 1, 0)).fit()
            fitted_len = cut
        else:
            model_fit = model_fit.append(values[fitted_len:cut], refit=False)
            fitted_len = cut

        preds.append(float(np.asarray(model_fit.forecast(steps=horizon))[-1]))
        actuals.append(float(values[cut + horizon - 1]))
        last_known.append(float(values[cut - 1]))

    return np.array(preds), np.array(actuals), np.array(last_known)


# -------------------------------------------------------------------- LSTM ---
class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int = 1, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def make_windows(values: np.ndarray, lookback: int, horizon: int):
    xs, ys = [], []
    for i in range(len(values) - lookback - horizon + 1):
        xs.append(values[i:i + lookback])
        ys.append(values[i + lookback + horizon - 1])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def lstm_forecast(series: pd.Series, horizon: int, n_test: int = 120,
                  lookback: int = 60, epochs: int = 30, seed: int = 0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict the log-return over `horizon`, then map back to a price level.

    Training on levels lets the network memorise a trend and score well while
    learning nothing; forecasting the return keeps the target stationary.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    values = series.to_numpy(dtype=float)
    log_px = np.log(values)
    split_at = len(values) - n_test - horizon

    x_all, y_all = [], []
    for i in range(lookback, len(values) - horizon + 1):
        window = log_px[i - lookback:i]
        x_all.append(np.diff(window, prepend=window[0]))            # log returns
        y_all.append(log_px[i + horizon - 1] - log_px[i - 1])       # forward return
    x_all = np.asarray(x_all, dtype=np.float32)[:, :, None]
    y_all = np.asarray(y_all, dtype=np.float32)[:, None]
    index_of = np.arange(lookback, len(values) - horizon + 1)

    train_mask = index_of < split_at
    x_tr = torch.from_numpy(x_all[train_mask])
    y_tr = torch.from_numpy(y_all[train_mask])
    x_te = torch.from_numpy(x_all[~train_mask])

    scale = float(y_tr.std()) or 1.0
    model = LSTMForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    n = len(x_tr)
    batch = 64
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx] / scale)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_ret = model(x_te).squeeze(1).numpy() * scale

    test_idx = index_of[~train_mask]
    last_known = values[test_idx - 1]
    preds = last_known * np.exp(pred_ret)
    actuals = values[test_idx + horizon - 1]
    return preds[-n_test:], actuals[-n_test:], last_known[-n_test:]


# --------------------------------------------------------------------- run ---
def run(n_test: int = 120, epochs: int = 30, quiet: bool = False) -> dict:
    price = data_mod.load()
    series = price.close
    report: dict = {"source": price.source, "n_observations": int(len(series)),
                    "horizons": {}}

    for h in HORIZONS:
        if not quiet:
            print(f"  horizon {h:2d}d ...", flush=True)
        a_pred, a_true, a_last = arima_walk_forward(series, h, n_test=n_test)
        l_pred, l_true, l_last = lstm_forecast(series, h, n_test=n_test, epochs=epochs)
        naive = a_last  # random walk: tomorrow equals today

        report["horizons"][str(h)] = {
            "arima": score(a_true, a_pred, a_last),
            "lstm": score(l_true, l_pred, l_last),
            "naive_random_walk": score(a_true, naive, a_last),
        }

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "forecast_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def signal_from_lstm(series: pd.Series, horizon: int = 5, n_test: int = 120,
                     epochs: int = 30) -> np.ndarray:
    """+1 when the LSTM forecasts a higher price than today, else 0 (long/flat)."""
    preds, _, last = lstm_forecast(series, horizon, n_test=n_test, epochs=epochs)
    return (preds > last).astype(float)


if __name__ == "__main__":
    rep = run()
    print(json.dumps(rep, indent=2))

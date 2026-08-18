# Deep RL for Stock Trading

Reinforcement learning and time-series forecasting applied to the **Nifty 100** index,
with an honest backtest that compares every model against buy-and-hold.

The project has three parts:

1. **A Double-DQN agent on CartPole-v1** — a control task with a known solved
   threshold, used to prove the RL implementation is correct before pointing it
   at financial data.
2. **ARIMA and LSTM forecasts** of the index across 1, 5, 10 and 21-day horizons,
   scored with walk-forward validation against a random-walk baseline.
3. **A backtest** of five strategies on the same held-out window, ranked by ROI,
   Sharpe ratio and maximum drawdown.

---

## Results

<!--RESULTS-->

### 1. DQN on CartPole-v1

- Greedy evaluation: **500.0 / 500** averaged over 20 episodes
- Best 100-episode training average: 338.6
- Reached the solved threshold (475): not within the run

![CartPole learning curve](results/cartpole_learning_curve.png)

The 100-episode average peaks and then collapses — catastrophic forgetting,
a well-known DQN failure mode. Checkpointing on the best rolling average
rather than the final weights is what preserves a policy that scores a
perfect 500 under greedy evaluation.

### 2. Forecasting the index: ARIMA vs LSTM

Walk-forward validation on 4091 daily observations (source: `yahoo-cache`).

| Horizon | Model | RMSE | MAPE | Directional accuracy |
|---|---|---|---|---|
| 1d | ARIMA(2,1,2) | 259.5 | 0.80% | 55.0% |
| 1d | LSTM | 260.6 | 0.80% | 51.7% |
| 1d | Random walk | 259.7 | 0.80% | n/a |
| 5d | ARIMA(2,1,2) | 554.9 | 1.73% | 47.5% |
| 5d | LSTM | 561.1 | 1.77% | 43.3% |
| 5d | Random walk | 554.2 | 1.73% | n/a |
| 10d | ARIMA(2,1,2) | 830.5 | 2.48% | 45.0% |
| 10d | LSTM | 851.9 | 2.59% | 45.8% |
| 10d | Random walk | 829.8 | 2.48% | n/a |
| 21d | ARIMA(2,1,2) | 1196.3 | 3.64% | 45.8% |
| 21d | LSTM | 1243.1 | 3.64% | 58.3% |
| 21d | Random walk | 1195.6 | 3.64% | n/a |

**Neither model beats the random walk on RMSE at any horizon.** Directional
accuracy sits near a coin flip and drops *below* 50% at 5 and 10 days.
This is the expected result for a liquid index, and it is exactly why the
naive baseline is in the table: without it, an RMSE of ~260 points on a
25,000-point index reads like a strong model.

The random walk predicts no change, so it makes no directional call and is
scored `n/a` rather than 0%.

![Forecast comparison](results/forecast_comparison.png)

### 3. Strategy backtest

All strategies scored on the same held-out window of 808 bars, with 5 bps charged on turnover.
Split: 2454 train / 818 validation / 819 test.

| Strategy | ROI | CAGR | Sharpe | Sortino | Max drawdown | Trades |
|---|---|---|---|---|---|---|
| Buy and hold | 41.8% | 11.5% | 0.88 | 1.16 | -17.5% | 1 |
| SMA crossover (10/50) | 26.5% | 7.6% | 0.75 | 0.78 | -13.6% | 21 |
| DQN (long/flat) | 2.8% | 0.9% | 0.14 | 0.16 | -15.9% | 265 |
| LSTM signal | 1.3% | 0.4% | 0.09 | 0.07 | -15.0% | 1 |
| DQN (long/flat/short) | -22.5% | -7.6% | -0.54 | -0.72 | -26.6% | 346 |
| ARIMA signal | -10.2% | -3.3% | -0.55 | -0.34 | -13.8% | 102 |

![Backtest comparison](results/backtest_comparison.png)

**Buy and hold ranks first by Sharpe ratio (0.88).**

That is the honest headline: on this index and this window, none of the
learned strategies beat simply holding the index after costs. The reasons
are worth stating plainly, because they are the actual findings.

- **The DQN's validation score does not survive contact with test data.** Its best validation Sharpe was 0.56, but the same weights score -0.54 on test. Validation Sharpe oscillated between roughly -1.1 and +0.6 across training with no trend, so taking the maximum over 35 noisy evaluations selects noise, not skill — model selection on a noisy metric is itself a form of overfitting.
- **Most of the short-side exposure is pure cost.** Restricting the agent to long/flat moves Sharpe from -0.54 to 0.14 (+0.68) and ROI from -22.5% to 2.8%. The index rose roughly 5x over the sample, so the freedom to short was mostly the freedom to lose money.
- **Turnover compounds the damage.** The unrestricted agent trades 346 times versus 1 for buy-and-hold. At 5 bps per unit of turnover that is a persistent drag which a weak signal cannot cover.
- **The ARIMA signal is worse than useless.** It trades 102 times to lose
  money, consistent with its sub-50% directional accuracy at the 5-day horizon.

A version of this project that reported only the agent's in-sample equity
curve would have shown a ~1e9x return. That number appears nowhere here
because it was a memorisation artifact — see below.

<!--/RESULTS-->

---

## Why the benchmarks matter

It is easy to build a trading backtest that looks spectacular and means nothing.
This project deliberately includes the two comparisons that expose that:

- **A random-walk baseline for the forecasters.** Predicting tomorrow's index
  level to within 0.8% sounds impressive until you notice that simply repeating
  today's price does just as well. Any forecaster that cannot beat "no change"
  has not learned anything, and reporting RMSE without that baseline hides it.
- **Buy-and-hold for the strategies.** On a market that trended upward over the
  test window, sitting still is a strong strategy. A trading agent has to beat it
  after costs, not just make money.

Three further details keep the backtest honest:

- **Positions are lagged one bar.** A signal computed from data up to time *t* is
  traded at *t+1*. Without that shift the backtest silently looks ahead and every
  metric becomes fiction.
- **Transaction costs are charged on turnover** (5 bps per unit traded), which is
  what penalises strategies that flip position constantly.
- **Feature normalisation uses training statistics only**, applied unchanged to
  validation and test.

## The overfitting problem, and the fix

The first version of the trading agent trained on one fixed pass over the full
price history and kept the final weights. In sample it reached roughly **1e9×
equity**; out of sample it produced a **negative Sharpe ratio**. It had memorised
a single trajectory — with a 10-bar window of 7 features, the observation is
effectively a fingerprint of the exact day, and a large network can simply look
up the right action.

Two changes fixed it, and neither is about the architecture:

- **Episodes are random contiguous windows** of the training split, so the agent
  sees many different market paths instead of replaying one.
- **The checkpoint is selected by Sharpe on a validation split** the agent never
  trains on. This is the step that stops a memoriser from being shipped.

That fix removed the fantasy, but it did not produce a profitable agent — it
produced an honest one. The validation Sharpe then oscillated between roughly
-1.1 and +0.6 across 35 evaluations with no upward trend, which is what "there is
no learnable signal in these features" actually looks like. Taking the best of
those 35 scores is itself a subtle form of overfitting: the maximum of a noisy
statistic is mostly noise, which is exactly why a validation Sharpe of 0.56 still
mapped to -0.54 on test.

The one change that did help was structural rather than statistical. Restricting
the action space to long/flat lifted the agent from -0.54 to +0.14 Sharpe and
from -22.5% to +2.8% ROI. The index roughly quintupled over the sample, so the
ability to short was overwhelmingly a way to lose money, and no amount of
training fixed what was really a mis-specified action space.

The same lesson showed up on CartPole: the 100-episode average peaked around 339
and then collapsed to 75 as training continued — catastrophic forgetting, a
well-known DQN failure mode. Checkpointing on the best rolling average rather
than the last episode is what turns that run into a policy that scores a perfect
500/500 under greedy evaluation.

---

## Project layout

```
src/
  data.py          Nifty 100 loader (Yahoo Finance, with an offline fallback)
  metrics.py       ROI, CAGR, Sharpe, Sortino, max drawdown, Calmar
  dqn.py           Double-DQN agent + uniform experience replay
  dqn_cartpole.py  CartPole-v1 training and greedy evaluation
  forecast.py      ARIMA walk-forward + LSTM forecaster
  trading_env.py   Gymnasium long/flat/short trading environment
  dqn_trader.py    Trains the agent, selects on validation Sharpe
  backtest.py      Runs and scores every strategy
  plots.py         Charts written to results/
tests/             17 tests covering metrics, env accounting and the agent
run_all.py         End-to-end pipeline
```

## Method

**Agent.** Double DQN — the online network selects the next action and the target
network scores it, which reduces the value overestimation of vanilla DQN. Uniform
experience replay (50k transitions) decorrelates sequential samples, a target
network synced every 500 gradient steps stabilises the bootstrap target, and
Huber loss limits the influence of outlier TD errors. On CartPole, a time-limit
truncation is deliberately *not* treated as terminal, since the episode ending at
500 steps says nothing about the value of that state.

**Environment.** Observation: a 10-bar window of 7 causal features (multi-horizon
returns, realised volatility, an SMA ratio, a z-score and RSI) plus the current
position, giving 71 dimensions. Actions: short / flat / long. Reward: the bar's
PnL net of costs, plus a small drawdown penalty so risk-taking is not rewarded
without limit.

**Forecasting.** ARIMA(2,1,2) is rolled forward and refit periodically. The LSTM
(2 layers, 64 hidden units) predicts the *forward log return* rather than the
price level — training on levels lets a network memorise a trend and score well
while learning nothing, because the target is non-stationary.

---

## Running it

```bash
make setup      # create .venv and install dependencies
make all        # full pipeline: CartPole -> forecasting -> backtest -> charts
```

Individual stages:

```bash
make cartpole   # train and evaluate the CartPole agent
make forecast   # ARIMA vs LSTM across all horizons
make backtest   # train the trading agent and score every strategy
make test       # run the test suite
```

Data is downloaded from Yahoo Finance and cached in `data/`. If the network is
unavailable the loader falls back to a reproducible regime-switching synthetic
series so the pipeline still runs; the source is recorded in every report.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

The suite checks the metric maths against hand-computed cases, verifies that a
long-only agent's PnL matches the market exactly when costs are zero, that a flat
agent earns exactly nothing, that positions are lagged by one bar, and that the
replay buffer, epsilon schedule and learning step behave as intended.

---

## What I would do next

In rough order of expected value:

1. **Give the agent something to learn from.** Seven technical features on a
   single index is a thin diet. Cross-sectional data, volume, volatility-regime
   labels or macro series would at least make a signal plausible.
2. **Select models on something less noisy than validation Sharpe.** Averaging
   over several seeds and several validation windows would stop the selection
   step from picking noise.
3. **Penalise turnover directly in the reward.** The agent trades hundreds of
   times because nothing in the reward discourages it beyond the cost term.
4. **Walk-forward retraining** rather than one fixed split, so the agent adapts
   to regime changes instead of assuming the training regime persists.

## Limitations

- Results come from a single index over one test window; they are not evidence
  that the approach generalises to other markets or periods.
- The cost model is a flat 5 bps on turnover, with no slippage, market impact or
  borrowing cost for short positions.
- Hyperparameters were chosen by hand rather than searched, so the comparison
  between strategies is fairer than the absolute numbers are meaningful.
- **This is a research exercise, not investment advice.**

## License

MIT

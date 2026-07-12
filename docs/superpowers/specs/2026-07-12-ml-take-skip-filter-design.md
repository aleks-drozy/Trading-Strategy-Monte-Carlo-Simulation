# ML Take/Skip Filter (Meta-Labeling) — Design Spec

**Date:** 2026-07-12
**Owner:** Aleksandrs Drozdovs
**Status:** approved (brainstorming), pending spec review

## Purpose

Can a simple, honestly-validated ML model act as a **take/skip filter** on the FYP IFVG+CISD strategy and
actually improve its economics — or not? This is **meta-labeling**: the strategy sets the *direction*, the
model only decides *whether to take each trade*. It uses the strategy's **real trades across a winning
regime (2025–26) and a losing regime (2023–24)**, and answers the question honestly — a null result is a
valid, reportable outcome.

## Context

The Monte Carlo study used only the 72 winning-period trades. The FYP repo also holds a 2023–24
out-of-sample log (~95 trades) where the same strategy **lost money** (win rate 36.3%, profit factor 0.86,
−$15,650). Combining both (~167 trades spanning both regimes) is the first dataset where "learn to skip the
bad trades" is a *real* question — the 72 winners alone have nothing to learn from. We deliberately do **not**
reimplement the strategy or synthesize trades (that is a separate stretch project).

## Goals

1. An honest answer to "can ML improve this strategy?" — walk-forward validation, no look-ahead, judged on
   **economic uplift vs. taking every trade**.
2. Reuse the tested MC data pipeline (`data/schema.py from_tradingview_csv`, `mc/metrics.py`). Extend the
   repo, don't fork.
3. Reproducible: cached market data, fixed seeds, pinned deps, one-command regeneration.
4. Portfolio-grade writeup (meta-labeling framing), honest even if the result is null.

## Non-Goals

- No strategy reimplementation, no synthetic/Kaggle trade generation.
- No gradient-boosting / heavy hyperparameter search (overfits at N≈167).
- No intraday market data — daily regime features only (honest and simple).
- No live trading.

## Data

- **Two committed TradingView logs**, both read by the existing `from_tradingview_csv`:
  - `data/NQ1_optimised.csv` — 2025–26, 72 trades (already committed).
  - `data/NQ1_2023_2024.csv` — 2023–24, ~95 trades (fetch from `fyp-trading-strategy/backtests/NQ1_2023_2024`, commit).
- A **combiner** loads both, tags each trade's `period` (`in_sample_2025_26` / `out_sample_2023_24`), and
  returns a **time-ordered** list of ~167 `Trade` records. Label per trade: **`win = pnl > 0`**.
- **Market data:** NASDAQ-100 **daily** bars (`^NDX`; fallback `QQQ`) via `yfinance`, from ~2022-06 to
  2026-03, **cached to `data/ndx_daily.csv` and committed** for reproducibility. (The index/ETF is a clean,
  reliably-available proxy for the futures' volatility/trend regime — which is all the features need.)

## Features (`ml/features.py`) — at-entry only, NO look-ahead

For each trade, using **only daily bars dated strictly before its entry date**:

- **Calendar / trade:** `day_of_week`, `month`, `direction` (long=1 / short=0).
- **Market-regime (from daily bars up to the prior close):**
  - realized volatility (std of the last 10 daily log-returns, annualized),
  - ATR(14) normalized by price,
  - prior-day return and prior-day range (high−low)/close,
  - trend: close vs SMA(20) and vs SMA(50) (percent above/below),
  - 5-day and 20-day momentum (return),
  - volatility-regime flag: current vol vs its 60-day median.
- **Excluded (look-ahead / outcome — never features):** `mfe`, `mae`, `exit_price`, `exit_time`, `pnl`,
  `return_pct`.
- **Output:** feature matrix `X` aligned to the trades, label vector `y`, and the `period` tag.
- **Leakage guard (a real test):** for each trade, assert every daily bar used is dated `< entry date`.

## Model (`ml/model.py`)

With ~167 rows, **simple and regularized**:
- **Primary:** `LogisticRegression` (L2) inside a `Pipeline` with `StandardScaler` — its coefficients reveal
  *which* regime signals matter.
- **Cross-check:** a shallow `DecisionTreeClassifier(max_depth=3)` for a non-linear comparison.
- Fixed `random_state`. No gradient-boosting (would overfit and mislead at this N).

## Validation (`ml/evaluate.py`) — the honesty core

- **Time-order** all trades by entry date.
- **Walk-forward:** `sklearn.model_selection.TimeSeriesSplit(n_splits=5)` (expanding window; train always
  precedes test). **Leakage test:** assert `max(train entry date) < min(test entry date)` for every fold.
- **Regime split:** train 2023–24 → test 2025–26, *and* train 2025–26 → test 2023–24 — does a model fit in
  one regime survive the other?
- **Metrics per out-of-sample fold/split:**
  - Statistical: accuracy, ROC-AUC, precision/recall on `win`.
  - **Economic (primary):** apply the model as take/skip (take if `P(win) ≥ threshold`, default 0.5), then
    compute profit factor / total P&L / win rate / max drawdown of the **taken** trades vs the **take-all**
    baseline, using the real `pnl` and `mc/metrics.py`.
- **Baselines:** take-all (strategy as-is) and **random-skip** (skip the same *count* at random, seeded) as a
  coin-flip control — the model must beat random skipping to mean anything.
- Report the **tiny-N caveat** and threshold sensitivity.

## Outputs

- `run_ml.py`: `run_ml_analysis(seed=0) -> dict` → writes `ml_results.json`; `main()` also writes charts.
- Charts: feature importance (logistic coefficients), out-of-sample equity curve (filtered vs take-all),
  and a ROC curve.
- `notebooks/02_take_skip_ml.ipynb` (self-contained, with the reroot cell 0) + `WRITEUP_ML.md`
  ("*Can ML improve this strategy? What the data actually says.*").
- Extend `README.md` to cover both studies.

## Testing (TDD)

- **features:** leakage test (only pre-entry bars used); a hand-checked value on a tiny fixture; no NaNs after
  the warmup window; excluded columns never appear in `X`.
- **combiner:** loads both logs → ~167 trades, time-ordered, win rate ≈ 0.45, `period` tags correct.
- **evaluate:** `TimeSeriesSplit` respects time order (train dates < test dates); take-all baseline equals the
  full-set metrics; random-skip control present and seeded.
- **model:** fits and predicts probabilities in `[0, 1]`.

## Reproducibility / dependencies

- Add to `requirements.txt`: `pandas`, `scikit-learn`, `yfinance` (numpy/matplotlib/pytest/jupyter already
  present).
- The `yfinance` fetch is **one-time**: the feature builder reads `data/ndx_daily.csv` if present, else fetches
  and writes it; the cache is committed so reruns need no network. Fixed seeds; `python run_ml.py` regenerates
  everything.

## Risks / honest expectations

- **~167 trades is small.** The regime-split is the honest stress test — a model fit on one regime likely
  won't generalize, and the economic uplift may be modest, zero, or negative. **All reported honestly.**
- **yfinance availability:** the committed cache mitigates; if `^NDX` is unavailable use `QQQ`, and commit
  whichever cache was fetched. The build has network for the one-time fetch.
- **Honesty gate:** the writeup must not claim an edge the walk-forward doesn't support. A null result
  ("ML does not reliably beat taking every trade on this data") is a valid deliverable and satisfies Goal 1.

## Repo integration

Extend `Trading-Strategy-Monte-Carlo-Simulation`. New files: `data/NQ1_2023_2024.csv`, `data/ndx_daily.csv`
(cache), `ml/{__init__,features,model,evaluate}.py`, `run_ml.py`, `ml_results.json`, `charts/ml_*.png`,
`notebooks/02_take_skip_ml.ipynb`, `WRITEUP_ML.md`, `tests/test_ml_*.py`. Reuse `data/schema.py` and
`mc/metrics.py`. Build on branch `feat/ml-filter`, merge to `master`.

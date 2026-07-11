# Trading Strategy Monte Carlo Simulation — Design Spec

**Date:** 2026-07-12
**Owner:** Aleksandrs Drozdovs
**Status:** approved (brainstorming), pending spec review

## Purpose

A robustness study on the IFVG+CISD final-year-project (FYP) trading strategy. The strategy's headline
result — **72 trades, 56.94% win rate, profit factor 1.703, ~$28.4K net P&L** (IFVG+CISD, Pine Script v6,
NASDAQ-100 / NQ futures) — is a single realised path. This project answers the question a quant
interviewer actually asks: *how much of that is edge, and how much is luck?* It does so with Monte Carlo
resampling of the real trades, and a separate, honestly-validated machine-learning "take/skip" filter
trained on a larger per-trade dataset.

The deliverable is portfolio-grade: a reproducible repo + two notebooks + charts + a blunt
"what the data actually says" writeup, later linked as a case study from the portfolio.

## Goals

1. Quantify the FYP strategy's robustness: turn one realised track record into distributions of profit
   factor, max drawdown, total return, and probability of ruin.
2. Demonstrate methodological maturity: correct bootstrap vs. order-permutation reasoning, walk-forward
   ML validation, and explicit honesty about small-sample limits.
3. Ship a reproducible artifact (fixed seeds, pinned deps, one-command regeneration).
4. Produce a writeup and charts strong enough to sit on the portfolio for Dublin quant/SWE employers.

## Non-Goals

- No live trading, brokerage, or order execution.
- No re-derivation of the Pine strategy logic; we consume its *trade output*, not its signals.
- No multi-asset portfolio optimisation.
- No claim that the ML filter is deployable — it is an honest research exercise, and a null result is an
  acceptable, reportable outcome.

## Data Sources and the Canonical Schema

Three sources, each mapped through one normalized per-trade table so MC/ML code never depends on origin.

| Source | Role | Notes |
|---|---|---|
| TradingView "List of Trades" CSV (real FYP 72) | **Monte Carlo** input (headline) | **Already committed** at `github.com/aleks-drozy/fyp-trading-strategy` → `backtests/NQ1_optimised.csv`. 72 trades; cumulative P&L reconciles to $28,400. No manual export needed. |
| Python backtest engine per-trade dump (larger N) | **ML take/skip** training set | Enough rows to train + honestly cross-validate. Uses yfinance data — approximates, does not reproduce, the FYP. |
| FYP aggregate stats (PF 1.703 / WR 56.94%) | **Validation target** | A correct bootstrap of the 72 must recover these. |

### Canonical trade schema (`data/schema.py`)

A pydantic-validated table. Columns:

- **Identity/timing:** `trade_id:int`, `entry_time:datetime`, `exit_time:datetime`, `direction:{long,short}`
- **Prices/PnL:** `entry_price:float`, `exit_price:float`, `pnl:float` (net of costs, **required for MC**),
  `pnl_r:float|null` (R-multiple = pnl / initial risk; preferred for MC when present), `return_pct:float|null`
- **ML features (as available):** `session`, `day_of_week`, `hour`, `gap`, `atr_regime`, `duration_min`,
  `mae`, `mfe`, and any setup-quality fields the source exposes
- **ML label:** derived, not stored raw — `win = pnl > 0` (and optionally `win_r = pnl_r >= threshold`)

**Adapters** normalize each source to this schema: `from_tradingview_csv()`, `from_engine_dump()`,
`from_fixture()`. The loader validates types, enforces MC-required columns, and fails loudly on malformed
input. Minimum viable MC input = an ordered sequence of `pnl` (or `pnl_r`).

**TradingView export format (the real FYP file):** two rows per trade — an `Entry ...` row and an
`Exit ...` row sharing one `Trade #`, with `Net P&L USD` repeated on both. `from_tradingview_csv()` pairs
rows by `Trade #`: entry time/price from the Entry row, exit time/price from the Exit row, `Net P&L USD`
taken once. Column mapping: `Net P&L USD`→`pnl`, `Type`→`direction` (long/short), `Favorable excursion
USD`→`mfe`, `Adverse excursion USD`→`mae`, `Signal`→setup label, `Date and time`→entry/exit times.
Note: no per-trade risk/stop is exported, so `pnl_r` is unavailable for this file — MC uses `pnl` (USD),
and a fixed-fractional risk model supplies the sizing assumption for probability-of-ruin.

## Monte Carlo Module (`mc/`) — on the real 72 trades

- **`bootstrap.py` — resample with replacement.** Draw N trades (N=72 by default; horizon configurable)
  with replacement, `n_sims` times (default 10,000). Per simulated sequence compute total return, profit
  factor, max drawdown, win rate. Output: full distributions + percentiles (5/50/95) + CIs. Answers
  "how good/bad could this edge have looked by chance?"
- **`reshuffle.py` — permutation without replacement.** Keep the exact multiset of 72 trades, permute
  only their order, `n_sims` times. Isolates *path-dependent* risk: max drawdown, longest losing streak,
  drawdown duration. (Bootstrap varies the multiset; reshuffle fixes it and varies only sequence — the two
  answer different questions and are reported separately.)
- **`ruin.py` — probability of ruin / drawdown-threshold breach.** Under an explicit risk model
  (parameterized: fixed-fractional risk-per-trade, e.g. 1%, and a ruin/critical-drawdown threshold),
  report the fraction of simulated paths that breach it. Assumptions stated in-line and in the writeup.
- **`metrics.py` — shared, pure functions.** profit_factor, max_drawdown, win_rate, streaks, equity curve.
  Hand-verifiable; unit-tested against known inputs.
- **Validation gate:** bootstrap means for PF and win rate must recover the observed aggregates
  (PF 1.703, WR 56.94%) within CI; a miss means the loader mis-parsed the trades.

**Honesty:** the module documents the i.i.d.-trades assumption, flags serial-correlation as a caveat,
notes costs are already inside `pnl`, and treats the wide CIs from N=72 as a finding, not a defect.

## ML Take/Skip Module (`ml/`) — on the engine per-trade dump

- **`features.py`** — per-trade features known *at entry time only* (no look-ahead). Label = `win`.
- **`model.py`** — gradient-boosted trees (sklearn `HistGradientBoostingClassifier`, optional LightGBM).
- **Validation = walk-forward / expanding time-series split. Never random k-fold** — trades are ordered,
  and random folds leak future information into the past. A test asserts every train index precedes its
  test index.
- **`evaluate.py`** — reports both statistical metrics (ROC-AUC, precision/recall) and the **economic**
  metric that actually matters: does taking only model-approved trades raise profit factor / cut drawdown
  versus the **take-all baseline**? Includes feature importance and an explicit overfitting/look-ahead
  caveat. A negligible or negative uplift is a valid, reported result.

## Repo Layout

```
Trading-Strategy-Monte-Carlo-Simulation/
├── data/
│   ├── raw/            # TradingView export + engine dump (gitignored)
│   ├── fixtures/       # committed synthetic fixture reproducing FYP aggregates (dev/test ONLY)
│   └── schema.py       # canonical schema + validating loaders/adapters
├── mc/{bootstrap,reshuffle,ruin,metrics}.py
├── ml/{features,model,evaluate}.py
├── notebooks/{01_monte_carlo.ipynb, 02_take_skip_ml.ipynb}
├── charts/             # exported PNG/SVG for writeup + portfolio
├── tests/              # pytest
├── run.py              # CLI: end-to-end → results.json + charts
├── WRITEUP.md  README.md  requirements.txt  .gitignore
```

## Stack

Python 3.11+, numpy, pandas, scipy, scikit-learn (+ optional lightgbm), matplotlib, pydantic, pytest,
jupyter. Reproducibility: fixed random seeds, pinned `requirements.txt`, `run.py` regenerates all outputs.

## Testing (TDD)

- `metrics.py`: hand-computed profit factor / max drawdown / streak assertions.
- `schema.py`: valid input loads; malformed input rejected with a clear error.
- MC: bootstrap of the fixture recovers the fixture's aggregates within CI; reshuffle preserves total P&L;
  ruin probability is monotonic in risk-per-trade.
- ML: leakage test (train indices < test indices for every split); evaluate reports the take-all baseline.

## Build Order (unblocked on the real export)

1. Schema + metrics + adapters. **Commit the real `NQ1_optimised.csv` into `data/`** (small, already
   public, makes the study reproducible). A tiny synthetic fixture stays for deterministic unit tests only.
2. Full Monte Carlo on the **real 72 trades**, validated against the aggregates (PF 1.703, WR 56.94%,
   cumulative $28,400).
3. ML module on the engine per-trade dump.
4. Notebooks, charts, WRITEUP.md — all sourced from the real data.

## Risks / Open Items

- **Real per-trade data: RESOLVED.** The 72-trade TradingView export is committed at
  `fyp-trading-strategy/backtests/NQ1_optimised.csv` (cumulative P&L reconciles to $28,400). The MC
  headline runs on real data from step 1; no manual export needed.
- **Engine per-trade dump does not exist yet:** the committed engine emits aggregates only; it must be
  re-run/modified to dump per-trade records. Scope this in the plan, or defer ML behind MC.
- **Small N=72:** limits MC precision (wide CIs) — reported as a finding. ML is deliberately kept off the
  72 for this reason.
- **Fixture role:** the synthetic fixture is now dev/test scaffolding only (deterministic unit tests);
  every chart and claim in the writeup is sourced from the real data.

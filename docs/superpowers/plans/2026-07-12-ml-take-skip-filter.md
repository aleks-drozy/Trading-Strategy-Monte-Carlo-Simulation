# ML Take/Skip Filter (Meta-Labeling) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test, honestly, whether a simple ML model used as a take/skip filter (meta-labeling) can beat "take every trade" on the FYP strategy's ~167 real trades spanning a winning (2025–26) and losing (2023–24) regime.

**Architecture:** Reuse the repo's tested `data/schema.py` adapter and `mc/metrics.py`. A combiner loads both real trade logs into one time-ordered table. A feature builder attaches market-regime features known *only at entry* (from cached NASDAQ-100 daily bars — no look-ahead). A simple logistic-regression model is validated walk-forward and across regimes, judged on **profit factor uplift vs. take-all**, against a **same-universe, same-count random-skip null band**. A runner writes `ml_results.json` + charts; a notebook and writeup tell the honest story.

**Tech Stack:** Python 3.11+, pandas, numpy, scikit-learn, yfinance, matplotlib, pytest, jupyter.

## Global Constraints

- Python **3.11+**; all deps pinned in `requirements.txt` (adds `pandas`, `scikit-learn`, `yfinance`).
- **Reproducible:** fixed seeds everywhere (`random_state=seed`, `np.random.default_rng(seed)`, default `seed=0`); market data fetched once and **committed as `data/ndx_daily.csv`**; `python run_ml.py` regenerates all outputs.
- **NO look-ahead (honesty core):** features use only daily bars dated **strictly before** each trade's entry day (`ndx.index < entry.normalize()`, which excludes the entry-day bar that closes at 16:00 — after the ~09:5x entry). `mfe`, `mae`, `exit_price`, `exit_time`, `pnl`, `return_pct` are the trade *outcome* and must **never** be features. The leakage test must perturb the **entry-day bar itself**, so a `<=` bug is caught.
- **Label:** `win = pnl > 0`.
- **Validation is walk-forward only — never random k-fold.** A test asserts `train entry dates < test entry dates` per split.
- **Judged on PROFIT FACTOR, not raw total P&L** (filtering changes the trade count, so total P&L is count-confounded). The primary claim is: *does the model-filtered profit factor beat the take-all profit factor AND exceed the 95th percentile of a same-universe, same-count random-skip null distribution?*
- **The random-skip null MUST be same-universe, same-count:** draw from the exact pooled out-of-sample (walk-forward test-fold) trades the model actually chose from — never the full sample — and report its profit-factor distribution (not just total P&L).
- **Model:** `LogisticRegression` (L2, standardized) primary + shallow `DecisionTreeClassifier(max_depth=3)` cross-check. **No gradient-boosting** (overfits at N≈167).
- **Honesty:** a null result ("ML does not reliably beat take-all here") is a valid deliverable; the writeup must not claim an edge the walk-forward + null band don't support. Distinguish "skipped everything (n=0)" from "took losers (low PF)". Anchor accuracy to the **majority-class** rate, not 50%.
- **Reuse:** `data/schema.py from_tradingview_csv` and `mc/metrics.py`. Market source: `^NDX` daily (fallback `QQQ`).
- **Windows shell:** venv Python is `.venv/Scripts/python`; run shell snippets in **Git Bash**; commit on branch `feat/ml-filter`, never `master`; never `git add` `.venv/` or `.superpowers/`.

---

### Task 1: Dependencies + second trade log + combiner

**Files:**
- Modify: `requirements.txt`
- Create: `data/NQ1_2023_2024.csv` (the real 2023–24 log, committed)
- Create: `data/combine.py`
- Test: `tests/test_combine.py`

**Interfaces:**
- Consumes: `data.schema.from_tradingview_csv` (existing).
- Produces: `load_combined_trades() -> pandas.DataFrame` — one row per trade, columns `trade_id, period, entry_time, exit_time, direction, entry_price, exit_price, pnl, mfe, mae, win`, sorted ascending by `entry_time`. `period` ∈ {`in_sample_2025_26`, `out_sample_2023_24`}; `win = pnl > 0` (bool).

- [ ] **Step 1: Add dependencies** — append to `requirements.txt`:

```
pandas==2.2.3
scikit-learn==1.5.2
yfinance==0.2.44
```

- [ ] **Step 2: Fetch the second real trade log and count it robustly** (Git Bash)

The remote object is a blob named `NQ1_2023_2024` (no extension — confirmed in the repo tree). Fetch it, verify the header, and count via the adapter (not a line-count heuristic):
```bash
gh api -H "Accept: application/vnd.github.raw" \
  "repos/aleks-drozy/fyp-trading-strategy/contents/backtests/NQ1_2023_2024" \
  > data/NQ1_2023_2024.csv
head -1 data/NQ1_2023_2024.csv        # must match NQ1_optimised.csv's 15-column TradingView header
.venv/Scripts/python -c "from data.schema import from_tradingview_csv; print('out-sample trades:', len(from_tradingview_csv('data/NQ1_2023_2024.csv')))"
```
Expected: same header; ~95 out-sample trades. **Record the exact count.** If the header is wrong or the count is implausibly small (< 80), the fetch failed — stop and fix before continuing.

- [ ] **Step 3: Install the new deps** — `.venv/Scripts/python -m pip install -r requirements.txt` → pandas, scikit-learn, yfinance install cleanly.

- [ ] **Step 4: Write the failing test** `tests/test_combine.py`

```python
from data.combine import load_combined_trades

def test_combined_trades_shape_periods_labels():
    df = load_combined_trades()
    n_in = (df["period"] == "in_sample_2025_26").sum()
    n_out = (df["period"] == "out_sample_2023_24").sum()
    assert n_in == 72                              # the known in-sample log
    assert n_out >= 80                             # the ~95-trade 2023-24 log; loud if the fetch broke
    assert len(df) == n_in + n_out                 # combiner keeps every row (structural, no magic total)
    assert df["entry_time"].is_monotonic_increasing
    assert df["win"].dtype == bool
    assert df["win"].tolist() == (df["pnl"] > 0).tolist()
    assert 0.35 <= df["win"].mean() <= 0.55        # ~45% across both regimes
```

- [ ] **Step 5: Run to verify failure** — `.venv/Scripts/python -m pytest tests/test_combine.py -q` → FAIL (`ModuleNotFoundError: No module named 'data.combine'`).

- [ ] **Step 6: Implement `data/combine.py`**

```python
"""Combine both real TradingView trade logs into one time-ordered table."""
from __future__ import annotations
import pandas as pd
from data.schema import from_tradingview_csv

LOGS = {
    "in_sample_2025_26": "data/NQ1_optimised.csv",
    "out_sample_2023_24": "data/NQ1_2023_2024.csv",
}


def load_combined_trades() -> pd.DataFrame:
    # NOTE: trade_id is per-log (both logs number from 1), so it is NOT unique across periods.
    # Downstream code keys off the reset index, never trade_id.
    rows = []
    for period, path in LOGS.items():
        for t in from_tradingview_csv(path):
            rows.append({
                "trade_id": t.trade_id, "period": period,
                "entry_time": t.entry_time, "exit_time": t.exit_time,
                "direction": t.direction, "entry_price": t.entry_price,
                "exit_price": t.exit_price, "pnl": t.pnl, "mfe": t.mfe, "mae": t.mae,
                "win": t.pnl > 0,
            })
    df = pd.DataFrame(rows)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    return df.sort_values("entry_time").reset_index(drop=True)
```

- [ ] **Step 7: Run the test, verify pass** — `.venv/Scripts/python -m pytest tests/test_combine.py -q` → `1 passed`. (If `n_out >= 80` fails, the fetch is wrong — re-check Step 2; do not weaken the `== 72`, ordering, or label asserts.)

- [ ] **Step 8: Commit**

```bash
git add requirements.txt data/NQ1_2023_2024.csv data/combine.py tests/test_combine.py
git commit -m "feat: combine both real trade logs (~167, both regimes) + deps"
```

---

### Task 2: Market data loader (cache-or-fetch)

**Files:**
- Create: `ml/__init__.py` (empty), `ml/market.py`
- Create: `data/ndx_daily.csv` (fetched once, committed)
- Test: `tests/test_market.py`

**Interfaces:**
- Produces: `load_ndx_daily(start="2022-06-01", end="2026-03-01") -> pandas.DataFrame` — daily bars indexed by a `DatetimeIndex` named `Date`, columns `Open, High, Low, Close`, ascending. Reads `data/ndx_daily.csv` if present, else fetches via yfinance (`^NDX`, fallback `QQQ`) and writes the cache.

- [ ] **Step 1: Implement `ml/market.py`** (create `ml/__init__.py` empty first)

```python
"""NASDAQ-100 daily bars for market-regime features. Cache-or-fetch; cache committed."""
from __future__ import annotations
import os
import pandas as pd

CACHE = "data/ndx_daily.csv"


def load_ndx_daily(start: str = "2022-06-01", end: str = "2026-03-01") -> pd.DataFrame:
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, parse_dates=["Date"]).set_index("Date").sort_index()
    return _fetch_and_cache(start, end)


def _fetch_and_cache(start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    for ticker in ("^NDX", "QQQ"):
        raw = yf.download(ticker, start=start, end=end, interval="1d",
                          auto_adjust=False, progress=False)
        if raw is not None and len(raw) > 100:
            if isinstance(raw.columns, pd.MultiIndex):      # single-ticker MultiIndex gotcha
                raw.columns = raw.columns.get_level_values(0)
            df = raw[["Open", "High", "Low", "Close"]].copy()
            df.index.name = "Date"
            df.to_csv(CACHE)
            return pd.read_csv(CACHE, parse_dates=["Date"]).set_index("Date").sort_index()
    raise RuntimeError("could not fetch ^NDX or QQQ daily data from yfinance")
```

- [ ] **Step 2: Fetch + cache the real data once** (needs network)

Run: `.venv/Scripts/python -c "from ml.market import load_ndx_daily; d=load_ndx_daily(); print(len(d), d.index.min().date(), d.index.max().date()); print(list(d.columns))"`
Expected: ~900+ rows, min date ≤ 2022-07, max date ≥ 2026-02, columns `['Open','High','Low','Close']`; `data/ndx_daily.csv` now exists. If `^NDX` fails it falls back to `QQQ` — commit whichever cache was written.

- [ ] **Step 3: Write the test** (reads the committed cache) `tests/test_market.py`

```python
import pandas as pd
from ml.market import load_ndx_daily

def test_ndx_cache_loads_and_covers_trade_range():
    df = load_ndx_daily()
    assert {"Open", "High", "Low", "Close"}.issubset(df.columns)
    assert df.index.is_monotonic_increasing
    assert len(df) > 500
    assert df.index.min() <= pd.Timestamp("2023-01-15")   # warmup before the first 2023 trade
    assert df.index.max() >= pd.Timestamp("2026-02-01")   # through the last 2026 trade
    assert df["Close"].notna().all()
```

- [ ] **Step 4: Run the test, verify pass** — `.venv/Scripts/python -m pytest tests/test_market.py -q` → `1 passed`.

- [ ] **Step 5: Commit** (including the committed cache)

```bash
git add ml/__init__.py ml/market.py data/ndx_daily.csv tests/test_market.py
git commit -m "feat: cached NASDAQ-100 daily bars for market-regime features"
```

---

### Task 3: Feature builder — at-entry only, no look-ahead

**Files:**
- Create: `ml/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `load_combined_trades()` (Task 1), `load_ndx_daily()` (Task 2).
- Produces: `FEATURE_COLS: list[str]` (12 names), `EXCLUDED: set[str]`, and
  `build_features(trades, ndx) -> (X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame)` where `X` columns are exactly `FEATURE_COLS`, `y` is int `win`, `meta` has `period, entry_time, pnl`. Trades without ≥60 prior daily bars are dropped.

- [ ] **Step 1: Write the failing tests** `tests/test_features.py`

```python
import pandas as pd
from ml.features import build_features, FEATURE_COLS, EXCLUDED

def _flat_ndx(n=120, start="2022-08-01"):
    dates = pd.bdate_range(start, periods=n)
    c = pd.Series(100.0, index=dates)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c})

def test_no_lookahead_entry_day_and_later_bars_ignored():
    ndx = _flat_ndx()
    entry = ndx.index[80]
    trades = pd.DataFrame([{"entry_time": entry, "direction": "long", "win": True,
                            "period": "p", "pnl": 1.0}])
    ndx_future = ndx.copy()
    ndx_future.iloc[80:] *= 5          # perturb the ENTRY-DAY bar (idx 80) AND everything after
    X_base, _, _ = build_features(trades, ndx)
    X_fut, _, _ = build_features(trades, ndx_future)
    # correct '< entry_day' excludes the entry-day bar -> features identical.
    # a leaky '<= entry_day' would include idx 80 (perturbed) -> features differ -> this test fails.
    assert X_base.equals(X_fut)

def test_columns_are_exactly_feature_cols_and_exclude_outcomes():
    ndx = _flat_ndx()
    entry = ndx.index[90]
    trades = pd.DataFrame([{"entry_time": entry, "direction": "short", "win": False,
                            "period": "p", "pnl": -1.0, "mfe": 9.0, "mae": -9.0}])
    X, y, meta = build_features(trades, ndx)
    assert list(X.columns) == FEATURE_COLS
    assert not (set(X.columns) & EXCLUDED)
    assert X.notna().all().all()
    assert y.iloc[0] == 0 and meta.loc[0, "pnl"] == -1.0
    assert X.loc[0, "is_long"] == 0

def test_warmup_drop():
    ndx = _flat_ndx()
    early = ndx.index[10]              # only 10 prior bars -> dropped
    trades = pd.DataFrame([{"entry_time": early, "direction": "long", "win": True,
                            "period": "p", "pnl": 1.0}])
    X, y, meta = build_features(trades, ndx)
    assert len(X) == 0
```

- [ ] **Step 2: Run to verify failure** — `.venv/Scripts/python -m pytest tests/test_features.py -q` → FAIL (module missing).

- [ ] **Step 3: Implement `ml/features.py`**

```python
"""At-entry market-regime features. Uses ONLY daily bars dated strictly before each trade's entry day.

Timezone note: TradingView exports the NQ New-York-session strategy in US/Eastern; entries cluster at
09:3x-10:0x ET, so aligning each trade's calendar entry date to ^NDX (US market) daily dates is correct.
If a future export is in another timezone, convert entry timestamps to US/Eastern before .normalize().
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# outcome / look-ahead fields that must never be features
EXCLUDED = {"mfe", "mae", "exit_price", "exit_time", "pnl", "return_pct"}

FEATURE_COLS = [
    "day_of_week", "month", "is_long",           # calendar/trade (ordinal — do not over-read coefficients)
    "vol_10d", "atr14_pct", "prior_ret", "prior_range_pct",
    "trend_sma20", "trend_sma50", "mom_5d", "mom_20d", "vol_regime",
]

MIN_HISTORY = 60


def _daily_features(ndx: pd.DataFrame, entry_day: pd.Timestamp) -> dict | None:
    hist = ndx[ndx.index < entry_day]              # STRICTLY before the entry day -> no look-ahead
    if len(hist) < MIN_HISTORY:
        return None
    close, high, low = hist["Close"], hist["High"], hist["Low"]
    logret = np.log(close / close.shift(1))
    vol_10d = float(logret.tail(10).std() * np.sqrt(252))
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
                   axis=1).max(axis=1)
    atr14 = float(tr.tail(14).mean())
    last = float(close.iloc[-1])
    vol_series = logret.rolling(10).std() * np.sqrt(252)
    vol_median60 = float(vol_series.tail(60).median())
    return {
        "vol_10d": vol_10d,
        "atr14_pct": atr14 / last,
        "prior_ret": float(close.iloc[-1] / close.iloc[-2] - 1),
        "prior_range_pct": float((high.iloc[-1] - low.iloc[-1]) / last),
        "trend_sma20": last / float(close.tail(20).mean()) - 1,
        "trend_sma50": last / float(close.tail(50).mean()) - 1,
        "mom_5d": float(close.iloc[-1] / close.iloc[-6] - 1),
        "mom_20d": float(close.iloc[-1] / close.iloc[-21] - 1),
        "vol_regime": float(vol_10d > vol_median60),
    }


def build_features(trades: pd.DataFrame, ndx: pd.DataFrame):
    feats, keep = [], []
    for i, t in trades.iterrows():
        entry = pd.Timestamp(t["entry_time"])
        d = _daily_features(ndx, entry.normalize())     # normalize() -> midnight of the entry day
        if d is None:
            continue
        d.update({
            "day_of_week": int(entry.dayofweek),
            "month": int(entry.month),
            "is_long": 1 if t["direction"] == "long" else 0,
        })
        feats.append(d)
        keep.append(i)
    X = pd.DataFrame(feats, columns=FEATURE_COLS).reset_index(drop=True)
    kept = trades.loc[keep].reset_index(drop=True)
    y = kept["win"].astype(int)
    meta = kept[["period", "entry_time", "pnl"]].reset_index(drop=True)
    return X, y, meta
```

- [ ] **Step 4: Run the tests, verify pass** — `.venv/Scripts/python -m pytest tests/test_features.py -q` → `3 passed`.

- [ ] **Step 5: Smoke-check on the real data** — `.venv/Scripts/python -c "from data.combine import load_combined_trades; from ml.market import load_ndx_daily; from ml.features import build_features; X,y,m=build_features(load_combined_trades(), load_ndx_daily()); print(X.shape,'wins',int(y.sum()),'/',len(y))"` → ~160+ rows × 12 features (all real trades have >60 prior daily bars).

- [ ] **Step 6: Commit**

```bash
git add ml/features.py tests/test_features.py
git commit -m "feat: at-entry market-regime features; leakage test guards the entry-day bar"
```

---

### Task 4: Model factory

**Files:**
- Create: `ml/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces: `make_model(seed=0) -> sklearn.pipeline.Pipeline` (StandardScaler + L2 LogisticRegression); `make_tree(seed=0) -> DecisionTreeClassifier(max_depth=3)`.

- [ ] **Step 1: Write the failing test** `tests/test_model.py`

```python
import numpy as np
from sklearn.pipeline import Pipeline
from ml.model import make_model, make_tree

def test_logreg_pipeline_fits_and_predicts_proba():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)); y = (X[:, 0] > 0).astype(int)
    m = make_model(seed=0)
    assert isinstance(m, Pipeline)
    m.fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert p.min() >= 0.0 and p.max() <= 1.0

def test_tree_is_shallow_and_deterministic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4)); y = (X[:, 1] > 0).astype(int)
    t1 = make_tree(seed=0).fit(X, y); t2 = make_tree(seed=0).fit(X, y)
    assert t1.get_params()["max_depth"] == 3
    assert (t1.predict(X) == t2.predict(X)).all()
```

- [ ] **Step 2: Run to verify failure** — `.venv/Scripts/python -m pytest tests/test_model.py -q` → FAIL (module missing).

- [ ] **Step 3: Implement `ml/model.py`**

```python
"""Small, regularized models — deliberately simple for N~167 (no gradient-boosting)."""
from __future__ import annotations
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def make_model(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=seed)),
    ])


def make_tree(seed: int = 0) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=3, random_state=seed)
```

- [ ] **Step 4: Run the tests, verify pass** — `.venv/Scripts/python -m pytest tests/test_model.py -q` → `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add ml/model.py tests/test_model.py
git commit -m "feat: simple regularized model factory (logistic + shallow tree)"
```

---

### Task 5: Evaluation — walk-forward, regime split, PF uplift, same-universe random-skip

**Files:**
- Create: `ml/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `mc.metrics` (profit_factor, total_pnl, win_rate, max_drawdown).
- Produces:
  - `economic_summary(pnls) -> dict` — `{n, total_pnl, profit_factor, win_rate, max_drawdown}`.
  - `walk_forward(X, y, entry_times, pnl, model_factory, n_splits=5, threshold=0.5) -> dict` — keys `n_splits, threshold, accuracy_mean, majority_class_accuracy, roc_auc_mean, precision_mean, recall_mean, per_fold, filtered, take_all, _oos`. `_oos` holds the raw pooled out-of-sample arrays `{pnl, true, prob, take}` (the model's actual opportunity set — for the null control + charts; the runner strips it before persisting).
  - `regime_split(X, y, period, pnl, model_factory, threshold=0.5) -> dict` — `{train_out_test_in, train_in_test_out}`, each `{filtered, take_all}`.
  - `random_skip_baseline(pnl, n_taken, seed=0, n_boot=1000) -> dict` — same-universe control: `{n_taken, n_boot, total_pnl:{mean,p5,p50,p95}, profit_factor:{...}, win_rate:{...}}`.

- [ ] **Step 1: Write the failing tests** `tests/test_evaluate.py`

```python
import numpy as np
import pandas as pd
import pytest
from ml.evaluate import economic_summary, walk_forward, regime_split, random_skip_baseline
from ml.model import make_model

def test_economic_summary_matches_metrics():
    s = economic_summary([100.0, -50.0, -50.0, 200.0, -25.0])
    assert s["n"] == 5 and s["total_pnl"] == 175.0
    assert s["profit_factor"] == 300.0 / 125.0 and s["max_drawdown"] == 100.0

def test_walk_forward_keys_and_same_universe_control_pool():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] > 0).astype(int))
    times = pd.Series(pd.bdate_range("2023-01-01", periods=n))
    pnl = pd.Series(np.where(y == 1, 100.0, -80.0))
    out = walk_forward(X, y, times, pnl, lambda: make_model(0), n_splits=5)
    assert {"filtered", "take_all", "accuracy_mean", "majority_class_accuracy",
            "precision_mean", "recall_mean", "per_fold", "_oos"} <= set(out)
    # _oos is the SAME universe the model chose from: take_all n == len(_oos pnl)
    assert out["take_all"]["n"] == len(out["_oos"]["pnl"]) > 0
    assert out["filtered"]["n"] <= out["take_all"]["n"]
    assert len(out["per_fold"]) == 5

def test_walk_forward_asserts_on_unordered_times():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)))
    y = pd.Series(rng.integers(0, 2, size=40))
    pnl = pd.Series(np.where(y == 1, 10.0, -8.0))
    bad = pd.Series(pd.bdate_range("2023-01-01", periods=40)[::-1])   # DESCENDING
    with pytest.raises(AssertionError):
        walk_forward(X, y, bad, pnl, lambda: make_model(0), n_splits=4)

def test_regime_split_shapes():
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame(rng.normal(size=(n, 3)))
    y = pd.Series(rng.integers(0, 2, size=n))
    period = pd.Series(["out_sample_2023_24"] * 30 + ["in_sample_2025_26"] * 30)
    pnl = pd.Series(np.where(y == 1, 10.0, -8.0))
    r = regime_split(X, y, period, pnl, lambda: make_model(0))
    assert set(r) == {"train_out_test_in", "train_in_test_out"}
    for k in r:
        assert r[k]["filtered"]["n"] <= r[k]["take_all"]["n"]

def test_random_skip_baseline_seeded_reports_pf_band():
    pnl = [100.0, -80.0] * 5
    a = random_skip_baseline(pnl, n_taken=5, seed=0, n_boot=500)
    b = random_skip_baseline(pnl, n_taken=5, seed=0, n_boot=500)
    assert a == b and a["n_taken"] == 5
    for metric in ("total_pnl", "profit_factor", "win_rate"):
        assert set(a[metric]) == {"mean", "p5", "p50", "p95"}
```

- [ ] **Step 2: Run to verify failure** — `.venv/Scripts/python -m pytest tests/test_evaluate.py -q` → FAIL (module missing).

- [ ] **Step 3: Implement `ml/evaluate.py`**

```python
"""Honest evaluation: walk-forward, regime split, PF uplift vs take-all, same-universe random-skip null."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from mc.metrics import profit_factor, total_pnl, win_rate, max_drawdown


def economic_summary(pnls) -> dict:
    p = list(pnls)
    return {
        "n": len(p),
        "total_pnl": total_pnl(p) if p else 0.0,
        "profit_factor": profit_factor(p) if p else 0.0,
        "win_rate": win_rate(p) if p else 0.0,
        "max_drawdown": max_drawdown(p) if p else 0.0,
    }


def walk_forward(X, y, entry_times, pnl, model_factory, n_splits=5, threshold=0.5) -> dict:
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=int)
    pa = np.asarray(pnl, dtype=float)
    times = pd.to_datetime(pd.Series(list(entry_times)).reset_index(drop=True))
    oos_pnl, oos_true, oos_prob, oos_take, taken = [], [], [], [], []
    accs, aucs, precs, recs, per_fold = [], [], [], [], []
    for tr, te in TimeSeriesSplit(n_splits=n_splits).split(Xa):
        # strict '<' is the causality invariant; entry timestamps are distinct at minute resolution
        # for a one-trade-per-session strategy, so no legitimate boundary tie occurs.
        assert times.iloc[tr].max() < times.iloc[te].min(), "walk-forward: train must precede test"
        model = model_factory().fit(Xa[tr], ya[tr])
        prob = model.predict_proba(Xa[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        take = prob >= threshold
        oos_pnl.extend(pa[te].tolist()); oos_true.extend(ya[te].tolist())
        oos_prob.extend(prob.tolist()); oos_take.extend(take.tolist())
        taken.extend(pa[te][take].tolist())
        accs.append(float((pred == ya[te]).mean()))
        if len(np.unique(ya[te])) == 2:
            aucs.append(float(roc_auc_score(ya[te], prob)))
        precs.append(float(precision_score(ya[te], pred, zero_division=0)))
        recs.append(float(recall_score(ya[te], pred, zero_division=0)))
        per_fold.append({"n_test": int(len(te)), "n_taken": int(take.sum()),
                         "take_rate": float(take.mean())})
    base = float(np.mean(ya))
    return {
        "n_splits": n_splits, "threshold": threshold,
        "accuracy_mean": float(np.mean(accs)),
        "majority_class_accuracy": max(base, 1 - base),   # no-skill anchor (NOT 0.5)
        "roc_auc_mean": float(np.mean(aucs)) if aucs else None,
        "precision_mean": float(np.mean(precs)),
        "recall_mean": float(np.mean(recs)),
        "per_fold": per_fold,
        "filtered": economic_summary(taken),
        "take_all": economic_summary(oos_pnl),
        "_oos": {"pnl": oos_pnl, "true": oos_true, "prob": oos_prob, "take": oos_take},
    }


def _fit_predict_take(Xtr, ytr, Xte, pte, model_factory, threshold):
    model = model_factory().fit(np.asarray(Xtr, float), np.asarray(ytr, int))
    prob = model.predict_proba(np.asarray(Xte, float))[:, 1]
    take = prob >= threshold
    return {"filtered": economic_summary(np.asarray(pte, float)[take].tolist()),
            "take_all": economic_summary(list(pte))}


def regime_split(X, y, period, pnl, model_factory, threshold=0.5) -> dict:
    period = pd.Series(list(period)).reset_index(drop=True)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(list(y)).reset_index(drop=True)
    pnl = pd.Series(list(pnl)).reset_index(drop=True)
    out_m = period == "out_sample_2023_24"
    in_m = period == "in_sample_2025_26"
    return {
        # realistic FORWARD generalization: train on the earlier losing regime, test on the later winning one
        "train_out_test_in": _fit_predict_take(X[out_m], y[out_m], X[in_m], pnl[in_m], model_factory, threshold),
        # ANTI-CAUSAL symmetry probe: trains on the LATER regime to score the EARLIER one (not deployable)
        "train_in_test_out": _fit_predict_take(X[in_m], y[in_m], X[out_m], pnl[out_m], model_factory, threshold),
    }


def _band(a: np.ndarray) -> dict:
    finite = a[np.isfinite(a)]
    return {"mean": float(finite.mean()), "p5": float(np.percentile(finite, 5)),
            "p50": float(np.percentile(finite, 50)), "p95": float(np.percentile(finite, 95))}


def random_skip_baseline(pnl, n_taken, seed=0, n_boot=1000) -> dict:
    """Same-count random skipping FROM THE SAME UNIVERSE the model was evaluated on.
    Pass the pooled out-of-sample pnl (walk_forward()['_oos']['pnl']), NOT the full sample."""
    pa = np.asarray(pnl, dtype=float)
    k = int(min(n_taken, len(pa)))
    rng = np.random.default_rng(seed)
    totals, pfs, wrs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        s = pa[rng.choice(len(pa), size=k, replace=False)]
        totals[i] = s.sum(); pfs[i] = profit_factor(s.tolist()); wrs[i] = win_rate(s.tolist())
    return {"n_taken": k, "n_boot": n_boot,
            "total_pnl": _band(totals), "profit_factor": _band(pfs), "win_rate": _band(wrs)}
```

- [ ] **Step 4: Run the tests, verify pass** — `.venv/Scripts/python -m pytest tests/test_evaluate.py -q` → `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add ml/evaluate.py tests/test_evaluate.py
git commit -m "feat: walk-forward (+precision/recall/per-fold) + regime-split + same-universe PF null control"
```

---

### Task 6: Runner — `ml_results.json` + charts

**Files:**
- Create: `run_ml.py`
- Test: `tests/test_run_ml.py`

**Interfaces:**
- Consumes: `data.combine`, `ml.market`, `ml.features`, `ml.model`, `ml.evaluate`.
- Produces: `run_ml_analysis(seed=0) -> dict` (the `_oos` raw arrays are stripped from the returned dict — they are used internally for the control and charts); `main() -> None` (writes `ml_results.json` (inf sanitized to null) + 4 charts).

- [ ] **Step 1: Write the failing test** `tests/test_run_ml.py`

```python
from run_ml import run_ml_analysis

def test_ml_results_structure_and_same_universe_control():
    r = run_ml_analysis(seed=0)
    assert r["n_trades_used"] >= 130
    for k in ("take_all", "walk_forward_logreg", "walk_forward_tree",
              "regime_split", "random_skip_baseline", "feature_names"):
        assert k in r
    wf = r["walk_forward_logreg"]
    assert {"filtered", "take_all", "accuracy_mean", "majority_class_accuracy",
            "precision_mean", "roc_auc_mean", "per_fold"} <= set(wf)
    assert "_oos" not in wf                                  # raw arrays not persisted
    # the random-skip null is drawn from the SAME universe the model chose from
    assert r["random_skip_baseline"]["n_taken"] == wf["filtered"]["n"]
    assert "profit_factor" in r["random_skip_baseline"]     # PF null band on the primary metric
    assert len(r["feature_names"]) == 12
```

- [ ] **Step 2: Run to verify failure** — `.venv/Scripts/python -m pytest tests/test_run_ml.py -q` → FAIL (module missing).

- [ ] **Step 3: Implement `run_ml.py`**

```python
"""End-to-end ML take/skip study: ml_results.json + charts from the real ~167 trades."""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from data.combine import load_combined_trades
from ml.market import load_ndx_daily
from ml.features import build_features
from ml.model import make_model, make_tree
from ml.evaluate import walk_forward, regime_split, random_skip_baseline, economic_summary


def _features():
    return build_features(load_combined_trades(), load_ndx_daily())


def run_ml_analysis(seed: int = 0) -> dict:
    X, y, meta = _features()
    times, pnl = meta["entry_time"], meta["pnl"]
    wf = walk_forward(X, y, times, pnl, lambda: make_model(seed))
    wf_tree = walk_forward(X, y, times, pnl, lambda: make_tree(seed))
    oos = wf.pop("_oos")                       # same universe the model chose from
    wf_tree.pop("_oos")
    rand = random_skip_baseline(oos["pnl"], n_taken=wf["filtered"]["n"], seed=seed)
    return {
        "n_trades_used": int(len(X)), "seed": seed,
        "feature_names": list(X.columns),
        "take_all": economic_summary(list(pnl)),
        "walk_forward_logreg": wf,
        "walk_forward_tree": wf_tree,
        "regime_split": regime_split(X, y, meta["period"], pnl, lambda: make_model(seed)),
        "random_skip_baseline": rand,
    }


def _save_charts(seed: int = 0) -> None:
    os.makedirs("charts", exist_ok=True)
    X, y, meta = _features()
    wf = walk_forward(X, y, meta["entry_time"], meta["pnl"], lambda: make_model(seed))
    oos = wf["_oos"]
    rand = random_skip_baseline(oos["pnl"], n_taken=wf["filtered"]["n"], seed=seed)

    # 1. feature importance (standardized logistic coefficients on the full fit; illustrative)
    model = make_model(seed).fit(np.asarray(X, float), np.asarray(y, int))
    coefs = model.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([X.columns[i] for i in order], [coefs[i] for i in order], color="#2dd4bf")
    ax.set_title("Logistic coefficients (standardized) — do not over-read at N~167")
    fig.tight_layout(); fig.savefig("charts/ml_feature_importance.png", dpi=130); plt.close(fig)

    # 2. HEADLINE (count-controlled): filtered PF vs the same-count random-skip PF null
    def _cap(v): return min(v, 5.0) if np.isfinite(v) else 5.0
    rpf = rand["profit_factor"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["model-filtered", "random-skip\n(same count, same trades)"],
           [_cap(wf["filtered"]["profit_factor"]), rpf["p50"]], color=["#2dd4bf", "#334155"])
    ax.errorbar(1, rpf["p50"], yerr=[[rpf["p50"] - rpf["p5"]], [rpf["p95"] - rpf["p50"]]],
                fmt="none", ecolor="black", capsize=6, label="random-skip 5-95%")
    ax.axhline(_cap(wf["take_all"]["profit_factor"]), color="#f87171", ls="--",
               label=f"take-all PF={wf['take_all']['profit_factor']:.2f}")
    ax.axhline(1.0, color="#999", ls=":", label="break-even")
    ax.set_ylabel("profit factor (out-of-sample, count-controlled)")
    ax.set_title("Does the model's take/skip beat coin-flip skipping of the same count?")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("charts/ml_pf_vs_random.png", dpi=130); plt.close(fig)

    # 3. ROC on pooled out-of-sample predictions
    fpr, tpr, _ = roc_curve(oos["true"], oos["prob"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2dd4bf", lw=2, label=f"AUC={auc(fpr, tpr):.2f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", label="no skill (0.5)")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Walk-forward ROC (pooled out-of-sample)"); ax.legend()
    fig.tight_layout(); fig.savefig("charts/ml_roc.png", dpi=130); plt.close(fig)

    # 4. out-of-sample cumulative P&L: filtered vs take-all
    p = np.array(oos["pnl"]); take = np.array(oos["take"], dtype=bool)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.cumsum(p), color="#334155", lw=2, label="take-all")
    ax.plot(np.cumsum(np.where(take, p, 0.0)), color="#2dd4bf", lw=2, label="model-filtered")
    ax.set_xlabel("out-of-sample trade #"); ax.set_ylabel("cumulative P&L (USD)")
    ax.set_title("Out-of-sample equity: filtered vs take-all"); ax.legend()
    fig.tight_layout(); fig.savefig("charts/ml_equity_curve.png", dpi=130); plt.close(fig)


def _json_safe(o):
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_json_safe(v) for v in o]
    return o


def main() -> None:
    results = run_ml_analysis()
    with open("ml_results.json", "w", encoding="utf-8") as fh:
        json.dump(_json_safe(results), fh, indent=2)   # inf (all-wins PF) -> null for strict JSON
    _save_charts(results["seed"])
    print("Wrote ml_results.json and charts/ml_*.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test, then generate the real artifacts**

Run: `.venv/Scripts/python -m pytest tests/test_run_ml.py -q` → `1 passed`.
Then: `.venv/Scripts/python run_ml.py`
Expected: prints the success line; `ml_results.json` + 4 `charts/ml_*.png` exist. **Read `ml_results.json` and record the honest verdict:** compare `walk_forward_logreg.filtered.profit_factor` vs `.take_all.profit_factor`, and vs `random_skip_baseline.profit_factor.p95` (does the model's PF exceed the 95th percentile of same-count random skipping?). Note `majority_class_accuracy` vs `accuracy_mean`, and scan `per_fold` for any n_taken==0 folds.

- [ ] **Step 5: Commit** (including the generated real artifacts)

```bash
git add run_ml.py tests/test_run_ml.py ml_results.json \
  charts/ml_feature_importance.png charts/ml_pf_vs_random.png charts/ml_roc.png charts/ml_equity_curve.png
git commit -m "feat: ML runner — same-universe PF null, ROC + equity charts, inf-safe json"
```

---

### Task 7: Notebook + writeup + README

**Files:**
- Create: `notebooks/02_take_skip_ml.ipynb`, `WRITEUP_ML.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `run_ml.run_ml_analysis`, `ml_results.json`.

- [ ] **Step 1: Author the notebook** `notebooks/02_take_skip_ml.ipynb`:
  0. **Code (setup):** reroot + regenerate:
  ```python
  import os, sys
  if os.path.basename(os.getcwd()) == "notebooks":
      os.chdir("..")
  sys.path.insert(0, os.getcwd())
  import run_ml
  run_ml.main()
  from run_ml import run_ml_analysis
  from IPython.display import Image
  r = run_ml_analysis()
  ```
  1. **Markdown:** title + question ("can an ML take/skip filter beat taking every trade?") + **meta-labeling** framing + provenance (~167 real trades, both regimes; features from NDX daily; no look-ahead).
  2. **Code:** show `r["n_trades_used"]`, `r["take_all"]`, `r["feature_names"]`.
  3. **Markdown:** the honesty rules — outcome fields excluded; walk-forward only; the null control is same-count random skipping **from the same trades**; a null result is a real finding.
  4. **Code:** show `r["walk_forward_logreg"]` (note `accuracy_mean` vs `majority_class_accuracy`, `precision_mean`, `per_fold`); **embed charts with `Image` (NOT markdown — cwd is repo root):** `Image("charts/ml_pf_vs_random.png")`, `Image("charts/ml_roc.png")`, `Image("charts/ml_feature_importance.png")`.
  5. **Markdown + Code:** the primary verdict — filtered PF vs take-all PF vs `r["random_skip_baseline"]["profit_factor"]` (p5/p50/p95). Embed `Image("charts/ml_equity_curve.png")`.
  6. **Markdown + Code:** the regime split `r["regime_split"]` — **`train_out_test_in` is the realistic forward test; `train_in_test_out` is anti-causal (trains on the future) and is only a symmetry probe.**
  7. **Markdown:** honest verdict + limitations (N≈167; daily not intraday; conservative prior-close-only regime info; single 0.5 threshold; ordinal calendar features — don't over-read their coefficients; and the deeper point — if the edge is *being in the right regime* and regime isn't predictable at entry, no filter can manufacture one).

- [ ] **Step 2: Verify the notebook executes clean** — `.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/02_take_skip_ml.ipynb` → completes with no cell errors.

- [ ] **Step 3: Write `WRITEUP_ML.md`** — *"Can ML improve this strategy? What the data actually says."* Source every number from `ml_results.json`. **Honesty rules (non-negotiable):**
  - **Lead with the primary verdict on PROFIT FACTOR (not raw total P&L):** does the model-filtered PF beat take-all PF AND exceed the 95th percentile of the same-count random-skip PF null? If it doesn't clearly beat both, say so plainly — that is the finding.
  - Frame as **meta-labeling** (strategy picks direction, ML picks take/skip).
  - Report `accuracy_mean` **against `majority_class_accuracy`** (the no-skill anchor), and ROC-AUC against 0.5. Never present raw accuracy as skill.
  - **Regime split:** `train_out_test_in` is the realistic forward-generalization test; explicitly label `train_in_test_out` as **anti-causal (train-on-future)** — a symmetry probe, not a deployable result.
  - Use `per_fold` to **distinguish "skipped everything" (n_taken=0 → PF reads 0.0) from "took losers" (genuinely low PF).**
  - Show which features carried weight but **do not over-interpret coefficients at N≈167** (calendar features are ordinal).
  - **Limitations:** N≈167; daily features; conservative prior-close-only info; single threshold; and the regime-luck point above. Reference all four charts.

- [ ] **Step 4: Update `README.md`** — add an "ML take/skip filter (meta-labeling)" section beneath the Monte Carlo one: one-paragraph summary, the honest headline verdict, how to reproduce (`python run_ml.py`), and embed `charts/ml_pf_vs_random.png` (the count-controlled headline).

- [ ] **Step 5: Full regression + commit**

Run: `.venv/Scripts/python -m pytest -q` → all pass (MC suite + new ML tests).
```bash
git add notebooks/02_take_skip_ml.ipynb WRITEUP_ML.md README.md
git commit -m "docs: ML take/skip notebook, writeup, and README with the honest PF verdict"
```

---

## Notes for the implementer

- **Windows shell:** `.venv/Scripts/python` / `.venv/Scripts/jupyter`; shell snippets in Git Bash. Repo `C:\Users\Alex\Projects\Trading-Strategy-Monte-Carlo-Simulation`; branch `feat/ml-filter`; never commit `.venv/` or `.superpowers/`.
- **Reproducibility:** `data/ndx_daily.csv` is committed, so tests/reruns need no network — only Task 2's one-time fetch (and the notebook's `run_ml.main()`) touch yfinance.
- **The honesty gate is non-negotiable:** if the model's filtered profit factor does not beat take-all AND clear the random-skip 95th percentile, the writeup reports exactly that. Do not tune the threshold or features to manufacture a positive result.
- **Follow-up (out of scope):** the Kaggle/Python strategy-reimplementation for a much larger sample remains a separate stretch project.

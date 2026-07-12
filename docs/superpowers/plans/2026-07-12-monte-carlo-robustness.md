# Monte Carlo Robustness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the IFVG+CISD FYP strategy's single realised track record (72 trades, +$28,400) into honest distributions of profit factor, max drawdown, return, and drawdown-risk via Monte Carlo, with a reproducible repo, results file, charts, and a "what the data actually says" writeup.

**Architecture:** A small Python package. A validating loader turns the committed TradingView export into a list of `Trade` records. Pure metric functions score any P&L sequence. Three Monte Carlo engines (bootstrap resample, order reshuffle, drawdown-risk) build distributions from the real per-trade P&L. A CLI runner writes `results.json` + charts; a notebook and `WRITEUP.md` tell the story. Everything is seeded and regenerable with one command.

**Tech Stack:** Python 3.11+, numpy, pydantic v2, matplotlib, pytest, jupyter/nbconvert. (pandas/scipy deferred to the ML follow-up plan.)

**Scope:** Monte Carlo only. The ML take/skip filter (spec §"ML Take/Skip Module") is a **separate follow-up plan** — it depends on generating a larger per-trade dataset from the `aleksander-backtest-engine` repo (which currently emits aggregates only). This plan is complete and shippable without it.

## Global Constraints

- Python **3.11+**. All deps pinned in `requirements.txt`.
- **Reproducible:** every stochastic function takes an explicit `seed` (default `0`); `numpy` RNG via `np.random.default_rng(seed)`. No bare `random`/global seeds.
- **Real data only in outputs.** The committed real file is `data/NQ1_optimised.csv` (72 trades, cumulative P&L = $28,400). The synthetic fixture `data/fixtures/tiny_trades.csv` is for deterministic unit tests ONLY and must never source a chart or a writeup claim.
- **Honest reporting.** N=72 → wide CIs, stated as a finding. Bootstrap assumes i.i.d. trades; the serial-correlation caveat is documented. No `pnl_r` is available (no per-trade stop in the export), so MC uses `pnl` (USD) and drawdown-risk uses an explicit account-size + fixed-$ model.
- **Metric conventions (used by every task):** `win_rate` returns a fraction in `[0,1]`. `profit_factor` = gross profit / gross loss (`math.inf` if no losing trades). `max_drawdown` returns a **non-negative USD magnitude** (peak-to-trough of the cumulative equity). `pnl > 0` counts as a win; `pnl == 0` is not a win.
- Validation targets from the FYP aggregates: win_rate ≈ `0.5694`, profit_factor ≈ `1.703`, sum(pnl) = `28400`.

---

### Task 1: Project scaffold + toolchain

**Files:**
- Create: `requirements.txt`, `.gitignore`, `README.md`, `pytest.ini`
- Create: `data/__init__.py`, `mc/__init__.py`, `tests/__init__.py`, `tests/test_smoke.py`

**Interfaces:**
- Produces: an importable package layout and a green `pytest` run.

- [ ] **Step 1: Write `requirements.txt`**

```
numpy==2.1.3
pydantic==2.9.2
matplotlib==3.9.2
pytest==8.3.3
jupyter==1.1.1
nbconvert==7.16.4
```
(pandas/scipy are intentionally omitted — the MC pipeline uses only numpy + the stdlib `csv` module. They belong to the deferred ML follow-up plan.)

- [ ] **Step 2: Write `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
.ipynb_checkpoints/
.venv/
venv/
data/raw/
```

- [ ] **Step 3: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
pythonpath = .
```
(`pythonpath = .` puts the repo root on `sys.path` so tests can `import data.schema`, `mc.*`, `run` — without it every test errors at import. Requires pytest ≥ 7.)

- [ ] **Step 4: Create empty package files** `data/__init__.py`, `mc/__init__.py`, `tests/__init__.py` (all empty), and `README.md` with a one-line title `# Trading Strategy Monte Carlo Simulation`.

- [ ] **Step 5: Write the smoke test** `tests/test_smoke.py`

```python
def test_smoke():
    assert True
```

- [ ] **Step 6: Create and activate a venv, install deps, run the smoke test**

Run:
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
```
Expected: `1 passed`. (On this Windows box use `.venv/Scripts/python`; the venv itself is git-ignored.)

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .gitignore README.md pytest.ini data/__init__.py mc/__init__.py tests/__init__.py tests/test_smoke.py
git commit -m "chore: scaffold monte-carlo repo + toolchain"
```

---

### Task 2: Metric functions (`mc/metrics.py`)

Pure functions over a sequence of per-trade P&L. Everything downstream scores sequences through these.

**Files:**
- Create: `mc/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `equity_curve(pnls: Sequence[float], start: float = 0.0) -> list[float]` — cumulative sum offset by `start`, length `len(pnls)`.
  - `total_pnl(pnls: Sequence[float]) -> float`
  - `win_rate(pnls: Sequence[float]) -> float` — fraction with `pnl > 0`, in `[0,1]`; `0.0` for empty.
  - `profit_factor(pnls: Sequence[float]) -> float` — gross profit / gross loss; `math.inf` if gross loss is 0 and gross profit > 0; `0.0` if both 0.
  - `max_drawdown(pnls: Sequence[float]) -> float` — non-negative USD magnitude of the largest peak-to-trough drop in `equity_curve(pnls, start=0)`; `0.0` for a never-declining curve.
  - `longest_losing_streak(pnls: Sequence[float]) -> int` — longest run of consecutive `pnl < 0`.

- [ ] **Step 1: Write the failing tests** `tests/test_metrics.py`

```python
import math
from mc.metrics import (
    equity_curve, total_pnl, win_rate, profit_factor,
    max_drawdown, longest_losing_streak,
)

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]   # cum: 100,50,0,200,175

def test_equity_curve():
    assert equity_curve(PNLS) == [100.0, 50.0, 0.0, 200.0, 175.0]

def test_total_pnl():
    assert total_pnl(PNLS) == 175.0

def test_win_rate():
    assert win_rate(PNLS) == 2 / 5  # 100 and 200 are wins

def test_profit_factor():
    # gross profit 300, gross loss 125 -> 2.4
    assert profit_factor(PNLS) == 300.0 / 125.0

def test_profit_factor_no_losses_is_inf():
    assert profit_factor([1.0, 2.0]) == math.inf

def test_max_drawdown():
    # peak 100 -> trough 0 = 100; also peak 200 -> 175 = 25; max is 100
    assert max_drawdown(PNLS) == 100.0

def test_max_drawdown_monotonic_up_is_zero():
    assert max_drawdown([10.0, 20.0, 30.0]) == 0.0

def test_longest_losing_streak():
    assert longest_losing_streak(PNLS) == 2
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_metrics.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'mc.metrics'`.

- [ ] **Step 3: Implement `mc/metrics.py`**

```python
"""Pure scoring functions over a sequence of per-trade P&L (USD)."""
from __future__ import annotations
import math
from typing import Sequence


def equity_curve(pnls: Sequence[float], start: float = 0.0) -> list[float]:
    out, running = [], start
    for p in pnls:
        running += p
        out.append(running)
    return out


def total_pnl(pnls: Sequence[float]) -> float:
    return float(sum(pnls))


def win_rate(pnls: Sequence[float]) -> float:
    if not pnls:
        return 0.0
    return sum(1 for p in pnls if p > 0) / len(pnls)


def profit_factor(pnls: Sequence[float]) -> float:
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = -sum(p for p in pnls if p < 0)
    if gross_loss == 0:
        return math.inf if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def max_drawdown(pnls: Sequence[float]) -> float:
    # Largest peak-to-trough drop in cumulative equity, measured from starting capital
    # (implicit peak at 0.0). Non-negative USD magnitude; 0.0 if never below a prior peak.
    peak, worst = 0.0, 0.0
    running = 0.0
    for p in pnls:
        running += p
        peak = max(peak, running)
        worst = max(worst, peak - running)
    return worst


def longest_losing_streak(pnls: Sequence[float]) -> int:
    best = cur = 0
    for p in pnls:
        cur = cur + 1 if p < 0 else 0
        best = max(best, cur)
    return best
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/Scripts/python -m pytest tests/test_metrics.py -q`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

```bash
git add mc/metrics.py tests/test_metrics.py
git commit -m "feat: pure MC metric functions with hand-verified tests"
```

---

### Task 3: Canonical schema + TradingView adapter + real data

Ingest the committed TradingView export into validated `Trade` records, pairing its two-rows-per-trade format.

**Files:**
- Create: `data/schema.py`
- Create: `data/NQ1_optimised.csv` (the real 72-trade export, committed)
- Create: `data/fixtures/tiny_trades.csv` (deterministic test fixture)
- Test: `tests/test_schema.py`

**Interfaces:**
- Consumes: `mc.metrics` (for the validation test).
- Produces:
  - `class Trade(BaseModel)` with fields: `trade_id:int`, `entry_time:datetime`, `exit_time:datetime`, `direction:Literal['long','short']`, `entry_price:float`, `exit_price:float`, `pnl:float`, `return_pct:float|None`, `mfe:float|None`, `mae:float|None`, `signal:str|None`.
  - `from_tradingview_csv(path: str) -> list[Trade]` — pairs the Entry/Exit rows by `Trade #`, ordered by `trade_id` ascending. `pnls(trades) -> list[float]` helper returning `[t.pnl for t in trades]`.

- [ ] **Step 1: Fetch the real data file** (already public in your `fyp-trading-strategy` repo)

Run:
```bash
mkdir -p data/fixtures
gh api -H "Accept: application/vnd.github.raw" \
  "repos/aleks-drozy/fyp-trading-strategy/contents/backtests/NQ1_optimised.csv" \
  > data/NQ1_optimised.csv
head -3 data/NQ1_optimised.csv && wc -l data/NQ1_optimised.csv
```
Expected: header + rows; `145` lines total (header + 72 trades × 2 rows).

- [ ] **Step 2: Create the test fixture** `data/fixtures/tiny_trades.csv` (3 trades, TradingView 2-row shape; Exit row then Entry row per trade, matching the real file's ordering)

```csv
Trade #,Type,Date and time,Signal,Price USD,Position size (qty),Position size (value),Net P&L USD,Net P&L %,Favorable excursion USD,Favorable excursion %,Adverse excursion USD,Adverse excursion %,Cumulative P&L USD,Cumulative P&L %
1,Exit long,2025-01-02 10:00,Long Exit,100.5,1,100,50,0.5,60,0.6,-10,-0.1,50,0.5
1,Entry long,2025-01-02 09:00,Long,100.0,1,100,50,0.5,60,0.6,-10,-0.1,50,0.5
2,Exit short,2025-01-03 10:00,Short Exit,99.0,1,100,-20,-0.2,5,0.05,-25,-0.25,30,0.3
2,Entry short,2025-01-03 09:00,Short,98.8,1,100,-20,-0.2,5,0.05,-25,-0.25,30,0.3
3,Exit long,2025-01-04 10:00,Long Exit,110.0,1,100,100,1.0,120,1.2,-5,-0.05,130,1.3
3,Entry long,2025-01-04 09:00,Long,109.0,1,100,100,1.0,120,1.2,-5,-0.05,130,1.3
```

- [ ] **Step 3: Write the failing tests** `tests/test_schema.py`

```python
import math
import pytest
from data.schema import from_tradingview_csv, pnls
from mc.metrics import win_rate, profit_factor, total_pnl

def test_fixture_pairs_three_trades():
    trades = from_tradingview_csv("data/fixtures/tiny_trades.csv")
    assert len(trades) == 3
    t1 = trades[0]
    assert t1.trade_id == 1
    assert t1.direction == "long"
    assert t1.entry_price == 100.0 and t1.exit_price == 100.5
    assert t1.pnl == 50.0
    assert t1.mfe == 60.0 and t1.mae == -10.0
    # entry_time is the Entry row's timestamp, exit_time the Exit row's
    assert t1.entry_time.hour == 9 and t1.exit_time.hour == 10

def test_fixture_pnls_order():
    assert pnls(from_tradingview_csv("data/fixtures/tiny_trades.csv")) == [50.0, -20.0, 100.0]

def test_real_file_reconciles_to_fyp_aggregates():
    trades = from_tradingview_csv("data/NQ1_optimised.csv")
    p = pnls(trades)
    assert len(trades) == 72
    assert round(total_pnl(p)) == 28400
    assert math.isclose(win_rate(p), 0.5694, abs_tol=0.005)
    assert math.isclose(profit_factor(p), 1.703, abs_tol=0.01)


def test_missing_column_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Trade #,Type,Date and time\n1,Entry long,2025-01-01 09:00\n")
    with pytest.raises(ValueError, match="missing required column"):
        from_tradingview_csv(str(bad))


def test_unpaired_trade_raises_clear_error(tmp_path):
    header = ("Trade #,Type,Date and time,Signal,Price USD,Position size (qty),"
              "Position size (value),Net P&L USD,Net P&L %,Favorable excursion USD,"
              "Favorable excursion %,Adverse excursion USD,Adverse excursion %,"
              "Cumulative P&L USD,Cumulative P&L %\n")
    bad = tmp_path / "unpaired.csv"
    bad.write_text(header + "1,Entry long,2025-01-01 09:00,Long,100,1,100,50,0.5,60,0.6,-10,-0.1,50,0.5\n")
    with pytest.raises(ValueError, match="unpaired"):
        from_tradingview_csv(str(bad))
```

- [ ] **Step 4: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_schema.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'data.schema'`.

- [ ] **Step 5: Implement `data/schema.py`**

```python
"""Canonical per-trade schema + TradingView 'List of Trades' adapter."""
from __future__ import annotations
import csv
from datetime import datetime
from typing import Literal, Sequence
from pydantic import BaseModel, model_validator


class Trade(BaseModel):
    trade_id: int
    entry_time: datetime
    exit_time: datetime
    direction: Literal["long", "short"]
    entry_price: float
    exit_price: float
    pnl: float
    return_pct: float | None = None
    mfe: float | None = None
    mae: float | None = None
    signal: str | None = None

    @model_validator(mode="after")
    def _exit_after_entry(self) -> "Trade":
        if self.exit_time < self.entry_time:
            raise ValueError(f"trade {self.trade_id}: exit precedes entry")
        return self


def _f(row: dict, key: str) -> float:
    return float(row[key])


def from_tradingview_csv(path: str) -> list[Trade]:
    """Pair the Entry/Exit rows (two per trade, sharing 'Trade #') into Trade records."""
    required = {"Trade #", "Type", "Date and time", "Price USD", "Net P&L USD",
                "Net P&L %", "Favorable excursion USD", "Adverse excursion USD"}
    entries: dict[int, dict] = {}
    exits: dict[int, dict] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing required column(s): {sorted(missing)}")
        for row in reader:
            tid = int(row["Trade #"])
            (entries if row["Type"].startswith("Entry") else exits)[tid] = row

    if entries.keys() != exits.keys():
        raise ValueError(f"{path}: unpaired Trade #(s): {sorted(set(entries) ^ set(exits))}")
    trades: list[Trade] = []
    for tid in sorted(entries):
        e, x = entries[tid], exits[tid]
        direction = "long" if "long" in e["Type"].lower() else "short"
        trades.append(Trade(
            trade_id=tid,
            entry_time=datetime.fromisoformat(e["Date and time"]),
            exit_time=datetime.fromisoformat(x["Date and time"]),
            direction=direction,
            entry_price=_f(e, "Price USD"),
            exit_price=_f(x, "Price USD"),
            pnl=_f(x, "Net P&L USD"),
            return_pct=_f(x, "Net P&L %"),
            mfe=_f(x, "Favorable excursion USD"),
            mae=_f(x, "Adverse excursion USD"),
            signal=e.get("Signal"),
        ))
    return trades


def pnls(trades: Sequence[Trade]) -> list[float]:
    return [t.pnl for t in trades]
```

- [ ] **Step 6: Run to verify pass**

Run: `.venv/Scripts/python -m pytest tests/test_schema.py -q`
Expected: `3 passed`. If `test_real_file_reconciles...` fails, the adapter mis-paired rows — inspect a few rows of `data/NQ1_optimised.csv` and fix column mapping before proceeding.

- [ ] **Step 7: Commit**

```bash
git add data/schema.py data/NQ1_optimised.csv data/fixtures/tiny_trades.csv tests/test_schema.py
git commit -m "feat: canonical Trade schema + TradingView adapter; real 72-trade data reconciles to FYP aggregates"
```

---

### Task 4: Bootstrap resampling (`mc/bootstrap.py`)

Resample trades *with replacement* to build distributions of outcome metrics — "how good/bad could this edge look by chance?"

**Files:**
- Create: `mc/bootstrap.py`
- Test: `tests/test_bootstrap.py`

**Interfaces:**
- Consumes: `mc.metrics`.
- Produces:
  - `bootstrap(pnls: Sequence[float], n_sims: int = 10000, horizon: int | None = None, seed: int = 0) -> dict[str, np.ndarray]` — keys `total_pnl`, `profit_factor`, `max_drawdown`, `win_rate`, each a length-`n_sims` array. `horizon` defaults to `len(pnls)`.
  - `summarize(values: np.ndarray) -> dict[str, float]` — keys `mean`, `p5`, `p50`, `p95`.

- [ ] **Step 1: Write the failing tests** `tests/test_bootstrap.py`

```python
import numpy as np
from mc.bootstrap import bootstrap, summarize
from data.schema import from_tradingview_csv, pnls as to_pnls
from mc.metrics import win_rate, profit_factor

REAL = to_pnls(from_tradingview_csv("data/NQ1_optimised.csv"))

def test_shapes_and_determinism():
    a = bootstrap(REAL, n_sims=2000, seed=0)
    b = bootstrap(REAL, n_sims=2000, seed=0)
    assert set(a) == {"total_pnl", "profit_factor", "max_drawdown", "win_rate"}
    assert a["total_pnl"].shape == (2000,)
    assert np.allclose(a["total_pnl"], b["total_pnl"])  # seeded determinism

def test_bootstrap_recovers_observed_aggregates():
    a = bootstrap(REAL, n_sims=5000, seed=0)
    # mean bootstrap win-rate/PF should sit near the observed values
    assert abs(a["win_rate"].mean() - win_rate(REAL)) < 0.02
    assert abs(np.median(a["profit_factor"]) - profit_factor(REAL)) < 0.15

def test_summarize_keys_ordered():
    s = summarize(np.arange(101.0))  # 0..100
    assert s["p5"] == 5.0 and s["p50"] == 50.0 and s["p95"] == 95.0
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_bootstrap.py -q`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `mc/bootstrap.py`**

```python
"""Bootstrap (resample-with-replacement) distributions of outcome metrics."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import total_pnl, profit_factor, max_drawdown, win_rate


def bootstrap(pnls: Sequence[float], n_sims: int = 10000,
              horizon: int | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    arr = np.asarray(pnls, dtype=float)
    h = horizon or len(arr)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_sims) for k in ("total_pnl", "profit_factor", "max_drawdown", "win_rate")}
    for i in range(n_sims):
        sample = rng.choice(arr, size=h, replace=True)
        out["total_pnl"][i] = total_pnl(sample)
        out["profit_factor"][i] = profit_factor(sample)
        out["max_drawdown"][i] = max_drawdown(sample)
        out["win_rate"][i] = win_rate(sample)
    return out


def summarize(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    return {
        "mean": float(finite.mean()),
        "p5": float(np.percentile(finite, 5)),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
    }
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/Scripts/python -m pytest tests/test_bootstrap.py -q`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add mc/bootstrap.py tests/test_bootstrap.py
git commit -m "feat: bootstrap resampling distributions (seeded, recovers observed aggregates)"
```

---

### Task 5: Order reshuffle (`mc/reshuffle.py`)

Keep the exact 72 trades, permute only their *order* — isolates path-dependent risk. (Bootstrap varies the multiset; reshuffle fixes it.)

**Files:**
- Create: `mc/reshuffle.py`
- Test: `tests/test_reshuffle.py`

**Interfaces:**
- Consumes: `mc.metrics`.
- Produces: `reshuffle(pnls: Sequence[float], n_sims: int = 10000, seed: int = 0) -> dict[str, np.ndarray]` — keys `max_drawdown`, `longest_losing_streak`, each length `n_sims`.

- [ ] **Step 1: Write the failing tests** `tests/test_reshuffle.py`

```python
import numpy as np
from mc.reshuffle import reshuffle

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]

def test_keys_and_shape():
    r = reshuffle(PNLS, n_sims=500, seed=0)
    assert set(r) == {"max_drawdown", "longest_losing_streak"}
    assert r["max_drawdown"].shape == (500,)

def test_max_drawdown_bounded_by_total_losses():
    # the worst ordering can't draw down more than the sum of all losing trades
    r = reshuffle(PNLS, n_sims=500, seed=1)
    assert r["max_drawdown"].max() <= 125.0 + 1e-9  # 50+50+25 all-losses-first

def test_permutation_preserves_final_equity():
    # permutation never changes the multiset, so final equity is the fixed total
    from mc.metrics import equity_curve
    rng = np.random.default_rng(3)
    for _ in range(20):
        assert equity_curve(rng.permutation(PNLS))[-1] == sum(PNLS)

def test_determinism():
    a = reshuffle(PNLS, n_sims=300, seed=7)
    b = reshuffle(PNLS, n_sims=300, seed=7)
    assert np.allclose(a["max_drawdown"], b["max_drawdown"])
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_reshuffle.py -q`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `mc/reshuffle.py`**

```python
"""Order-permutation distributions of path-dependent risk metrics."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import max_drawdown, longest_losing_streak


def reshuffle(pnls: Sequence[float], n_sims: int = 10000, seed: int = 0) -> dict[str, np.ndarray]:
    arr = np.asarray(pnls, dtype=float)
    rng = np.random.default_rng(seed)
    dd = np.empty(n_sims)
    streak = np.empty(n_sims)
    for i in range(n_sims):
        perm = rng.permutation(arr)
        dd[i] = max_drawdown(perm)
        streak[i] = longest_losing_streak(perm)
    return {"max_drawdown": dd, "longest_losing_streak": streak}
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/Scripts/python -m pytest tests/test_reshuffle.py -q`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add mc/reshuffle.py tests/test_reshuffle.py
git commit -m "feat: order-reshuffle distributions for path-dependent drawdown risk"
```

---

### Task 6: Drawdown-risk / probability of ruin (`mc/ruin.py`)

Given a starting account and the real per-trade $ P&L, what fraction of resampled paths breach a critical drawdown? (We lack per-trade stops, so this is an honest $-based account model, not an R-multiple ruin model — documented as such.)

**Files:**
- Create: `mc/ruin.py`
- Test: `tests/test_ruin.py`

**Interfaces:**
- Consumes: `mc.metrics.max_drawdown`.
- Produces: `drawdown_breach_probability(pnls: Sequence[float], start_capital: float, threshold_pct: float, n_sims: int = 10000, horizon: int | None = None, seed: int = 0) -> float` — fraction of bootstrapped paths whose peak-to-trough equity drop (from `start_capital`) reaches `threshold_pct` of `start_capital`.

- [ ] **Step 1: Write the failing tests** `tests/test_ruin.py`

```python
from mc.ruin import drawdown_breach_probability

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]

def test_probability_in_unit_interval():
    p = drawdown_breach_probability(PNLS, start_capital=1000, threshold_pct=0.10,
                                    n_sims=2000, seed=0)
    assert 0.0 <= p <= 1.0

def test_smaller_account_is_riskier():
    # same $ swings against a smaller account breach a fixed % more often
    small = drawdown_breach_probability(PNLS, 300, 0.10, n_sims=3000, seed=0)
    big = drawdown_breach_probability(PNLS, 5000, 0.10, n_sims=3000, seed=0)
    assert small >= big

def test_impossible_threshold_is_zero():
    # a threshold larger than the worst conceivable loss can never breach
    p = drawdown_breach_probability(PNLS, start_capital=1_000_000, threshold_pct=0.99,
                                    n_sims=1000, seed=0)
    assert p == 0.0

def test_breachable_config_is_positive():
    # tiny account (limit = 100 * 0.10 = 10) breaches on nearly every resample —
    # this distinguishes a real engine from a constant-0.0 stub that would pass the tests above
    p = drawdown_breach_probability(PNLS, start_capital=100, threshold_pct=0.10,
                                    n_sims=3000, seed=0)
    assert p > 0.9
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_ruin.py -q`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `mc/ruin.py`**

```python
"""Probability of breaching a critical drawdown, on a fixed-$ account model."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import max_drawdown


def drawdown_breach_probability(pnls: Sequence[float], start_capital: float,
                                threshold_pct: float, n_sims: int = 10000,
                                horizon: int | None = None, seed: int = 0) -> float:
    arr = np.asarray(pnls, dtype=float)
    h = horizon or len(arr)
    limit = start_capital * threshold_pct
    rng = np.random.default_rng(seed)
    breaches = 0
    for _ in range(n_sims):
        sample = rng.choice(arr, size=h, replace=True)
        if max_drawdown(sample) >= limit:
            breaches += 1
    return breaches / n_sims
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/Scripts/python -m pytest tests/test_ruin.py -q`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add mc/ruin.py tests/test_ruin.py
git commit -m "feat: drawdown-breach probability on an explicit fixed-$ account model"
```

---

### Task 7: CLI runner — `results.json` + charts (`run.py`)

Load the real data, compute observed metrics, run all three engines, write `results.json` and chart PNGs.

**Files:**
- Create: `run.py`
- Create: `charts/` (output dir; created at runtime)
- Test: `tests/test_run.py`

**Interfaces:**
- Consumes: `data.schema`, `mc.metrics`, `mc.bootstrap`, `mc.reshuffle`, `mc.ruin`.
- Produces:
  - `run_analysis(csv_path: str = "data/NQ1_optimised.csv", n_sims: int = 10000, seed: int = 0) -> dict` — the results dict (also the JSON content).
  - `main() -> None` — writes `results.json` + charts; invoked under `if __name__ == "__main__"`.

- [ ] **Step 1: Write the failing test** `tests/test_run.py`

```python
from run import run_analysis

def test_results_structure_and_observed():
    r = run_analysis(n_sims=1000, seed=0)
    assert r["n_trades"] == 72
    assert round(r["observed"]["total_pnl"]) == 28400
    for section in ("bootstrap", "reshuffle", "break_even", "ruin_sweep", "position_basis"):
        assert section in r
    # bootstrap section carries summarized distributions
    assert set(r["bootstrap"]["profit_factor"]) >= {"mean", "p5", "p50", "p95"}
    # honest edge summary present and in range (edge test is PF>1 / total>0, not win_rate>0.5)
    assert 0.0 <= r["break_even"]["p_profit_factor_le_1"] <= 1.0
    # ruin is a sweep (3 capitals x 2 thresholds), each row self-describing
    assert len(r["ruin_sweep"]) == 6
    assert {"start_capital", "threshold_pct", "breach_probability"} <= set(r["ruin_sweep"][0])
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/Scripts/python -m pytest tests/test_run.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'run'`.

- [ ] **Step 3: Implement `run.py`**

```python
"""End-to-end Monte Carlo run: results.json + charts from the real FYP trades."""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.schema import from_tradingview_csv, pnls as to_pnls
from mc.metrics import total_pnl, profit_factor, max_drawdown, win_rate, equity_curve
from mc.bootstrap import bootstrap, summarize
from mc.reshuffle import reshuffle
from mc.ruin import drawdown_breach_probability

# Drawdown-risk is conditional on account size + fixed 1-contract sizing, so we SWEEP a grid
# rather than report a single point (one figure is an artifact of the chosen account size).
CAPITAL_SWEEP = [25_000.0, 50_000.0, 100_000.0]
THRESHOLD_SWEEP = [0.10, 0.20]
POSITION_BASIS = {
    "contracts": 1,
    "instrument": "NQ futures",
    "approx_notional_usd": 430_000,
    "note": ("per-trade P&L is fixed-$ for 1 contract; breach probability is conditional on account "
             "size and this sizing (a $100k account against ~$430k notional is heavily leveraged)."),
}


def _break_even(boot: dict) -> dict:
    """Honest 'is there an edge' summary: fraction of resampled 72-trade runs at/below break-even.
    The bootstrap measures the SPREAD of a 72-trade run, not significance vs a no-edge null."""
    return {
        "p_profit_factor_le_1": float(np.mean(boot["profit_factor"] <= 1.0)),
        "p_total_pnl_le_0": float(np.mean(boot["total_pnl"] <= 0.0)),
    }


def run_analysis(csv_path: str = "data/NQ1_optimised.csv",
                 n_sims: int = 10000, seed: int = 0) -> dict:
    p = to_pnls(from_tradingview_csv(csv_path))
    boot = bootstrap(p, n_sims=n_sims, seed=seed)
    resh = reshuffle(p, n_sims=n_sims, seed=seed)
    ruin_sweep = [
        {"start_capital": cap, "threshold_pct": thr,
         "breach_probability": drawdown_breach_probability(p, cap, thr, n_sims=n_sims, seed=seed)}
        for cap in CAPITAL_SWEEP for thr in THRESHOLD_SWEEP
    ]
    return {
        "n_trades": len(p),
        "n_sims": n_sims,
        "seed": seed,
        "observed": {
            "total_pnl": total_pnl(p),
            "profit_factor": profit_factor(p),
            "max_drawdown": max_drawdown(p),
            "win_rate": win_rate(p),
        },
        "bootstrap": {k: summarize(v) for k, v in boot.items()},
        "break_even": _break_even(boot),
        "reshuffle": {k: summarize(v) for k, v in resh.items()},
        "ruin_sweep": ruin_sweep,
        "position_basis": POSITION_BASIS,
    }


def _save_charts(csv_path: str, n_sims: int, seed: int) -> None:
    os.makedirs("charts", exist_ok=True)
    p = to_pnls(from_tradingview_csv(csv_path))
    boot = bootstrap(p, n_sims=n_sims, seed=seed)
    resh = reshuffle(p, n_sims=n_sims, seed=seed)

    def _hist(values, title, fname, observed=None):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values[np.isfinite(values)], bins=50, color="#2dd4bf", alpha=0.85)
        if observed is not None:
            ax.axvline(observed, color="#f87171", lw=2, label=f"observed = {observed:,.2f}")
            ax.legend()
        ax.set_title(title)
        fig.tight_layout(); fig.savefig(f"charts/{fname}", dpi=130); plt.close(fig)

    _hist(boot["profit_factor"], "Bootstrap profit factor (n=%d)" % n_sims,
          "bootstrap_profit_factor.png", observed=profit_factor(p))
    _hist(boot["total_pnl"], "Bootstrap total P&L", "bootstrap_total_pnl.png",
          observed=total_pnl(p))
    _hist(resh["max_drawdown"], "Max drawdown across trade orderings",
          "reshuffle_max_drawdown.png", observed=max_drawdown(p))

    # equity fan: observed curve vs a few reshuffled paths
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(seed)
    for _ in range(40):
        ax.plot(equity_curve(rng.permutation(p)), color="#334155", alpha=0.25, lw=0.8)
    ax.plot(equity_curve(p), color="#2dd4bf", lw=2.2, label="observed order")
    ax.set_title("Equity curve — observed vs reshuffled orderings")
    ax.legend(); fig.tight_layout(); fig.savefig("charts/equity_fan.png", dpi=130); plt.close(fig)

    # ruin sweep: breach probability vs account size, one line per drawdown threshold
    fig, ax = plt.subplots(figsize=(7, 4))
    for thr in THRESHOLD_SWEEP:
        ys = [drawdown_breach_probability(p, cap, thr, n_sims=n_sims, seed=seed) for cap in CAPITAL_SWEEP]
        ax.plot(CAPITAL_SWEEP, ys, marker="o", label=f"{int(thr * 100)}% drawdown")
    ax.set_xlabel("account size (USD)"); ax.set_ylabel("breach probability")
    ax.set_title("Drawdown-breach probability by account size (1 NQ contract)")
    ax.legend(); fig.tight_layout(); fig.savefig("charts/ruin_sweep.png", dpi=130); plt.close(fig)


def main() -> None:
    results = run_analysis()
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    _save_charts("data/NQ1_optimised.csv", n_sims=results["n_sims"], seed=results["seed"])
    print("Wrote results.json and charts/*.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test, then generate the real artifacts**

Run: `.venv/Scripts/python -m pytest tests/test_run.py -q`
Expected: `1 passed`.
Then: `.venv/Scripts/python run.py`
Expected: prints `Wrote results.json and charts/*.png`; `results.json` plus 5 PNGs exist in `charts/` (`bootstrap_profit_factor`, `bootstrap_total_pnl`, `reshuffle_max_drawdown`, `equity_fan`, `ruin_sweep`).

- [ ] **Step 5: Commit** (including the generated real artifacts)

```bash
git add run.py tests/test_run.py results.json charts/
git commit -m "feat: MC runner writes results.json + charts from the real 72 trades"
```

---

### Task 8: Notebook + writeup (`notebooks/01_monte_carlo.ipynb`, `WRITEUP.md`)

The narrative layer. The notebook imports the package and renders the story inline; `WRITEUP.md` is the standalone summary that will feed the portfolio case study.

**Files:**
- Create: `notebooks/01_monte_carlo.ipynb`
- Create: `WRITEUP.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `run.run_analysis`, `data.schema`, `mc.*`.

- [ ] **Step 1: Author the notebook** `notebooks/01_monte_carlo.ipynb` with these cells (create via `jupyter` or write the ipynb JSON; keep code minimal — it calls the package):
  0. **Code (setup):** reroot to the repo so imports + relative paths work under `nbconvert` (whose cwd is `notebooks/`), and (re)generate results + charts so the notebook is self-contained:
  ```python
  import os, sys
  if os.path.basename(os.getcwd()) == "notebooks":
      os.chdir("..")
  sys.path.insert(0, os.getcwd())
  import run
  run.main()                    # writes results.json + charts/*.png
  from run import run_analysis
  r = run_analysis()
  ```
  1. **Markdown:** title + the question ("how robust is the +$28.4K?") + data provenance (real `NQ1_optimised.csv`, 72 trades).
  2. **Code:** show `r["observed"]` (PF 1.703, +$28,400).
  3. **Markdown:** bootstrap explanation. **Be precise:** resampling the observed trades measures the *spread* of a 72-trade run, NOT significance vs a no-edge null. The finding is the CI width + the fraction at/below break-even — NOT "where the observed value sits in its own bootstrap" (that is ~50th percentile by construction).
  4. **Code:** show `r["bootstrap"]` and `r["break_even"]`; embed `charts/bootstrap_profit_factor.png`, `charts/bootstrap_total_pnl.png`.
  5. **Markdown:** reshuffle explanation (same trades, different order → path risk); note it is distinct from the bootstrap drawdown.
  6. **Code:** show `r["reshuffle"]`; embed `charts/reshuffle_max_drawdown.png`, `charts/equity_fan.png`.
  7. **Markdown + Code:** drawdown-risk as a SWEEP — show `r["ruin_sweep"]` and `r["position_basis"]`; embed `charts/ruin_sweep.png`. State the 1-contract / ~$430k-notional sizing and that the figure is conditional on account size.
  8. **Markdown:** honest limitations (N=72 → wide CIs; edge test is PF>1 not win_rate>0.5; i.i.d./serial-correlation caveat; fixed-$ ruin model replaces the spec's fixed-fractional one because no per-trade stop is exported; drawdown-duration not computed).

- [ ] **Step 2: Verify the notebook executes clean**

Run: `.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/01_monte_carlo.ipynb`
Expected: completes with no cell errors.

- [ ] **Step 3: Write `WRITEUP.md`** — "What the data actually says." Source every number from `results.json`. **Honesty rules (this is Goal 2 — do not violate them):**
  - **Do NOT** write "the observed PF sits at the Nth percentile of its own bootstrap." A bootstrap resamples the observed trades, so it centers on the observed statistic by construction (~50th percentile) and says nothing about edge-vs-luck. Frame the bootstrap as the **uncertainty of a 72-trade record**: report the p5/p50/p95 width (e.g. profit factor 5–95% ≈ [1.11, 2.65]; total P&L 5–95% ≈ [+5.5k, …]) and conclude "a single 72-trade run pins the edge only loosely."
  - **Edge test = profit_factor > 1 (or total P&L > 0), NOT win_rate > 0.5** (payoffs are asymmetric: 41W/31L still gives PF 1.70). Report `break_even`: P(PF≤1) ≈ 2% and P(total≤0) ≈ 2% → positive expectancy is fairly robust to sampling. Show win_rate only as descriptive context.
  - **Central tendency = median (p50) for profit factor** (the distribution is right-skewed; the mean flatters it — do not quote the PF mean).
  - **Path risk** = the **reshuffle** max-drawdown distribution ("ordering luck on these exact 72 trades"), kept distinct from the bootstrap max-drawdown ("a hypothetical alternate 72-trade run"). Give the reshuffle p95 and where the observed drawdown (~$8,740) falls.
  - **Drawdown/ruin as a SWEEP, never one number.** Present the `ruin_sweep` table and state the sizing basis from `position_basis`: 1 NQ contract, ~$430k notional per trade, so a $100k account is heavily leveraged and any low 100k/20% figure is an artifact of that assumption.
  - **Limitations:** N=72 → wide CIs (the finding, not a defect); i.i.d.-trades / serial-correlation caveat; fixed-$ ruin model replaces the spec's fixed-fractional one (no per-trade stop in the export); drawdown-duration not computed.
  Reference the charts: `bootstrap_profit_factor`, `bootstrap_total_pnl`, `reshuffle_max_drawdown`, `equity_fan`, `ruin_sweep`.

- [ ] **Step 4: Update `README.md`** — one-paragraph project summary, the headline finding, how to reproduce (`python run.py`), and embed `charts/bootstrap_profit_factor.png` and `charts/equity_fan.png`.

- [ ] **Step 5: Full regression + commit**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all tests pass.
```bash
git add notebooks/01_monte_carlo.ipynb WRITEUP.md README.md
git commit -m "docs: monte-carlo notebook, writeup, and README with real findings"
```

---

## Notes for the implementer

- **Windows shell:** use `.venv/Scripts/python` / `.venv/Scripts/jupyter`. Bash paths are `/c/Users/Alex/Projects/Trading-Strategy-Monte-Carlo-Simulation`.
- **Determinism:** if a distribution test is flaky, raise `n_sims`, don't loosen the seed. Every RNG is `np.random.default_rng(seed)`.
- **The fixture never appears in outputs** — `results.json`, charts, notebook, and writeup all source `data/NQ1_optimised.csv`.
- **Follow-up (separate plan):** ML take/skip — first generate a per-trade dump from `aleksander-backtest-engine` (it currently emits aggregates only), then features → gradient-boosted classifier → walk-forward CV → economic uplift vs take-all. Do not start it inside this plan.

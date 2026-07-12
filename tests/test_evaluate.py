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

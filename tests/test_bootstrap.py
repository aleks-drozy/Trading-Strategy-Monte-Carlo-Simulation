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

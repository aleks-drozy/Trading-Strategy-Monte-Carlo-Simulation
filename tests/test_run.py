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

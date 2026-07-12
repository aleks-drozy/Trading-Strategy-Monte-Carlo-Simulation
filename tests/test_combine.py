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

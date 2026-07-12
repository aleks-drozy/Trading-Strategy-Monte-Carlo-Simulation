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

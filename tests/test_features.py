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

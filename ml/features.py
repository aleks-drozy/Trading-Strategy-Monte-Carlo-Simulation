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

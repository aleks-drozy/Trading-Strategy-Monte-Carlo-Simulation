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

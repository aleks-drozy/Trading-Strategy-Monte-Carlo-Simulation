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

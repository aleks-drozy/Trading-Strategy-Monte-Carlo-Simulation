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

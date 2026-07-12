"""Pure scoring functions over a sequence of per-trade P&L (USD)."""
from __future__ import annotations
import math
from typing import Sequence


def equity_curve(pnls: Sequence[float], start: float = 0.0) -> list[float]:
    out, running = [], start
    for p in pnls:
        running += p
        out.append(running)
    return out


def total_pnl(pnls: Sequence[float]) -> float:
    return float(sum(pnls))


def win_rate(pnls: Sequence[float]) -> float:
    if len(pnls) == 0:
        return 0.0
    return sum(1 for p in pnls if p > 0) / len(pnls)


def profit_factor(pnls: Sequence[float]) -> float:
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = -sum(p for p in pnls if p < 0)
    if gross_loss == 0:
        return math.inf if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def max_drawdown(pnls: Sequence[float]) -> float:
    # Largest peak-to-trough drop in cumulative equity, measured from starting capital
    # (implicit peak at 0.0). Non-negative USD magnitude; 0.0 if never below a prior peak.
    peak, worst = 0.0, 0.0
    running = 0.0
    for p in pnls:
        running += p
        peak = max(peak, running)
        worst = max(worst, peak - running)
    return worst


def longest_losing_streak(pnls: Sequence[float]) -> int:
    best = cur = 0
    for p in pnls:
        cur = cur + 1 if p < 0 else 0
        best = max(best, cur)
    return best

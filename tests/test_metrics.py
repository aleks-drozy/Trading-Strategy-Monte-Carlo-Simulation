import math
import numpy as np
from mc.metrics import (
    equity_curve, total_pnl, win_rate, profit_factor,
    max_drawdown, longest_losing_streak,
)

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]   # cum: 100,50,0,200,175

def test_equity_curve():
    assert equity_curve(PNLS) == [100.0, 50.0, 0.0, 200.0, 175.0]

def test_total_pnl():
    assert total_pnl(PNLS) == 175.0

def test_win_rate():
    assert win_rate(PNLS) == 2 / 5  # 100 and 200 are wins

def test_win_rate_accepts_numpy_array():
    arr = np.array([100.0, -50.0, -50.0, 200.0, -25.0])
    assert win_rate(arr) == 2 / 5

def test_profit_factor():
    # gross profit 300, gross loss 125 -> 2.4
    assert profit_factor(PNLS) == 300.0 / 125.0

def test_profit_factor_no_losses_is_inf():
    assert profit_factor([1.0, 2.0]) == math.inf

def test_max_drawdown():
    # peak 100 -> trough 0 = 100; also peak 200 -> 175 = 25; max is 100
    assert max_drawdown(PNLS) == 100.0

def test_max_drawdown_monotonic_up_is_zero():
    assert max_drawdown([10.0, 20.0, 30.0]) == 0.0

def test_longest_losing_streak():
    assert longest_losing_streak(PNLS) == 2

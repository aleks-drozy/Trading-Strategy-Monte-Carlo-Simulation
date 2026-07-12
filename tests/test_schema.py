import math
from datetime import datetime
import pytest
from pydantic import ValidationError
from data.schema import Trade, from_tradingview_csv, pnls
from mc.metrics import win_rate, profit_factor, total_pnl

def test_fixture_pairs_three_trades():
    trades = from_tradingview_csv("data/fixtures/tiny_trades.csv")
    assert len(trades) == 3
    t1 = trades[0]
    assert t1.trade_id == 1
    assert t1.direction == "long"
    assert t1.entry_price == 100.0 and t1.exit_price == 100.5
    assert t1.pnl == 50.0
    assert t1.mfe == 60.0 and t1.mae == -10.0
    # entry_time is the Entry row's timestamp, exit_time the Exit row's
    assert t1.entry_time.hour == 9 and t1.exit_time.hour == 10

def test_fixture_pnls_order():
    assert pnls(from_tradingview_csv("data/fixtures/tiny_trades.csv")) == [50.0, -20.0, 100.0]

def test_real_file_reconciles_to_fyp_aggregates():
    trades = from_tradingview_csv("data/NQ1_optimised.csv")
    p = pnls(trades)
    assert len(trades) == 72
    assert round(total_pnl(p)) == 28400
    assert math.isclose(win_rate(p), 0.5694, abs_tol=0.005)
    assert math.isclose(profit_factor(p), 1.703, abs_tol=0.01)


def test_missing_column_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Trade #,Type,Date and time\n1,Entry long,2025-01-01 09:00\n")
    with pytest.raises(ValueError, match="missing required column"):
        from_tradingview_csv(str(bad))


def test_unpaired_trade_raises_clear_error(tmp_path):
    header = ("Trade #,Type,Date and time,Signal,Price USD,Position size (qty),"
              "Position size (value),Net P&L USD,Net P&L %,Favorable excursion USD,"
              "Favorable excursion %,Adverse excursion USD,Adverse excursion %,"
              "Cumulative P&L USD,Cumulative P&L %\n")
    bad = tmp_path / "unpaired.csv"
    bad.write_text(header + "1,Entry long,2025-01-01 09:00,Long,100,1,100,50,0.5,60,0.6,-10,-0.1,50,0.5\n")
    with pytest.raises(ValueError, match="unpaired"):
        from_tradingview_csv(str(bad))


def test_exit_before_entry_is_rejected():
    with pytest.raises(ValidationError):
        Trade(trade_id=1, entry_time=datetime(2025, 1, 2, 10, 0),
              exit_time=datetime(2025, 1, 2, 9, 0), direction="long",
              entry_price=100.0, exit_price=101.0, pnl=1.0)

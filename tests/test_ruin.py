from mc.ruin import drawdown_breach_probability

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]

def test_probability_in_unit_interval():
    p = drawdown_breach_probability(PNLS, start_capital=1000, threshold_pct=0.10,
                                    n_sims=2000, seed=0)
    assert 0.0 <= p <= 1.0

def test_smaller_account_is_riskier():
    # same $ swings against a smaller account breach a fixed % more often
    small = drawdown_breach_probability(PNLS, 300, 0.10, n_sims=3000, seed=0)
    big = drawdown_breach_probability(PNLS, 5000, 0.10, n_sims=3000, seed=0)
    assert small >= big

def test_impossible_threshold_is_zero():
    # a threshold larger than the worst conceivable loss can never breach
    p = drawdown_breach_probability(PNLS, start_capital=1_000_000, threshold_pct=0.99,
                                    n_sims=1000, seed=0)
    assert p == 0.0

def test_breachable_config_is_positive():
    # tiny account (limit = 100 * 0.10 = 10) breaches on nearly every resample —
    # this distinguishes a real engine from a constant-0.0 stub that would pass the tests above
    p = drawdown_breach_probability(PNLS, start_capital=100, threshold_pct=0.10,
                                    n_sims=3000, seed=0)
    assert p > 0.9

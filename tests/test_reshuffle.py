import numpy as np
from mc.reshuffle import reshuffle

PNLS = [100.0, -50.0, -50.0, 200.0, -25.0]

def test_keys_and_shape():
    r = reshuffle(PNLS, n_sims=500, seed=0)
    assert set(r) == {"max_drawdown", "longest_losing_streak"}
    assert r["max_drawdown"].shape == (500,)

def test_max_drawdown_bounded_by_total_losses():
    # the worst ordering can't draw down more than the sum of all losing trades
    r = reshuffle(PNLS, n_sims=500, seed=1)
    assert r["max_drawdown"].max() <= 125.0 + 1e-9  # 50+50+25 all-losses-first

def test_permutation_preserves_final_equity():
    # permutation never changes the multiset, so final equity is the fixed total
    from mc.metrics import equity_curve
    rng = np.random.default_rng(3)
    for _ in range(20):
        assert equity_curve(rng.permutation(PNLS))[-1] == sum(PNLS)

def test_determinism():
    a = reshuffle(PNLS, n_sims=300, seed=7)
    b = reshuffle(PNLS, n_sims=300, seed=7)
    assert np.allclose(a["max_drawdown"], b["max_drawdown"])

# Trading Strategy Monte Carlo Simulation

Monte Carlo stress-test of a real, optimised NQ-futures trading strategy. Starting from a backtest export of **72 closed trades** (`data/NQ1_optimised.csv`), it uses bootstrap resampling, order reshuffling, and a drawdown-breach sweep — 10,000 seeded simulations each — to separate *edge* from *sampling luck* and to state honestly how much confidence 72 trades actually earns. The project's goal is methodological honesty, not a flattering number.

## Headline finding

The observed record is **+$28,400** over 72 trades (profit factor **1.70**, max drawdown **$8,740**). Under resampling:

- **Positive expectancy is fairly robust** — only **~2%** of bootstrapped 72-trade runs finish at or below break-even (PF ≤ 1 or total P&L ≤ 0).
- **But the size of the edge is loosely pinned** — the profit factor 5–95% range is **[1.11, 2.67]** and total P&L **[+$5.5k, +$51.5k]**. A 72-trade record is simply too short to say more.
- **Drawdown risk is a function of account size, not a single "risk of ruin."** At 1 NQ contract (~$430k notional), a $100k account breaches a 20% drawdown only ~0.6% of the time but a 10% drawdown ~24% of the time; smaller accounts are near-certain to breach. The strategy is only safely tradeable well above $100k at this sizing.

Full analysis and the honesty caveats (N=72 → wide CIs, i.i.d. assumption, fixed-$ ruin model, edge tested as PF>1 not win-rate>0.5) are in **[WRITEUP.md](WRITEUP.md)** and **[notebooks/01_monte_carlo.ipynb](notebooks/01_monte_carlo.ipynb)**.

![Bootstrap profit factor](charts/bootstrap_profit_factor.png)
![Equity fan — observed vs reshuffled orderings](charts/equity_fan.png)

## Reproduce

```bash
pip install -r requirements.txt
python run.py     # writes results.json + charts/*.png from data/NQ1_optimised.csv
pytest -q         # run the test suite
```

The notebook is self-contained — executing it re-runs `run.main()`, so `results.json` and the charts are always regenerated from the source data before the narrative renders.

## Layout

- `data/` — canonical `Trade` schema + TradingView "List of Trades" CSV adapter, and the real trade export.
- `mc/` — pure metric functions (`metrics`), plus the `bootstrap`, `reshuffle`, and `ruin` (drawdown-breach) engines.
- `run.py` — end-to-end runner: `run_analysis()` returns the results dict; `main()` writes `results.json` and the five charts.
- `notebooks/01_monte_carlo.ipynb` — the narrative, rendered inline from the package.
- `WRITEUP.md` — standalone "what the data actually says" summary.

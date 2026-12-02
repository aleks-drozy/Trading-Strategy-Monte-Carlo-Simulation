# Trading Strategy Monte Carlo Simulation

**How it was built:** Directed by Aleksandrs Drozdovs. Designed and built with Claude Code. Tests decide when it is done.

Monte Carlo stress-test of a real, optimised NQ-futures trading strategy. Starting from a backtest export of **72 closed trades** (`data/NQ1_optimised.csv`), it uses bootstrap resampling, order reshuffling, and a drawdown-breach sweep (10,000 seeded simulations each) to separate *edge* from *sampling luck* and to state honestly how much confidence 72 trades actually earns. The project's goal is methodological honesty, not a flattering number.

## Headline finding

The observed record is **+$28,400** over 72 trades (profit factor **1.70**, max drawdown **$8,740**). Under resampling:

- **Positive expectancy is fairly robust**: only **~2%** of bootstrapped 72-trade runs finish at or below break-even (PF ≤ 1 or total P&L ≤ 0).
- **But the size of the edge is loosely pinned**: the profit factor 5–95% range is **[1.11, 2.67]** and total P&L **[+$5.5k, +$51.5k]**. A 72-trade record is simply too short to say more.
- **Drawdown risk is a function of account size, not a single "risk of ruin."** At 1 NQ contract (~$430k notional), a $100k account breaches a 20% drawdown only ~0.6% of the time but a 10% drawdown ~24% of the time; smaller accounts are near-certain to breach. The strategy is only safely tradeable well above $100k at this sizing.

Full analysis and the honesty caveats (N=72 → wide CIs, i.i.d. assumption, fixed-$ ruin model, edge tested as PF>1 not win-rate>0.5) are in **[WRITEUP.md](WRITEUP.md)** and **[notebooks/01_monte_carlo.ipynb](notebooks/01_monte_carlo.ipynb)**.

![Bootstrap profit factor](charts/bootstrap_profit_factor.png)
![Equity fan: observed vs reshuffled orderings](charts/equity_fan.png)

## ML take/skip filter (meta-labeling)

A follow-up study asks a separate question: **can a machine-learning filter that decides *take* vs *skip* on each trade beat simply taking every trade?** This is a **meta-labeling** setup: the optimised strategy still picks direction, and a secondary model (walk-forward logistic regression) only chooses whether to act, using features known at or before entry (NASDAQ-100 daily volatility/trend/momentum + calendar). Trade P&L is never a feature.

**Honest headline: the filter does not improve the strategy, and does not beat coin-flip skipping.** Out-of-sample, the model-filtered profit factor is **1.29**, *below* take-all's **1.39**, and *below* the **median (1.41)** of skipping the same number of trades at random from the same pool (that null's 95th percentile is 2.38, which the model comes nowhere near). Walk-forward accuracy is **0.51**, *below* the no-skill majority-class rate of **0.54**, and ROC-AUC is **0.49** (≈ chance). On every yardstick the model fails to beat both take-all and a random skip of the same count. That is the finding: a null, reported as a null. The regime split shows why: the edge is about *being in the right regime*, and that regime is not predictable from entry-time features, so a filter can only subtract trades from a positive-expectancy stream and thereby lower the profit factor.

![Model take/skip vs same-count random skipping (count-controlled profit factor)](charts/ml_pf_vs_random.png)

Full analysis and honesty caveats (N≈167, daily-not-intraday, single 0.5 threshold, anti-causal symmetry probe labelled as such) are in **[WRITEUP_ML.md](WRITEUP_ML.md)** and **[notebooks/02_take_skip_ml.ipynb](notebooks/02_take_skip_ml.ipynb)**.

```bash
python run_ml.py     # writes ml_results.json + charts/ml_*.png from the real pooled trades
```

## Reproduce

```bash
pip install -r requirements.txt
python run.py     # writes results.json + charts/*.png from data/NQ1_optimised.csv
pytest -q         # run the test suite
```

The notebook is self-contained: executing it re-runs `run.main()`, so `results.json` and the charts are always regenerated from the source data before the narrative renders.

## Layout

- `data/`: canonical `Trade` schema + TradingView "List of Trades" CSV adapter, and the real trade export.
- `mc/`: pure metric functions (`metrics`), plus the `bootstrap`, `reshuffle`, and `ruin` (drawdown-breach) engines.
- `run.py`: end-to-end runner: `run_analysis()` returns the results dict; `main()` writes `results.json` and the five charts.
- `notebooks/01_monte_carlo.ipynb`: the narrative, rendered inline from the package.
- `WRITEUP.md`: standalone "what the data actually says" summary.

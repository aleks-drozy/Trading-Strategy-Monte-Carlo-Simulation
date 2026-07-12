# What the data actually says

A backtest of an optimised NQ-futures strategy produced **+$28,400** over **72 trades**, with a **profit factor of 1.70**, a max drawdown of **$8,740**, and a 56.9% win rate (41 wins / 31 losses). Optimised backtests flatter themselves, so this write-up asks one question: *how much of that headline is edge, and how much is the luck of one 72-trade sample?* Every number below comes from `results.json`, regenerated from the real trade export (`data/NQ1_optimised.csv`) by `python run.py`.

The honest short answer: **the strategy is very probably profitable, but a 72-trade record pins the size of the edge only loosely, and any "risk of ruin" figure is dominated by position sizing rather than by the edge itself.**

---

## 1. Bootstrap — the uncertainty of a 72-trade record

The bootstrap resamples the 72 observed trades *with replacement*, 10,000 times, and recomputes each metric. One point has to be stated plainly, because it is the most common way this analysis is abused:

> A bootstrap resamples the observed trades, so by construction it centres on the observed statistic (its median profit factor is ~1.71, essentially the observed 1.70). "The observed value sits at the ~50th percentile of its own bootstrap" is therefore true **by design** and says **nothing** about edge-versus-luck. We do not use it as evidence of anything.

What the bootstrap *does* measure is the **spread** of a 72-trade record — how wide the plausible outcome is, and how much of that spread reaches break-even.

| Metric | p5 | p50 (median) | p95 |
|---|---|---|---|
| Profit factor | 1.11 | **1.71** | 2.67 |
| Total P&L | +$5,560 | +$28,678 | +$51,540 |
| Max drawdown | $4,270 | $7,555 | $14,355 |

Because profit factor is right-skewed, the **median (p50 = 1.71)** is the honest central tendency; the bootstrap *mean* is 1.78, which flatters the strategy, so we do not quote it as the headline.

The width is the story: a 72-trade run consistent with this strategy could plausibly show a profit factor anywhere from **1.11 to 2.67**, and total P&L from **+$5.5k to +$51.5k**. **A single 72-trade record pins the edge only loosely.**

**Is there an edge at all?** The correct test is **profit factor > 1** (equivalently total P&L > 0) — **not** win rate > 0.5. Payoffs are asymmetric, so win rate is descriptive context only. The `break_even` fractions answer the real question:

- **P(profit factor ≤ 1) ≈ 2.0%**
- **P(total P&L ≤ 0) ≈ 2.0%**

So *positive expectancy is fairly robust to sampling* — only about 1 in 50 resampled 72-trade runs fails to make money — even though the *magnitude* of the edge is uncertain.

Charts: `charts/bootstrap_profit_factor.png`, `charts/bootstrap_total_pnl.png`.

![Bootstrap profit factor](charts/bootstrap_profit_factor.png)
![Bootstrap total P&L](charts/bootstrap_total_pnl.png)

---

## 2. Reshuffle — path risk from ordering luck

The bootstrap changes *which* trades occur. The reshuffle keeps **exactly these 72 trades** and changes only their **order**, 10,000 times. Total P&L and profit factor are order-invariant and don't move; *path-dependent* metrics do. This isolates **ordering luck on these exact 72 trades**, and is kept deliberately **distinct** from the bootstrap's max-drawdown (which is a hypothetical *alternate* 72-trade sample, not a reordering of the real one).

| Metric | p5 | p50 | p95 |
|---|---|---|---|
| Max drawdown | $5,065 | $7,570 | **$12,255** |
| Longest losing streak | 3 | 4 | 7 |

The **observed** max drawdown of **$8,740** sits modestly *above* the median reordering ($7,570) and comfortably *below* the p95 tail ($12,255). In other words the realised sequence was slightly worse than a typical ordering of these trades, but nowhere near a worst case — and a different (equally valid) ordering of the same trades could have produced a drawdown as deep as ~$12.3k. Budget for the p95, not the observed figure.

Charts: `charts/reshuffle_max_drawdown.png`, `charts/equity_fan.png`.

![Reshuffle max drawdown](charts/reshuffle_max_drawdown.png)
![Equity fan](charts/equity_fan.png)

---

## 3. Drawdown risk as a sweep, not a single number

"Risk of ruin" is meaningless without an account size and misleading without a sizing basis. The `position_basis` is explicit: every simulated run trades **1 NQ futures contract**, roughly **$430,000 of notional per trade**. Against that, a **$100k account is heavily leveraged**, and a $25k–$50k account is extreme. So breach probability is *conditional* on account size and this fixed one-contract sizing — a scary number at small account sizes is an artifact of the leverage, not a property of the edge. We therefore present a **sweep**, never a single headline number:

| Account size | Drawdown threshold | P(breach) |
|---|---|---|
| $25,000 | 10% | 99.98% |
| $25,000 | 20% | 87.78% |
| $50,000 | 10% | 87.78% |
| $50,000 | 20% | 23.57% |
| $100,000 | 10% | 23.57% |
| $100,000 | 20% | 0.62% |

Read down the table: at **$100k**, a 20% drawdown is breached only **~0.6%** of the time, but a 10% drawdown is breached **~24%** of the time; at **$50k** and below the same one-contract sizing makes a 10%–20% drawdown near-certain. The takeaway is not a ruin probability — it is that **this strategy is only safely tradeable well above a $100k account at 1 contract**, and any low figure at $100k/20% must be read against the ~$430k notional it assumes.

Chart: `charts/ruin_sweep.png`.

![Ruin sweep](charts/ruin_sweep.png)

---

## Limitations

These are stated up front because methodological honesty is the entire point of this project:

- **N = 72 is small — the wide confidence intervals are the finding, not a defect.** A profit-factor 5–95% range of [1.11, 2.67] is simply what 72 trades buys you; a record this short cannot pin the edge tightly.
- **Edge is tested as PF > 1, not win rate > 0.5.** With asymmetric payoffs, win rate misleads in either direction; positive expectancy is the property that matters.
- **Trades are treated as i.i.d.** The bootstrap and breach models assume independent, identically distributed trades. Real strategies carry serial correlation (regime clustering, autocorrelated volatility); where present, it widens tail risk *beyond* what these figures show.
- **Fixed-$ ruin model, not fixed-fractional.** The spec called for a fixed-fractional model (position scales with equity), but the export carries no per-trade stop, so a fixed-$ 1-contract model is substituted. This is a documented substitution, not an oversight.
- **Drawdown *duration* is not computed** — only drawdown *depth*. Two paths with the same max drawdown can spend very different amounts of time underwater; that dimension is out of scope here.

---

## Reproduce

```bash
python run.py          # regenerates results.json + charts/*.png from data/NQ1_optimised.csv
```

The notebook `notebooks/01_monte_carlo.ipynb` renders this same analysis inline and is self-contained (it re-runs `run.main()` on execution).

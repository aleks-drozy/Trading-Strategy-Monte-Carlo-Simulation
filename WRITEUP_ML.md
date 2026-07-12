# Can ML improve this strategy? What the data actually says

The Monte Carlo study asked how much of a 72-trade edge is real. This follow-up asks a
different question: **can a machine-learning take/skip filter make the strategy better?**
The setup is **meta-labeling** (López de Prado): the already-optimised NQ-futures strategy
decides direction — *what* to trade and *which way* — and a secondary ML model decides
only whether to **act** on each signal or **skip** it. If the meta-model has skill,
dropping its low-confidence trades should lift the **profit factor** above taking every
trade.

Every number below comes from `ml_results.json`, regenerated from the real pooled trade
data (~167 closed trades across two regimes) by `python run_ml.py` (seed = 0). Features
are built only from information available at or before entry — NASDAQ-100 daily bars
(prior-close volatility, trend, momentum, range) plus calendar fields. Trade P&L is never
a feature.

## The verdict, up front

**The ML take/skip filter does not improve this strategy, and does not beat coin-flip
skipping.** Two independent yardsticks say so:

- **Profit factor.** Out-of-sample, the model-filtered profit factor is **1.29** — *below*
  take-all's **1.39**, and *below* the **median (1.41)** of skipping the same number of
  trades at random from the same pool, nowhere near that null's 95th percentile of
  **2.38**. To claim an edge, the filter would have to beat *both* take-all *and* the
  random-skip p95. It clears neither. It does not even beat the coin flip's median.
- **Classification skill.** Walk-forward accuracy is **0.511**, *below* the no-skill
  **majority-class rate of 0.539**; ROC-AUC is **0.495**, at or below the 0.5 chance line.
  The classifier cannot separate winning from losing trades at entry.

A null result, reported as a null result. This is a genuinely useful finding — it says the
edge in this strategy is **not** recoverable as an entry-time classification signal at this
sample size and granularity — not a failed experiment to be spun into a positive by tuning
a threshold.

---

## 1. Baseline — taking every trade

| | n | Total P&L | Profit factor | Win rate | Max drawdown |
|---|---|---|---|---|---|
| **Take-all (all 167)** | 167 | +$23,800 | **1.28** | 46.1% | $12,760 |

This pooled sample (both regimes) has a profit factor of 1.28 — positive, but weaker than
the 1.70 of the single winning-regime export, because it deliberately includes a flat/losing
regime too. That is the stream the filter must try to improve.

---

## 2. Does the classifier have any skill? (walk-forward)

Time-ordered walk-forward, 5 folds, logistic regression, threshold 0.5. Everything is scored
out-of-sample.

| Metric | Value | No-skill anchor | Read |
|---|---|---|---|
| `accuracy_mean` | **0.511** | majority-class **0.539** | **below no-skill** |
| `roc_auc_mean` | **0.495** | 0.500 (chance) | **at/below chance** |
| `precision_mean` | 0.538 | — | barely above base rate |
| `recall_mean` | 0.308 | — | takes a minority of trades |

Accuracy below the majority-class rate and AUC below 0.5 is the signature of a model with
**no** predictive skill on this problem. Reporting accuracy against 50% would have flattered
it; against the honest 0.539 anchor it fails.

**Per-fold behaviour matters — it distinguishes "skipped everything" from "took a similar mix,
just with worse edge."** The logistic model took **14, 4, 10, 3, 6** of 27 trades across the
five folds. It took *some* trades in every fold, so its weak filtered result below is not a
case of skipping everything — but it is also not a case of picking a visibly worse win rate:
the filtered win rate (**48.6%**) is essentially the same as take-all's (**48.1%**) on the same
out-of-sample pool. The damage shows up in **profit factor** (**1.29** filtered vs **1.39**
take-all), not in win rate — the filter kept a similar hit rate on trades with worse payoff
skew. (Contrast the secondary shallow decision tree (max_depth=3), which took **9, 10, 1, 0, 4**
— one fold where it **skipped everything** (n_taken = 0) — and over the trades it *did* take
posted a profit factor of **0.77** on 24 trades with a win rate of just **25%**, i.e. it
actively selected losers. Both failure modes are visible in `per_fold`, and neither is skill.)

---

## 3. The primary verdict — profit factor, count-controlled

Total P&L is the wrong headline: a filter that simply takes fewer trades trivially moves total
P&L around. The honest test is **profit factor**, and it must be controlled for how many trades
the filter chose to take.

| On the out-of-sample pool | n | Total P&L | Profit factor |
|---|---|---|---|
| **Model-filtered** | 37 | +$5,735 | **1.29** |
| Take-all (same OOS pool) | 135 | +$27,645 | **1.39** |

**Same-count random-skip null** — take **37** of those same out-of-sample trades at random,
1,000 times:

| Random-skip profit factor | p5 | p50 | p95 |
|---|---|---|---|
| | 0.85 | **1.41** | 2.38 |

The model's 1.29 sits **below take-all (1.39)** and **below the random-skip median (1.41)**,
far short of the p95 (2.38). In plain terms: **skipping the same number of trades by coin flip
would, on average, have done better than the model.** The filter removes trades from a
positive-expectancy stream and, because it has no skill at picking which to remove, it lowers
the profit factor rather than raising it.

Charts: `charts/ml_pf_vs_random.png` (the count-controlled headline), `charts/ml_roc.png`
(walk-forward ROC, AUC ≈ 0.49), `charts/ml_equity_curve.png` (filtered vs take-all equity —
the filtered curve does not rise above take-all).

---

## 4. Regime split — and why the causal direction matters

The trades span two regimes; splitting train/test across them probes generalisation. **The
label on each half is not decorative — one direction is causally valid and the other is not.**

- **`train_out_test_in` — the realistic forward test** (train on one regime, predict the other):

  | | n | Total P&L | Profit factor | Win rate |
  |---|---|---|---|---|
  | Take-all | 72 | +$28,400 | **1.70** | 56.9% |
  | Model-filtered | 16 | +$2,775 | **1.21** | 43.8% |

  The filter **destroys** edge here: it cuts a 1.70 profit factor down to 1.21 by discarding
  good trades. This is the deployable direction, and the filter makes things worse.

- **`train_in_test_out` — ANTI-CAUSAL (trains on the future).** This half trains on data that
  is *later* than its test set, so it is a **symmetry probe only, never a deployable result** —
  quoted purely to show the picture is not an artifact of one split:

  | | n | Total P&L | Profit factor |
  |---|---|---|---|
  | Take-all | 95 | −$4,600 | 0.898 |
  | Model-filtered | 60 | −$2,490 | 0.898 |

  Even allowed to peek at the future, the filter cannot rescue the flat/losing regime — filtered
  and take-all profit factors are **identical to three decimals (0.898)**. It adds nothing in
  either direction.

The deeper point: the split shows the edge is really about **being in the right regime**, and
`charts/ml_feature_importance.png` shows no entry-time feature carries the weight needed to
predict it. If the profitable regime is not predictable from information available *at entry*,
then **no** take/skip filter can manufacture an edge — it can only remove trades.

---

## Limitations

Stated up front, because methodological honesty is the entire point:

- **N ≈ 167 is tiny for classification.** Five walk-forward folds of ~27 trades each cannot
  support a stable decision boundary; the noisy per-fold take rates (11%–52%) are the symptom.
  The wide uncertainty is the finding, not a defect.
- **Daily features, not intraday.** Regime features come from NASDAQ-100 *daily* bars. Whatever
  separates winners from losers may live at an intraday resolution this data cannot see.
- **Deliberately conservative, prior-close-only information.** To guarantee no look-ahead, only
  pre-entry market state is used. That is the correct choice, and it also caps how much signal is
  available.
- **A single 0.5 probability threshold.** Sweeping the threshold might move the numbers, but
  tuning it post hoc to a favourable point is exactly the cherry-picking this study refuses to do.
- **Don't over-read the coefficients.** Two features (`day_of_week`, `month`) are ordinal calendar
  codes, so the sign and magnitude of their standardized logistic coefficients in
  `charts/ml_feature_importance.png` are not meaningfully interpretable at N ≈ 167. The chart is
  illustrative, not evidence.
- **The regime-luck point (the deepest limitation).** If the edge is *being in the right regime*
  and regime is not predictable at entry, no entry-time filter can create an edge — it can only
  subtract trades from a positive-expectancy stream, which lowers the profit factor. That is
  exactly what every panel above shows.

---

## Reproduce

```bash
python run_ml.py       # regenerates ml_results.json + charts/ml_*.png from the real trades
pytest -q              # Monte Carlo suite + ML tests
```

The notebook [`notebooks/02_take_skip_ml.ipynb`](notebooks/02_take_skip_ml.ipynb) renders this
same analysis inline and is self-contained — executing it re-runs `run_ml.main()`, so the
numbers and charts are regenerated from source before the narrative renders.

# Sector momentum and short-term reversal: no edge after costs and multiple testing

**Summary.** Two classic signals were tested on the nine original US sector
ETFs from 1999 to 2026, with the rules written down in
[PREREGISTRATION.md](PREREGISTRATION.md) before any strategy touched real
data. Neither passes. The best momentum configuration beats an equal-weight
benchmark by an information ratio of 0.06 in the development sample, which is
indistinguishable from the 0.23 you would expect from the best of 36 random
strategies. Short-term reversal looks better before costs (IR 0.53) but turns
over 41 times a year and loses its edge above 8.5 bp per trade. Both fail
out of sample. The point of the project is the machinery that reaches that
conclusion reliably, not the conclusion itself.

## 1. Hypotheses

- **H1 Momentum.** Holding the top N sectors by trailing return (lookback L,
  skipping the last S days), rebalanced monthly, beats equal weight net of
  costs.
- **H2 Reversal.** Holding the N sectors with the worst trailing L-day
  return, rebalanced weekly, beats equal weight net of costs.

Both are long-only and fully invested, so the right comparison is the
equal-weight portfolio of the same nine ETFs, not cash. Raw Sharpe ratios
are reported but the test statistic is the information ratio (IR) of the
strategy's daily return minus the benchmark's.

## 2. Data

Yahoo Finance dividend-adjusted closes for XLB, XLE, XLF, XLI, XLK, XLP, XLU,
XLV and XLY, plus SPY (market factor) and the 13-week T-bill yield (cash
return). 7,040 trading days from 1998-12-22 to 2026-12-17. Validation found no
missing days and one move over 20% (XLE, -20.1% on 2020-03-09, the oil price
crash), which is real and was kept.

**Survivorship and selection.** ETFs do not delist the way single stocks do,
and all nine funds still trade, so there is no survivorship bias in the usual
sense. There is a subtler one: these funds were chosen in 2026, knowing they
survived. XLC and XLRE were excluded because they launched mid-sample and
would change the cross-section. The sector ETFs' own index membership is
rebalanced by the index provider, which is outside this study's control.

## 3. Method

**Timing.** The signal uses closes up to day t. The trade executes at the
close of t+1 and earns returns from t+2. Rebalance dates are the *first*
trading day of each month or week, because "last trading day" needs to know
tomorrow's date.

**Lookahead checks** (`tests/test_lookahead.py`). For every one of the 36
configurations, (a) the weights for day t are identical whether the strategy
sees the full history or only up to t, and (b) replacing every price after t
with random noise changes nothing up to t. A deliberately leaky strategy that
peeks one day ahead is included and both checks catch it. A separate test
shows that an oracle that knows tomorrow's 10% jump captures it only with
same-close execution, and gets nothing under the default lag.

**Costs.** 5 bp one-way on traded notional (1 bp commission, 1 bp
half-spread, 3 bp slippage), charged against the drifted book, not the last
target. That is conservative for these ETFs, whose quoted spread is about
1 bp, and results are shown from 0 to 50 bp.

**Out-of-sample design.**

| Sample | Dates | Use |
|---|---|---|
| Development | 1999 to 2019 | 36-config grid, walk-forward, every robustness check |
| Walk-forward test years | 2004 to 2019 | expanding window, re-selected each January on in-sample Sharpe |
| Holdout | 2020 to 2026 | opened once, guarded by `results/holdout_lock.json` |

**Multiple testing.** All 36 configurations are logged automatically as they
are run. The deflated Sharpe ratio (Bailey and López de Prado, 2014) asks
whether the selected configuration's active Sharpe beats the expected maximum
of 36 noise trials. White's Reality Check asks whether *any* of the 36 beat
the benchmark, using a stationary bootstrap that keeps the cross-correlation
between configurations.

## 4. Results: development sample (1999 to 2019, net of 5 bp)

| | CAGR | Vol | Sharpe | Max DD | IR vs EW | IR 95% CI | Turnover/yr |
|---|---|---|---|---|---|---|---|
| Equal weight | 7.6% | 17.8% | 0.41 | -53% | | | 0.3x |
| Momentum, selected (L=126, S=21, N=3) | 8.2% | 17.8% | 0.44 | -46% | 0.06 | -0.31 to 0.45 | 7.2x |
| Momentum, walk-forward 2004-19 | 8.4% | 18.0% | 0.47 | -48% | **-0.10** | -0.50 to 0.31 | |
| Reversal, selected (L=10, N=4) | 8.7% | 20.1% | 0.44 | -46% | 0.22 | -0.18 to 0.58 | 40.8x |
| Reversal, walk-forward 2004-19 | 6.0% | 21.0% | 0.32 | -51% | **-0.26** | -0.68 to 0.14 | |

IR confidence intervals use a stationary bootstrap with 20-day mean blocks.

![Walk-forward](results/figures/dev_walk_forward.png)

The gap between the "selected" and "walk-forward" rows is the cost of
choosing parameters with hindsight. Both families lose their edge when they
have to pick parameters using only the past.

### Multiple-testing corrections

| | Momentum | Reversal |
|---|---|---|
| Probability active Sharpe > 0 (PSR) | 0.61 | 0.84 |
| Expected best active Sharpe from 36 noise trials (annualised) | 0.23 | 0.23 |
| **Deflated Sharpe ratio** (pass if > 0.95) | **0.23** | **0.48** |
| **White's Reality Check p-value**, all 36 trials (pass if < 0.05) | **0.78** | (same test) |

### Costs and execution

![Cost sensitivity](results/figures/cost_sensitivity.png)

| | Momentum | Reversal |
|---|---|---|
| IR at 0 bp | 0.11 | 0.53 |
| IR at 5 bp (baseline) | 0.06 | 0.22 |
| IR at 20 bp | -0.07 | -0.70 |
| **Break-even one-way cost** | **12.0 bp** | **8.5 bp** |
| IR, trade at the signal's own close (lag 0) | 0.11 | 0.35 |
| IR, trade next close (lag 1, baseline) | 0.06 | 0.22 |
| IR, trade two closes later (lag 2) | 0.02 | 0.04 |

Reversal's paper profit lives in the first day after the signal and in the
spread. A backtest that executes at the signal close and ignores costs would
report an IR more than twice as high as the honest one.

### Parameter sensitivity

![Heatmaps](results/figures/parameter_heatmaps.png)

There is no stable plateau. Momentum without the one-month skip is negative
everywhere, which is consistent with the literature on short-term reversal
contaminating momentum. With the skip, values cluster around zero. The best
reversal cell (L=10, N=4) sits next to cells of the opposite sign, which is
what an overfit optimum looks like.

### Regimes and factor exposure

| IR vs EW | 1999-2002 | 2003-2007 | 2008-2009 | 2010-2019 |
|---|---|---|---|---|
| Momentum | 0.43 | 0.14 | -0.15 | -0.06 |
| Reversal | 1.14 | -0.77 | 0.74 | -0.11 |

Both "work" mainly in the 1999 to 2002 bust and fade after. Regressing active
returns on the market (Newey-West, 5 lags): momentum has a market beta of
-0.09 (t = -6.0) and an annual alpha of 1.1% (t = 0.65); reversal has a beta
of +0.07 (t = 5.2) and alpha of 1.0% (t = 0.78). Neither alpha is
distinguishable from zero.

## 5. Holdout (2020 to 2026, opened once on 2026-12-18)

The holdout evaluated exactly the pre-registered decision, recorded with a
hash in `results/holdout_lock.json` before any holdout return was computed.

| | CAGR | Sharpe | Max DD | IR vs EW | IR 95% CI |
|---|---|---|---|---|---|
| Equal weight | 12.5% | 0.57 | -37% | | |
| SPY | 13.8% | 0.60 | -34% | 0.21 | -0.51 to 0.94 |
| Momentum, fixed config | 7.4% | 0.31 | -34% | **-0.49** | -1.15 to 0.23 |
| Momentum, walk-forward | 14.3% | 0.62 | -34% | 0.24 | -0.42 to 0.92 |
| Reversal, fixed config | 7.2% | 0.30 | -42% | **-0.57** | -1.16 to 0.08 |
| Reversal, walk-forward | 7.2% | 0.30 | -42% | -0.57 | (selected the same config every year) |

![Holdout](results/figures/holdout.png)

Momentum's walk-forward holdout IR of 0.24 is positive, but its interval
spans zero widely and the same family's fixed configuration lost to the
benchmark over the same seven years. Reporting the walk-forward row alone
would be exactly the cherry-picking this design exists to prevent.

## 6. Verdict against the pre-registered criteria

| Criterion | Momentum | Reversal |
|---|---|---|
| 1. Walk-forward IR > 0 (dev) | fail (-0.10) | fail (-0.26) |
| 2. Deflated Sharpe > 0.95 | fail (0.23) | fail (0.48) |
| 3. Reality Check p < 0.05 | fail (0.78) | fail (0.78) |
| 4. Holdout IR > 0 | mixed (fixed -0.49, WF +0.24) | fail (-0.57) |
| **Result** | **Rejected** | **Rejected** |

## 7. Caveats

- Nine assets is a thin cross-section. Top-3 of nine is a concentrated bet,
  and sector momentum is known to be weaker than stock-level momentum.
- Costs are a flat bp model with no market-impact curve. For these ETFs at
  retail size that is conservative; at institutional size it would not be.
- Yahoo's adjusted closes are a single vendor's series and are not
  point-in-time; a dividend restatement could shift history slightly.
- Closing prices are assumed tradeable. Market-on-close slippage is folded
  into the 3 bp slippage term.
- The market is the only factor. Fama-French and momentum factors
  (Ken French's library) would be the natural next step.
- 36 trials is the count *recorded*. The real number of researcher degrees
  of freedom (universe, rebalance day, cost model) is larger, which only
  strengthens the negative conclusion.

## Reproduce

```bash
pip install -e ".[dev]"
pytest
python scripts/run_research.py --holdout   # rerunning the same decision is allowed; a new one is refused
```

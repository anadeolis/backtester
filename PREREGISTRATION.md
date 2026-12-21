# Pre-registration

Written on 2026-12-18, after the engine and tests were finished and the data
was downloaded and validated, but **before any strategy was run on real
data**. Every rule below is fixed; anything decided later is labelled as
such in the research note.

## Data

- Universe: the nine original Select Sector SPDR ETFs (XLB, XLE, XLF, XLI,
  XLK, XLP, XLU, XLV, XLY). Benchmark for comparison: equal-weight portfolio of
  the same nine, rebalanced monthly. SPY is used only as the market factor.
- Prices: Yahoo Finance dividend- and split-adjusted daily closes, cached in
  `data/`. Risk-free: 13-week T-bill yield (^IRX).
- Sample: 1998-12-22 to 2026-12-17 (last complete session at download time).

## Samples

| Sample | Dates | Use |
|---|---|---|
| Development | 1998-12-22 to 2019-12-31 | Parameter search, walk-forward, all robustness checks |
| Holdout | 2020-01-01 to 2026-12-17 | Evaluated **once**, after everything above is frozen |

The holdout is guarded in code by `results/holdout_lock.json`: the decision
being evaluated is hashed and stored before the holdout is touched, and any
attempt to evaluate a different decision afterwards raises an error.

## Hypotheses

- **H1 (momentum).** Long-only, top-N sectors ranked on trailing return
  (lookback L, skipping the most recent S days), rebalanced on the first
  trading day of each month, beats the equal-weight benchmark net of costs.
- **H2 (short-term reversal).** Long-only, the N sectors with the *worst*
  trailing L-day return, rebalanced on the first trading day of each week,
  beats the equal-weight benchmark net of costs.

## Search space (every point counts as a trial)

- Momentum: L in {63, 126, 189, 252}, S in {0, 21}, N in {2, 3, 4}: 24 configs.
- Reversal: L in {3, 5, 10, 21}, N in {2, 3, 4}: 12 configs.
- Total: 36 trials. The deflated Sharpe ratio and White's Reality Check use
  all 36, not just the family being reported.

## Execution and costs

- Signal at the close of day t, trade at the close of day t+1, earn returns
  from t+2. (Same-close execution is reported only as a sensitivity.)
- Baseline cost: 5 bp one-way on traded notional (1 bp commission, 1 bp
  half-spread, 3 bp slippage). Sensitivity sweep: 0 to 50 bp.
- Uninvested cash earns the T-bill rate. No leverage, no shorting in H1/H2.

## Selection rule

Within each family, the config with the highest net Sharpe on the training
window. Walk-forward: expanding window, re-selected every January, first
test year 2004 (five years of training), last test year 2019.

## What gets evaluated on the holdout

For each family, exactly two things, both fixed here:

1. The single config selected on the full development sample.
2. The walk-forward procedure continued through 2020 to 2026.

## Pass criteria (decided now)

A family "passes" only if all of the following hold:

1. Walk-forward (development) information ratio vs equal weight > 0.
2. Deflated Sharpe ratio of the selected config, against 36 trials, > 0.95.
   It is computed on *active* returns (strategy minus equal weight), because
   any long-only equity portfolio has a positive raw Sharpe; the question is
   whether the selection adds anything over the benchmark.
3. White's Reality Check p-value vs equal weight, over all 36 trials, < 0.05.
4. Holdout information ratio vs equal weight > 0.

Failing is a valid result and will be reported as such.

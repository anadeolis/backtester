# qbt: a small, deliberately honest backtester

A daily backtester for cross-sectional equity strategies, built to make the
usual ways backtests lie (lookahead, ignored costs, overfitting, data
snooping) either impossible or visible.

**Result:** sector momentum and short-term reversal both fail the
pre-registered tests. See [RESEARCH_NOTE.md](RESEARCH_NOTE.md).

## What it guards against

| Failure mode | Guard | Where |
|---|---|---|
| Lookahead bias | Signal at close t, trade at close t+1. Every strategy is checked by truncation and future-poisoning tests, and a deliberately leaky strategy proves the tests can fail. | `engine.py`, `tests/test_lookahead.py` |
| Ignored costs | Commission + half-spread + slippage charged on traded notional against the drifted book. Cost sweep and break-even cost reported. | `engine.py`, `run_research.py` |
| Overfitting | Expanding walk-forward with yearly re-selection; parameter heatmaps; regime splits. | `validation.py` |
| Peeking at the test set | A holdout guarded by a hashed lock file; evaluating a different decision afterwards raises. | `validation.py` |
| Data snooping | Every config is logged automatically; deflated Sharpe ratio and White's Reality Check use all of them. | `metrics.py`, `validation.py` |
| Luck in a single path | Stationary-bootstrap confidence intervals; Newey-West factor regressions. | `metrics.py` |
| Bad data | Validation that reports every fill, drop and >20% move instead of silently fixing them. | `data.py` |

## Layout

```
src/qbt/
  data.py         download, cache, validate
  engine.py       event-ordered daily simulation with costs and drift
  strategies.py   momentum, reversal, equal weight; pre-registered grids
  metrics.py      Sharpe, drawdown, PSR, DSR, bootstrap, Reality Check, Newey-West
  validation.py   trial log, walk-forward, holdout lock
scripts/run_research.py   the full study; writes results/
tests/                    98 tests, including the lookahead suite
PREREGISTRATION.md        rules fixed before any strategy saw real data
RESEARCH_NOTE.md          the write-up
data/                     cached Yahoo Finance prices (so results reproduce)
```

## Run

```bash
pip install -e ".[dev]"
pytest
python scripts/run_research.py            # development sample only
python scripts/run_research.py --holdout  # plus the one-time holdout
```

## Assumptions and limitations

- Daily closes, assumed tradeable at the close. No intraday data.
- Flat cost per unit traded; no market-impact curve, borrow cost or taxes.
- Long-only strategies in the study (the engine supports shorts).
- Yahoo adjusted prices are not point-in-time.
- Cash earns the 13-week T-bill rate.
- The universe (nine sector ETFs that all still exist) was chosen in hindsight.

## Adding a strategy

Subclass `Strategy`, implement `weights(prices)` returning target weights
indexed by decision date (NaN rows mean no rebalance), and add it to the
parametrised lists in `tests/test_lookahead.py`. If it can see the future,
the tests will fail.

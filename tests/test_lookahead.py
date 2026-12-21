"""Lookahead-bias tests.

Two independent checks for every strategy:

1. Truncation: weights decided on day t are identical whether the strategy
   sees the full history or only history up to t.
2. Poisoning: replacing every price after t with random garbage changes
   nothing on or before t.

A deliberately leaky strategy is included to prove the checks can fail.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from qbt.engine import run_backtest
from qbt.strategies import MOMENTUM_GRID, REVERSAL_GRID, EqualWeight, Strategy, _rank_weights


def random_prices(n=900, k=9, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    r = rng.normal(0.0003, 0.012, (n, k))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), idx, [f"A{i}" for i in range(k)])


ALL = MOMENTUM_GRID + REVERSAL_GRID + [EqualWeight()]
ALL += [type(s)(**{**s.__dict__, "long_short": True}) for s in (MOMENTUM_GRID[0], REVERSAL_GRID[0])]


@dataclass(frozen=True)
class LeakyMomentum(Strategy):
    """Ranks on tomorrow's return. Must be caught."""

    def weights(self, prices):
        return _rank_weights(prices.shift(-1) / prices - 1, 3, False)


def truncation_violations(strategy, prices, n_checks=40, seed=0):
    full = strategy.weights(prices)
    rng = np.random.default_rng(seed)
    bad = 0
    for i in rng.choice(np.arange(300, len(prices) - 1), n_checks, replace=False):
        t = prices.index[i]
        part = strategy.weights(prices.loc[:t]).loc[t]
        if not np.allclose(part.to_numpy(), full.loc[t].to_numpy(), equal_nan=True):
            bad += 1
    return bad


def poison_violations(strategy, prices, seed=0):
    rng = np.random.default_rng(seed)
    bad = 0
    for i in (350, 500, 700):
        poisoned = prices.copy()
        poisoned.iloc[i + 1:] = rng.uniform(1, 1000, poisoned.iloc[i + 1:].shape)
        a = strategy.weights(prices).iloc[: i + 1]
        b = strategy.weights(poisoned).iloc[: i + 1]
        if not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True):
            bad += 1
    return bad


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.name)
def test_truncation(strategy):
    assert truncation_violations(strategy, random_prices()) == 0


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.name)
def test_poisoned_future(strategy):
    assert poison_violations(strategy, random_prices()) == 0


def test_detectors_catch_a_leak():
    p = random_prices()
    assert truncation_violations(LeakyMomentum(), p) > 0
    assert poison_violations(LeakyMomentum(), p) > 0


def test_engine_returns_do_not_depend_on_future_prices():
    p = random_prices()
    s = MOMENTUM_GRID[5]
    i = 600
    poisoned = p.copy()
    poisoned.iloc[i + 1:] *= np.random.default_rng(3).uniform(0.5, 2, poisoned.iloc[i + 1:].shape)
    a = run_backtest(p, s.weights(p), cost=5).returns.iloc[: i + 1]
    b = run_backtest(poisoned, s.weights(poisoned), cost=5).returns.iloc[: i + 1]
    pd.testing.assert_series_equal(a, b)


def test_oracle_signal_cannot_capture_the_jump_with_lag():
    """Asset jumps 10% on day d. An oracle that 'knows' on day d-1 only
    profits if it is allowed to trade at the same close (exec_lag=0)."""
    idx = pd.bdate_range("2020-01-01", periods=10)
    p = pd.DataFrame({"A": 100.0, "B": 100.0}, index=idx)
    p.loc[idx[5]:, "A"] = 110.0
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.loc[idx[4]] = [1.0, 0.0]  # decided at close of d-1
    assert run_backtest(p, w, cost=0, exec_lag=0).returns.loc[idx[5]] == pytest.approx(0.10)
    assert run_backtest(p, w, cost=0, exec_lag=1).returns.sum() == pytest.approx(0.0)

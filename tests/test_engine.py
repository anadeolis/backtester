import numpy as np
import pandas as pd
import pytest

from qbt.engine import CostModel, run_backtest
from qbt.strategies import CrossSectionalMomentum


def flat_then_move():
    idx = pd.bdate_range("2021-01-01", periods=6)
    p = pd.DataFrame({"A": [100, 100, 110, 121, 121, 121.0],
                      "B": [50, 50, 50, 45, 45, 45.0]}, index=idx)
    return idx, p


def test_buy_and_hold_matches_asset_return():
    idx, p = flat_then_move()
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.iloc[0] = [1.0, 0.0]
    res = run_backtest(p, w, cost=0, exec_lag=0)
    assert (1 + res.returns).prod() == pytest.approx(1.21)


def test_weights_drift_between_rebalances():
    idx, p = flat_then_move()
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.iloc[0] = [0.5, 0.5]
    res = run_backtest(p, w, cost=0, exec_lag=0)
    # after A +21% and B -10%, the book is no longer 50/50
    a = 0.5 * 1.21 / (0.5 * 1.21 + 0.5 * 0.9)
    assert res.weights.iloc[-1]["A"] == pytest.approx(a)


def test_cost_charged_on_traded_notional():
    idx, p = flat_then_move()
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.iloc[0] = [1.0, 0.0]
    w.iloc[1] = [0.0, 1.0]  # sell all A, buy all B: 200% of NAV traded
    res = run_backtest(p, w, cost=CostModel.flat(10), exec_lag=0)
    assert res.turnover.iloc[0] == pytest.approx(1.0)
    assert res.turnover.iloc[1] == pytest.approx(2.0)
    assert res.costs.iloc[1] == pytest.approx(2.0 * 10 / 1e4)
    assert res.returns.iloc[1] == pytest.approx(-0.002)


def test_zero_cost_net_equals_gross():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=600)
    p = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (600, 6)), 0)), idx, list("abcdef"))
    s = CrossSectionalMomentum(lookback=126, skip=0, top_n=2)
    res = run_backtest(p, s.weights(p), cost=0)
    pd.testing.assert_series_equal(res.returns, res.gross_returns, check_names=False)


def test_higher_costs_never_help():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=600)
    p = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (600, 6)), 0)), idx, list("abcdef"))
    s = CrossSectionalMomentum(lookback=126, skip=0, top_n=2)
    w = s.weights(p)
    navs = [(1 + run_backtest(p, w, cost=c).returns).prod() for c in (0, 5, 20, 50)]
    assert all(a > b for a, b in zip(navs, navs[1:]))


def test_cash_earns_risk_free():
    idx, p = flat_then_move()
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.iloc[0] = [0.0, 0.0]
    rf = pd.Series(0.0001, idx)
    res = run_backtest(p, w, cost=0, rf=rf, exec_lag=0)
    assert res.returns.iloc[1:].to_numpy() == pytest.approx(0.0001)


def test_short_position_profits_when_price_falls():
    idx, p = flat_then_move()
    w = pd.DataFrame(np.nan, idx, p.columns)
    w.iloc[2] = [0.0, -1.0]  # short B before its 10% drop
    res = run_backtest(p, w, cost=0, exec_lag=0)
    assert res.returns.iloc[3] == pytest.approx(0.10)

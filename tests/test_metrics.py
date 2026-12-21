import json

import numpy as np
import pandas as pd
import pytest

from qbt import metrics as m
from qbt.data import validate_prices
from qbt.validation import HoldoutAlreadyUsed, open_holdout


def noise(n=2000, mu=0.0, sd=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sd, n), pd.bdate_range("2000-01-01", periods=n))


def test_sharpe_and_drawdown_basics():
    r = pd.Series([0.1, -0.5, 0.2], pd.bdate_range("2020-01-01", periods=3))
    assert m.max_drawdown(r) == pytest.approx(-0.5)
    assert m.sharpe(noise(mu=0.001), None) > 0


def test_psr_is_about_half_when_sharpe_equals_benchmark():
    r = noise(mu=0.0005)
    sr = r.mean() / r.std(ddof=1)
    assert m.probabilistic_sharpe(r, sr) == pytest.approx(0.5)


def test_expected_max_sharpe_grows_with_trials():
    rng = np.random.default_rng(0)
    e10 = m.expected_max_sharpe(rng.normal(0, 0.02, 10))
    e1000 = m.expected_max_sharpe(rng.normal(0, 0.02, 1000))
    assert 0 < e10 < e1000


def test_expected_max_sharpe_matches_simulation():
    """Best of N pure-noise strategies: formula vs Monte Carlo."""
    rng = np.random.default_rng(1)
    n_trials, T = 50, 1000
    maxes, sds = [], []
    for _ in range(200):
        x = rng.normal(0, 0.01, (T, n_trials))
        srs = x.mean(0) / x.std(0, ddof=1)
        maxes.append(srs.max())
        sds.append(srs.std(ddof=1))
    est = m.expected_max_sharpe(np.full(n_trials, 0.0) + rng.normal(0, np.mean(sds), n_trials))
    assert est == pytest.approx(np.mean(maxes), rel=0.15)


def test_deflated_sharpe_penalises_many_trials():
    r = noise(mu=0.0006, seed=3)
    rng = np.random.default_rng(0)
    few = m.deflated_sharpe(r, rng.normal(0, 0.01, 3))
    many = m.deflated_sharpe(r, rng.normal(0, 0.01, 500))
    assert many < few


def test_bootstrap_ci_contains_point_estimate():
    r = noise(mu=0.0004)
    lo, hi = m.bootstrap_sharpe_ci(r, n_boot=300)
    assert lo < m.sharpe(r) < hi


def test_reality_check_noise_vs_signal():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-01", periods=1500)
    null = pd.DataFrame(rng.normal(0, 0.01, (1500, 20)), idx)
    assert m.whites_reality_check(null, n_boot=300) > 0.05
    strong = null.copy()
    strong[0] += 0.002
    assert m.whites_reality_check(strong, n_boot=300) < 0.05


def test_newey_west_recovers_beta():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-01", periods=3000)
    x = pd.Series(rng.normal(0, 0.01, 3000), idx)
    y = 0.7 * x + pd.Series(rng.normal(0, 0.005, 3000), idx)
    out = m.ols_newey_west(y, x.to_frame("mkt"))
    assert out.loc["mkt", "coef"] == pytest.approx(0.7, abs=0.03)
    assert abs(out.loc["alpha (ann.)", "t"]) < 3


def test_validate_prices_reports_changes():
    idx = pd.bdate_range("2020-01-01", periods=6)
    raw = pd.DataFrame({"A": [np.nan, 1, 1.1, np.nan, 1.2, 2.0],
                        "B": [5, 5, 5, 5, -1, 5.0]}, index=idx)
    px, rep = validate_prices(raw)
    assert px.index[0] == idx[1]  # starts once both trade
    assert rep.filled_cells == 2  # A's gap and B's bad print
    assert any(s == "A" for s, _, _ in rep.flagged_jumps)  # +67% day flagged


def test_holdout_lock(tmp_path):
    lock = tmp_path / "lock.json"
    open_holdout(lock, {"strategy": "X"})
    open_holdout(lock, {"strategy": "X"})  # same decision: fine
    with pytest.raises(HoldoutAlreadyUsed):
        open_holdout(lock, {"strategy": "Y"})
    open_holdout(lock, {"strategy": "Y"}, force=True)
    assert len(json.loads(lock.read_text())["overrides"]) == 1

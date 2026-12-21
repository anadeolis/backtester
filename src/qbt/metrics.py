"""Performance statistics and the statistics that keep them honest.

References
- Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier"
  (probabilistic Sharpe ratio).
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
- Politis & Romano (1994), "The Stationary Bootstrap".
- White (2000), "A Reality Check for Data Snooping".
- Newey & West (1987) HAC standard errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- basics
def ann_return(r: pd.Series) -> float:
    r = r.dropna()
    return float((1 + r).prod() ** (ANN / len(r)) - 1) if len(r) else float("nan")


def ann_vol(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(ANN))


def sharpe(r: pd.Series, rf: pd.Series | None = None) -> float:
    """Annualised Sharpe of excess returns."""
    x = r - rf.reindex(r.index).fillna(0.0) if rf is not None else r
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 0 else float("nan")


def sortino(r: pd.Series, rf: pd.Series | None = None) -> float:
    x = r - rf.reindex(r.index).fillna(0.0) if rf is not None else r
    dd = np.sqrt((np.minimum(x, 0) ** 2).mean())
    return float(x.mean() / dd * np.sqrt(ANN)) if dd > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    nav = (1 + r).cumprod()
    return nav / nav.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def information_ratio(r: pd.Series, bench: pd.Series) -> float:
    a = (r - bench.reindex(r.index)).dropna()
    sd = a.std(ddof=1)
    return float(a.mean() / sd * np.sqrt(ANN)) if sd > 1e-12 else float("nan")


def summary(r: pd.Series, rf: pd.Series | None = None, bench: pd.Series | None = None,
            turnover: float | None = None) -> dict:
    out = {
        "CAGR": ann_return(r),
        "Vol": ann_vol(r),
        "Sharpe": sharpe(r, rf),
        "Sortino": sortino(r, rf),
        "MaxDD": max_drawdown(r),
        "Skew": float(stats.skew(r)),
        "ExKurt": float(stats.kurtosis(r)),
    }
    if bench is not None:
        out["IR vs bench"] = information_ratio(r, bench)
    if turnover is not None:
        out["Turnover/yr"] = turnover
    return out


# ------------------------------------------- Sharpe under multiple testing
def _sr_std(sr: float, n: int, skew: float, kurt: float) -> float:
    """Std. error of a per-period Sharpe estimate under non-normal returns.

    ``kurt`` is *raw* kurtosis (3 for a normal distribution).
    """
    return np.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (n - 1))


def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > sr_benchmark); both per-period (not annualised)."""
    r = r.dropna()
    sr = r.mean() / r.std(ddof=1)
    sk = stats.skew(r)
    ku = stats.kurtosis(r, fisher=False)
    return float(stats.norm.cdf((sr - sr_benchmark) / _sr_std(sr, len(r), sk, ku)))


def expected_max_sharpe(trial_srs: np.ndarray) -> float:
    """E[max Sharpe] across N independent trials with zero true Sharpe.

    Per-period units. Uses the cross-trial variance of the Sharpe estimates,
    which is how Bailey & Lopez de Prado calibrate the null.
    """
    trial_srs = np.asarray(trial_srs, dtype=float)
    n = len(trial_srs)
    if n < 2:
        return 0.0
    sd = trial_srs.std(ddof=1)
    return float(sd * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                       + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(r: pd.Series, trial_srs: np.ndarray) -> float:
    """Probability the selected strategy's true Sharpe beats the best-of-N
    you would expect from pure luck. Above 0.95 is the usual bar."""
    return probabilistic_sharpe(r, expected_max_sharpe(trial_srs))


# ------------------------------------------------------------- bootstrap
def stationary_bootstrap_indices(n: int, n_boot: int, mean_block: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) indices; geometric block lengths keep autocorrelation."""
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    jump = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_sharpe_ci(r: pd.Series, n_boot: int = 2000, mean_block: float = 20,
                        alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = r.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(x), n_boot, mean_block, rng)
    s = x[idx]
    srs = s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(ANN)
    return float(np.quantile(srs, alpha / 2)), float(np.quantile(srs, 1 - alpha / 2))


def whites_reality_check(excess: pd.DataFrame, n_boot: int = 2000, mean_block: float = 20,
                         seed: int = 0) -> float:
    """p-value for H0: no strategy in ``excess`` beats the benchmark.

    ``excess`` holds each trial's daily return minus the benchmark's. The
    same bootstrap draw is applied to every column so the max is taken over
    correlated strategies correctly.
    """
    d = excess.dropna().to_numpy()
    n = d.shape[0]
    mu = d.mean(axis=0)
    v = np.sqrt(n) * mu.max()
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, n_boot, mean_block, rng)
    vb = np.empty(n_boot)
    for b in range(n_boot):
        vb[b] = np.sqrt(n) * (d[idx[b]].mean(axis=0) - mu).max()
    return float((vb >= v).mean())


# ------------------------------------------------- factor regression (HAC)
def ols_newey_west(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """OLS with Newey-West standard errors. Intercept added and annualised."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = df["y"].to_numpy()
    Xv = np.column_stack([np.ones(len(df)), df[X.columns].to_numpy()])
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ yv
    u = yv - Xv @ beta
    Z = Xv * u[:, None]
    S = Z.T @ Z
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Z[l:].T @ Z[:-l]
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    names = ["alpha (ann.)"] + list(X.columns)
    coef = beta.copy()
    coef[0] *= ANN
    se_out = se.copy()
    se_out[0] *= ANN
    return pd.DataFrame({"coef": coef, "t": beta / se}, index=names).assign(se=se_out)

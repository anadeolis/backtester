"""Strategies: functions of *past* prices only, returning target weights.

Every strategy here is written vectorised for speed, which is exactly where
lookahead bugs hide (a stray ``shift(-1)``, a centred rolling window, a
full-sample z-score). ``tests/test_lookahead.py`` therefore checks each one
against a point-in-time replay: the weights decided on day t must be
identical whether the strategy is shown the full history or only data up to
t, and must not move when the future is replaced with garbage.

Rebalance dates are the *first* trading day of each period. Using the last
trading day would require knowing that tomorrow starts a new month, which a
truncated history cannot tell you.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


def period_starts(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Boolean mask: first trading day of each month ('M') or week ('W')."""
    if freq == "M":
        key = index.year * 12 + index.month
    elif freq == "W":
        iso = index.isocalendar()
        key = (iso.year * 100 + iso.week).to_numpy()
    else:
        raise ValueError(freq)
    key = np.asarray(key)
    mask = np.ones(len(index), dtype=bool)
    mask[1:] = key[1:] != key[:-1]
    mask[0] = False  # no history yet on the first day
    return mask


def _rank_weights(score: pd.DataFrame, top_n: int, long_short: bool) -> pd.DataFrame:
    """Equal-weight the top_n scores (and short the bottom_n if long_short)."""
    valid = score.notna().sum(axis=1) >= (2 * top_n if long_short else top_n)
    rk_hi = score.rank(axis=1, ascending=False, method="first")
    w = (rk_hi <= top_n).astype(float) / top_n
    if long_short:
        rk_lo = score.rank(axis=1, ascending=True, method="first")
        w = w - (rk_lo <= top_n).astype(float) / top_n
    w[~valid] = np.nan
    return w


@dataclass(frozen=True)
class Strategy:
    def weights(self, prices: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    @property
    def name(self) -> str:
        args = ",".join(f"{k}={v}" for k, v in asdict(self).items())
        return f"{type(self).__name__}({args})"


@dataclass(frozen=True)
class CrossSectionalMomentum(Strategy):
    """Jegadeesh-Titman / Moskowitz-Grinblatt style sector momentum.

    Score = total return from t-lookback to t-skip. Skipping the most recent
    month avoids the well-documented one-month reversal. Rebalanced monthly.
    """

    lookback: int = 252
    skip: int = 21
    top_n: int = 3
    long_short: bool = False

    def weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        score = prices.shift(self.skip) / prices.shift(self.lookback) - 1.0
        w = _rank_weights(score, self.top_n, self.long_short)
        w[~period_starts(prices.index, "M")] = np.nan
        return w


@dataclass(frozen=True)
class ShortTermReversal(Strategy):
    """Short-horizon mean reversion: buy the recent losers.

    Score = minus the total return over the last ``lookback`` days, so the
    biggest recent losers rank highest. Rebalanced weekly.
    """

    lookback: int = 5
    top_n: int = 3
    long_short: bool = False

    def weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        score = -(prices / prices.shift(self.lookback) - 1.0)
        w = _rank_weights(score, self.top_n, self.long_short)
        w[~period_starts(prices.index, "W")] = np.nan
        return w


@dataclass(frozen=True)
class EqualWeight(Strategy):
    """Benchmark: equal weight in every asset, rebalanced monthly."""

    def weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        w = pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
        w[~period_starts(prices.index, "M")] = np.nan
        return w


# Pre-registered search spaces (see PREREGISTRATION.md). Every point is a
# "trial" and counts towards the multiple-testing correction.
MOMENTUM_GRID = [
    CrossSectionalMomentum(lookback=lb, skip=sk, top_n=n)
    for lb in (63, 126, 189, 252)
    for sk in (0, 21)
    for n in (2, 3, 4)
]
REVERSAL_GRID = [
    ShortTermReversal(lookback=lb, top_n=n)
    for lb in (3, 5, 10, 21)
    for n in (2, 3, 4)
]

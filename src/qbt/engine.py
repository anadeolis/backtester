"""Event-ordered daily backtest engine.

Timing convention (the single most important thing in this file):

    close of day t      strategy sees prices up to and including t,
                        and emits target weights w_t
    close of day t+lag  the trade is executed at that close, paying costs
    day t+lag+1 onward  the new weights earn returns

With the default ``exec_lag=1`` the signal is computed after the close and
the trade happens at the *next* close, so nothing about day t+1 can leak
into the decision. ``exec_lag=0`` (trade at the same close the signal used)
is available only to measure how much that optimistic assumption is worth.

Between rebalances weights drift with prices, so turnover (and therefore
cost) is measured against the drifted book, not against the last target.
Uninvested weight sits in cash and earns the risk-free rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    """One-way cost in basis points of traded notional.

    commission + half the bid-ask spread + market-impact slippage. For the
    sector SPDRs the quoted spread is roughly 1 bp, so the 5 bp default is
    deliberately conservative; results are always also shown on a sweep.
    """

    commission_bps: float = 1.0
    half_spread_bps: float = 1.0
    slippage_bps: float = 3.0

    @property
    def total_bps(self) -> float:
        return self.commission_bps + self.half_spread_bps + self.slippage_bps

    @classmethod
    def flat(cls, bps: float) -> "CostModel":
        return cls(commission_bps=0.0, half_spread_bps=0.0, slippage_bps=bps)


@dataclass
class BacktestResult:
    returns: pd.Series  # net daily returns
    gross_returns: pd.Series
    weights: pd.DataFrame  # end-of-day holdings after any trade
    turnover: pd.Series  # traded notional (buys + sells) as a fraction of NAV, per day
    costs: pd.Series  # cost as a fraction of NAV per day

    @property
    def annual_turnover(self) -> float:
        years = len(self.turnover) / 252
        return float(self.turnover.sum() / years) if years else float("nan")


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost: CostModel | float = CostModel(),
    rf: pd.Series | None = None,
    exec_lag: int = 1,
) -> BacktestResult:
    """Simulate holding ``target_weights``.

    ``target_weights`` rows are decisions made at that date's close; rows that
    are all-NaN mean "no rebalance today". Weights may be negative (shorts)
    and need not sum to one (the remainder is cash).
    """
    if exec_lag < 0:
        raise ValueError("exec_lag must be >= 0")
    if isinstance(cost, (int, float)):
        cost = CostModel.flat(float(cost))
    c = cost.total_bps / 1e4

    prices = prices.sort_index()
    tw = target_weights.reindex(index=prices.index, columns=prices.columns)
    # Shift decisions forward to the day they can actually be traded.
    decided = tw.notna().any(axis=1)
    trade = tw.shift(exec_lag)
    trade_day = decided.shift(exec_lag, fill_value=False).to_numpy()
    trade_w = trade.fillna(0.0).to_numpy()

    r = prices.pct_change().fillna(0.0).to_numpy()
    rf_arr = (rf.reindex(prices.index).fillna(0.0).to_numpy() if rf is not None
              else np.zeros(len(prices)))

    n, k = r.shape
    w = np.zeros(k)
    gross = np.zeros(n)
    net = np.zeros(n)
    to = np.zeros(n)
    cst = np.zeros(n)
    hold = np.zeros((n, k))
    for t in range(n):
        # 1) today's market move on yesterday's book
        cash = 1.0 - w.sum()
        g = float(w @ r[t] + cash * rf_arr[t])
        gross[t] = g
        if 1.0 + g > 0:
            w = w * (1.0 + r[t]) / (1.0 + g)
        # 2) trade at today's close, if a decision is due
        if trade_day[t]:
            tgt = trade_w[t]
            to[t] = np.abs(tgt - w).sum()  # traded notional / NAV
            cst[t] = to[t] * c
            w = tgt.copy()
        net[t] = (1.0 + g) * (1.0 - cst[t]) - 1.0
        hold[t] = w

    idx = prices.index
    return BacktestResult(
        returns=pd.Series(net, idx, name="net"),
        gross_returns=pd.Series(gross, idx, name="gross"),
        weights=pd.DataFrame(hold, idx, prices.columns),
        turnover=pd.Series(to, idx, name="turnover"),
        costs=pd.Series(cst, idx, name="cost"),
    )

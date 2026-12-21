"""Out-of-sample discipline: walk-forward selection, trial log, holdout lock."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .engine import CostModel, run_backtest
from .strategies import Strategy


@dataclass
class TrialLog:
    """Every configuration ever evaluated on the development sample.

    The deflated Sharpe ratio needs the *number* of trials and the spread
    of their Sharpe ratios. Logging inside the evaluation function means a
    trial cannot be run without being counted.
    """

    returns: dict[str, pd.Series] = field(default_factory=dict)

    def record(self, name: str, r: pd.Series) -> None:
        self.returns[name] = r

    @property
    def n(self) -> int:
        return len(self.returns)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.returns)

    def per_period_sharpes(self, rf: pd.Series) -> np.ndarray:
        df = self.frame().sub(rf.reindex(self.frame().index).fillna(0.0), axis=0)
        return (df.mean() / df.std(ddof=1)).to_numpy()


def evaluate(strategy: Strategy, prices: pd.DataFrame, cost: CostModel, rf: pd.Series,
             log: TrialLog | None = None, exec_lag: int = 1):
    res = run_backtest(prices, strategy.weights(prices), cost=cost, rf=rf, exec_lag=exec_lag)
    if log is not None:
        log.record(strategy.name, res.returns)
    return res


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    selections: pd.DataFrame  # one row per fold: train end, chosen config, IS Sharpe, OOS Sharpe


def walk_forward(grid: list[Strategy], prices: pd.DataFrame, cost: CostModel, rf: pd.Series,
                 first_test_year: int, last_test_year: int, warmup_days: int = 252,
                 log: TrialLog | None = None) -> WalkForwardResult:
    """Expanding-window walk-forward with yearly re-selection.

    Each config is backtested once over the whole development sample. That
    is safe because every strategy is causal (tested), so returns up to date
    T do not depend on prices after T. For each test year we pick the config
    with the best net Sharpe on all data *before* that year, then record its
    returns for that year only. The stitched test years are genuinely
    out-of-sample for the selection step.
    """
    res = {s.name: evaluate(s, prices, cost, rf, log) for s in grid}
    allr = pd.DataFrame({k: v.returns for k, v in res.items()})
    start = prices.index[warmup_days]
    c = cost.total_bps / 1e4
    pieces, rows = [], []
    prev = None
    for year in range(first_test_year, last_test_year + 1):
        train = allr.loc[start: f"{year - 1}-12-31"]
        test = allr.loc[f"{year}-01-01": f"{year}-12-31"]
        if test.empty:
            continue
        rf_tr = rf.reindex(train.index)
        is_sr = train.sub(rf_tr, axis=0).pipe(lambda d: d.mean() / d.std(ddof=1) * np.sqrt(252))
        best = is_sr.idxmax()
        piece = test[best].copy()
        if prev is not None and prev != best:
            # Switching configs means moving from the old book to the new one.
            last = train.index[-1]
            switch = float((res[best].weights.loc[last] - res[prev].weights.loc[last]).abs().sum())
            piece.iloc[0] = (1 + piece.iloc[0]) * (1 - switch * c) - 1
        prev = best
        pieces.append(piece)
        rows.append({"test_year": year, "selected": best, "IS Sharpe": is_sr[best],
                     "OOS Sharpe": metrics.sharpe(test[best], rf)})
    return WalkForwardResult(pd.concat(pieces).rename("walk_forward"), pd.DataFrame(rows))


# ------------------------------------------------------------- holdout lock
class HoldoutAlreadyUsed(RuntimeError):
    pass


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def open_holdout(lock_path: Path, decision: dict, force: bool = False) -> None:
    """Record, before looking, what will be evaluated on the holdout.

    The first call writes the lock. Any later call with a *different*
    decision raises, because that would be choosing the strategy after
    seeing holdout results. Re-running the identical decision is allowed
    (results are deterministic), and so is ``force=True``, which is logged.
    """
    digest = _digest(decision)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["digest"] == digest:
            return
        if not force:
            raise HoldoutAlreadyUsed(
                f"Holdout already opened on {lock['opened_utc']} for a different decision "
                f"({lock['decision']}). Refusing to evaluate {decision}.")
        lock.setdefault("overrides", []).append(
            {"utc": datetime.now(timezone.utc).isoformat(), "decision": decision})
        lock_path.write_text(json.dumps(lock, indent=2, default=str))
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({
        "opened_utc": datetime.now(timezone.utc).isoformat(),
        "digest": digest,
        "decision": decision,
    }, indent=2, default=str))

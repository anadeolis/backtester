"""Price data: download, cache, validate.

Everything downstream consumes a wide DataFrame of *total-return* prices
(dividend- and split-adjusted closes), indexed by trading date, one column
per ticker. Raw downloads are cached to CSV so every result in the repo is
reproducible from the committed data, not from whatever the vendor serves
on the day you rerun it.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# The nine original Select Sector SPDRs, all trading since Dec 1998.
# XLC (2018) and XLRE (2015) are excluded on purpose: adding assets midway
# changes the cross-section and makes early and late results incomparable.
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
BENCHMARK = "SPY"
RISK_FREE = "^IRX"  # 13-week T-bill yield, annualised percent

_YAHOO = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
    "&includeAdjustedClose=true"
)


def _fetch_yahoo(sym: str, start: str = "1998-12-01") -> pd.DataFrame:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(time.time())
    url = _YAHOO.format(sym=urllib.parse.quote(sym), p1=p1, p2=p2)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    res = payload["chart"]["result"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    quote = res["indicators"]["quote"][0]
    out = pd.DataFrame({"close": quote["close"]}, index=idx)
    adj = res["indicators"].get("adjclose")
    out["adjclose"] = adj[0]["adjclose"] if adj else out["close"]
    out.index.name = "date"
    return out[~out.index.duplicated(keep="last")].sort_index()


def download(symbols: list[str], cache_dir: Path, start: str = "1998-12-01") -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        df = _fetch_yahoo(sym, start)
        df.to_csv(cache_dir / f"{sym.replace('^', '_')}.csv")


def load_csv(sym: str, cache_dir: Path) -> pd.DataFrame:
    path = cache_dir / f"{sym.replace('^', '_')}.csv"
    return pd.read_csv(path, index_col="date", parse_dates=True)


@dataclass
class DataReport:
    """What validation found. Printed in the research note, not swallowed."""

    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    n_days: int = 0
    dropped_rows: int = 0
    filled_cells: int = 0
    flagged_jumps: list[tuple[str, str, float]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{self.n_days} trading days, {self.start:%Y-%m-%d} to {self.end:%Y-%m-%d}",
            f"rows dropped (not all tickers trading): {self.dropped_rows}",
            f"single-day gaps forward-filled: {self.filled_cells}",
            f"daily moves over 20% flagged for review: {len(self.flagged_jumps)}",
        ]
        for sym, d, r in self.flagged_jumps:
            lines.append(f"  {sym} {d} {r:+.1%}")
        return "\n".join(lines)


def validate_prices(raw: pd.DataFrame, jump_threshold: float = 0.20) -> tuple[pd.DataFrame, DataReport]:
    """Clean a wide price panel and report everything that was changed.

    Rules: sort and de-duplicate dates; non-positive prices become missing;
    keep only dates where every ticker has started trading; forward-fill at
    most one missing day (a vendor gap, never a delisting); then drop any
    row that is still incomplete. Large daily moves are flagged, not edited.
    """
    rep = DataReport()
    px = raw.sort_index()
    px = px[~px.index.duplicated(keep="last")]
    px = px.where(px > 0)
    first_full = px.apply(lambda s: s.first_valid_index()).max()
    px = px.loc[first_full:]
    before = px.isna().sum().sum()
    px = px.ffill(limit=1)
    rep.filled_cells = int(before - px.isna().sum().sum())
    n0 = len(px)
    px = px.dropna()
    rep.dropped_rows = n0 - len(px)
    rets = px.pct_change()
    big = rets.abs() > jump_threshold
    for d, sym in zip(*np.where(big.values)):
        rep.flagged_jumps.append((px.columns[sym], f"{px.index[d]:%Y-%m-%d}", float(rets.iat[d, sym])))
    rep.start, rep.end, rep.n_days = px.index[0], px.index[-1], len(px)
    return px, rep


def load_universe(cache_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, DataReport]:
    """Return (sector prices, SPY prices, daily risk-free rate, report)."""
    adj = {s: load_csv(s, cache_dir)["adjclose"] for s in SECTORS + [BENCHMARK]}
    panel, rep = validate_prices(pd.DataFrame(adj))
    rf_path = cache_dir / f"{RISK_FREE.replace('^', '_')}.csv"
    if rf_path.exists():
        y = load_csv(RISK_FREE, cache_dir)["close"].reindex(panel.index).ffill() / 100.0
        rf = (1 + y.fillna(0.0)) ** (1 / 252) - 1
    else:
        rf = pd.Series(0.0, index=panel.index)
    return panel[SECTORS], panel[BENCHMARK], rf.rename("rf"), rep

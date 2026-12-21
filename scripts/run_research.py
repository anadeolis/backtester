"""Run the pre-registered study.

    python scripts/run_research.py              # development sample only
    python scripts/run_research.py --holdout    # also the one-time holdout

Everything is deterministic (fixed bootstrap seeds, cached data), so a rerun
reproduces every number in RESEARCH_NOTE.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from qbt import metrics as m
from qbt.data import load_universe
from qbt.engine import CostModel, run_backtest
from qbt.strategies import MOMENTUM_GRID, REVERSAL_GRID, EqualWeight
from qbt.validation import TrialLog, evaluate, open_holdout, walk_forward

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
FIG = OUT / "figures"
END = "2026-12-17"
DEV_END = "2019-12-31"
HOLDOUT_START = "2020-01-01"
FIRST_TEST, LAST_TEST = 2004, 2019
WARMUP = 252
BASE_COST = CostModel()  # 5 bp one-way
FAMILIES = {"Momentum": MOMENTUM_GRID, "Reversal": REVERSAL_GRID}

# validated default palette (dataviz skill), light mode
C_STRAT, C_BENCH, C_ALT, INK, INK2, GRID = "#257de0", "#8a8a8a", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "lines.linewidth": 1.6,
})


def ir_ci(active: pd.Series) -> tuple[float, float]:
    return m.bootstrap_sharpe_ci(active, n_boot=2000, mean_block=20, seed=7)


def stat_block(r, rf, bench, turnover=None):
    s = m.summary(r, rf, bench, turnover)
    act = r - bench.reindex(r.index)
    s["IR 95% CI"] = list(ir_ci(act)) if act.std() > 1e-12 else [float("nan")] * 2
    return s


def break_even_cost(strategy, prices, rf, bench, lo=0.0, hi=200.0) -> float:
    """One-way cost (bp) at which the information ratio vs bench hits zero."""
    w = strategy.weights(prices)

    def ir(c):
        r = run_backtest(prices, w, cost=c, rf=rf).returns.iloc[WARMUP:]
        return m.information_ratio(r, bench)

    if ir(lo) <= 0:
        return 0.0
    if ir(hi) > 0:
        return float("inf")
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ir(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def main(run_holdout: bool) -> None:
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    prices_all, spy_all, rf_all, rep = load_universe(DATA)
    prices_all, spy_all, rf_all = (x.loc[:END] for x in (prices_all, spy_all, rf_all))
    dev = prices_all.loc[:DEV_END]
    rf = rf_all.loc[:DEV_END]
    results: dict = {"data": rep.summary(), "n_trials": None, "families": {}}

    bench_res = run_backtest(dev, EqualWeight().weights(dev), BASE_COST, rf)
    bench = bench_res.returns.iloc[WARMUP:]

    # ---------------------------------------------------------------- trials
    log = TrialLog()
    wf = {f: walk_forward(g, dev, BASE_COST, rf, FIRST_TEST, LAST_TEST, WARMUP, log)
          for f, g in FAMILIES.items()}
    trials = log.frame().iloc[WARMUP:]
    results["n_trials"] = log.n
    active_trials = trials.sub(bench, axis=0)
    trial_active_srs = (active_trials.mean() / active_trials.std(ddof=1)).to_numpy()
    rc_p = m.whites_reality_check(active_trials, n_boot=2000, mean_block=20, seed=11)
    results["reality_check_p_all_trials"] = rc_p
    trial_table = pd.DataFrame({
        "Sharpe": [m.sharpe(trials[c], rf) for c in trials],
        "IR vs EW": [m.information_ratio(trials[c], bench) for c in trials],
    }, index=trials.columns)
    trial_table.to_csv(OUT / "dev_all_trials.csv")

    eq = {"Equal weight (benchmark)": stat_block(bench, rf, bench, bench_res.annual_turnover)}
    selected = {}
    for fam, grid in FAMILIES.items():
        fam_names = [s.name for s in grid]
        best = trial_table.loc[fam_names, "Sharpe"].idxmax()
        strat = next(s for s in grid if s.name == best)
        selected[fam] = strat
        res = evaluate(strat, dev, BASE_COST, rf)
        r = res.returns.iloc[WARMUP:]
        act = r - bench
        wfr = wf[fam].oos_returns
        bench_wf = bench.reindex(wfr.index)

        # costs, execution lag, sub-periods, factor exposure
        sweep = {}
        for bps in (0, 2, 5, 10, 20, 30, 50):
            rr = run_backtest(dev, strat.weights(dev), bps, rf).returns.iloc[WARMUP:]
            sweep[bps] = {"Sharpe": m.sharpe(rr, rf), "IR vs EW": m.information_ratio(rr, bench)}
        lag = {}
        for L in (0, 1, 2):
            rr = run_backtest(dev, strat.weights(dev), BASE_COST, rf, exec_lag=L).returns.iloc[WARMUP:]
            lag[L] = {"Sharpe": m.sharpe(rr, rf), "IR vs EW": m.information_ratio(rr, bench)}
        regimes = {"1999-2002 dot-com bust": ("1999", "2002"), "2003-2007 expansion": ("2003", "2007"),
                   "2008-2009 GFC": ("2008", "2009"), "2010-2019 bull market": ("2010", "2019")}
        sub = {k: {"IR vs EW": m.information_ratio(r.loc[a:b], bench.loc[a:b]),
                   "Active ret (ann.)": float(act.loc[a:b].mean() * 252)}
               for k, (a, b) in regimes.items()}
        mkt = (spy_all.pct_change().reindex(r.index) - rf.reindex(r.index)).rename("Market (SPY - rf)")
        ew_ex = (bench - rf.reindex(bench.index)).rename("EW sectors - rf")
        f1 = m.ols_newey_west(r - rf.reindex(r.index), mkt.to_frame())
        f2 = m.ols_newey_west(act, mkt.to_frame())

        results["families"][fam] = {
            "selected": best,
            "full_dev": stat_block(r, rf, bench, res.annual_turnover),
            "walk_forward": stat_block(wfr, rf, bench_wf),
            "walk_forward_selections": wf[fam].selections.to_dict("records"),
            "psr_active_vs_0": m.probabilistic_sharpe(act, 0.0),
            "expected_max_active_sr_ann": m.expected_max_sharpe(trial_active_srs) * np.sqrt(252),
            "deflated_sharpe_active": m.deflated_sharpe(act, trial_active_srs),
            "break_even_cost_bp": break_even_cost(strat, dev, rf, bench),
            "cost_sweep": sweep,
            "exec_lag": lag,
            "regimes": sub,
            "factor_excess_on_market": f1.round(4).to_dict("index"),
            "factor_active_on_market": f2.round(4).to_dict("index"),
        }
        eq[f"{fam}: {best}"] = results["families"][fam]["full_dev"]
        eq[f"{fam}: walk-forward"] = results["families"][fam]["walk_forward"]

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    start = wf["Momentum"].oos_returns.index[0]
    b = (1 + bench.loc[start:]).cumprod()
    for fam, col in (("Momentum", C_STRAT), ("Reversal", C_ALT)):
        nav = (1 + wf[fam].oos_returns).cumprod()
        ax.plot(nav.index, nav, color=col)
        ax.annotate(f"{fam} (walk-forward)", (nav.index[-1], nav.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK, va="center", fontsize=8)
    ax.plot(b.index, b, color=C_BENCH)
    ax.annotate("Equal weight", (b.index[-1], b.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                color=INK, va="center", fontsize=8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Development sample, out-of-sample years only (2004-2019), net of 5 bp costs")
    ax.set_ylabel("Growth of $1 (log)")
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    fig.savefig(FIG / "dev_walk_forward.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for fam, col in (("Momentum", C_STRAT), ("Reversal", C_ALT)):
        sw = results["families"][fam]["cost_sweep"]
        xs = list(sw)
        ys = [sw[x]["IR vs EW"] for x in xs]
        ax.plot(xs, ys, color=col, marker="o", markersize=4)
        ax.annotate(fam, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=8, va="center")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(5, color=GRID, linewidth=1, linestyle="--")
    ax.text(5.5, ax.get_ylim()[1] * 0.9, "baseline 5 bp", color=INK2, fontsize=8)
    ax.set_xlabel("One-way cost (bp of traded notional)")
    ax.set_ylabel("Information ratio vs equal weight")
    ax.set_title("Selected configs: edge vs transaction cost (development)")
    fig.tight_layout()
    fig.subplots_adjust(right=0.85)
    fig.savefig(FIG / "cost_sensitivity.png")
    plt.close(fig)

    def heat(ax, tab, title, xlabel, ylabel):
        vmax = max(abs(np.nanmin(tab.values)), abs(np.nanmax(tab.values)))
        im = ax.imshow(tab.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(tab.shape[1]), tab.columns)
        ax.set_yticks(range(tab.shape[0]), tab.index)
        ax.grid(False)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * vmax else INK)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return im

    ir = trial_table["IR vs EW"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, sk in zip(axes[:2], (0, 21)):
        tab = pd.DataFrame({n: [ir[f"CrossSectionalMomentum(lookback={lb},skip={sk},top_n={n},long_short=False)"]
                                for lb in (63, 126, 189, 252)] for n in (2, 3, 4)}, index=[63, 126, 189, 252])
        heat(ax, tab, f"Momentum IR, skip={sk}d", "top N sectors", "lookback (days)")
    tab = pd.DataFrame({n: [ir[f"ShortTermReversal(lookback={lb},top_n={n},long_short=False)"]
                            for lb in (3, 5, 10, 21)] for n in (2, 3, 4)}, index=[3, 5, 10, 21])
    heat(axes[2], tab, "Reversal IR", "bottom N sectors", "lookback (days)")
    fig.suptitle("Parameter sensitivity: information ratio vs equal weight, development sample, net of 5 bp",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "parameter_heatmaps.png")
    plt.close(fig)

    pd.DataFrame(eq).T.to_csv(OUT / "dev_summary.csv")

    # ---------------------------------------------------------------- holdout
    if run_holdout:
        decision = {fam: {"fixed_config": s.name, "walk_forward": "expanding, yearly, max IS Sharpe"}
                    for fam, s in selected.items()}
        decision["holdout"] = [HOLDOUT_START, END]
        decision["cost_bps"] = BASE_COST.total_bps
        open_holdout(OUT / "holdout_lock.json", decision)

        full = prices_all
        b_full = run_backtest(full, EqualWeight().weights(full), BASE_COST, rf_all).returns
        hb = b_full.loc[HOLDOUT_START:]
        spy_h = spy_all.pct_change().loc[HOLDOUT_START:]
        hold = {"Equal weight (benchmark)": stat_block(hb, rf_all, hb),
                "SPY": stat_block(spy_h, rf_all, hb)}
        navs = {}
        for fam, strat in selected.items():
            r = evaluate(strat, full, BASE_COST, rf_all).returns.loc[HOLDOUT_START:]
            wff = walk_forward(FAMILIES[fam], full, BASE_COST, rf_all, FIRST_TEST, int(END[:4]), WARMUP)
            rw = wff.oos_returns.loc[HOLDOUT_START:]
            hold[f"{fam}: {strat.name}"] = stat_block(r, rf_all, hb)
            hold[f"{fam}: walk-forward"] = stat_block(rw, rf_all, hb)
            results["families"][fam]["holdout_walk_forward_selections"] = (
                wff.selections[wff.selections.test_year >= 2020].to_dict("records"))
            navs[fam] = (1 + r).cumprod()
        results["holdout"] = hold
        pd.DataFrame(hold).T.to_csv(OUT / "holdout_summary.csv")

        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        bn = (1 + hb).cumprod()
        for lbl, nav, col in (("Momentum", navs["Momentum"], C_STRAT), ("Reversal", navs["Reversal"], C_ALT),
                              ("Equal weight", bn, C_BENCH)):
            ax.plot(nav.index, nav, color=col)
            ax.annotate(lbl, (nav.index[-1], nav.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK, va="center", fontsize=8)
        ax.set_title("Holdout 2020-2026 (evaluated once), selected configs, net of 5 bp")
        ax.set_ylabel("Growth of $1")
        fig.tight_layout()
        fig.subplots_adjust(right=0.82)
        fig.savefig(FIG / "holdout.png")
        plt.close(fig)

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=1, default=float)[:20000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="evaluate the one-time holdout")
    main(ap.parse_args().holdout)

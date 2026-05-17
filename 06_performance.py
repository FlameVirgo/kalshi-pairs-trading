"""
06_performance.py — Full performance metrics and all visualizations.

Sections 7 & 8 of the spec.

Usage:
    python 06_performance.py

Reads:  results/backtest_results.csv
        results/trade_log.csv
        results/backtest_summary.json
        results/spread_zscore.csv
Saves:  results/performance_summary.txt
        plot_cumulative_pnl.png
        plot_drawdown.png
        plot_trade_distribution.png
        plot_monthly_returns.png
        plot_mc_sharpe.png
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)
plt.style.use(cfg.PLOT_STYLE)
RD = cfg.RESULTS_DIR


# ── Data Loading ───────────────────────────────────────────────────────────────

def _load() -> tuple:
    eq     = pd.read_csv(RD / "backtest_results.csv", index_col=0, parse_dates=True)
    trades = pd.read_csv(RD / "trade_log.csv")
    summ_path = RD / "backtest_summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    sz   = pd.read_csv(RD / "spread_zscore.csv", index_col=0, parse_dates=True)
    return eq, trades, summ, sz


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Performance Metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(eq: pd.DataFrame, trades: pd.DataFrame, split_date: str = None) -> dict:
    pnl_series  = eq["cum_pnl"]
    pnl_diff    = pnl_series.diff().dropna()
    n_hours     = len(pnl_diff)
    n_years     = n_hours / cfg.HOURS_PER_YEAR
    ann_factor  = np.sqrt(cfg.HOURS_PER_YEAR)

    # 7.1 Returns
    total_net_return = float(pnl_series.iloc[-1])
    ann_return = total_net_return / max(n_years, 1e-6)
    ann_vol    = float(pnl_diff.std() * ann_factor)

    # 7.2 Risk
    peak    = pnl_series.cummax()
    dd      = pnl_series - peak
    mdd     = float(dd.min())

    # MDD duration
    in_dd    = dd < 0
    dd_durs  = []
    dur      = 0
    for v in in_dd:
        dur = dur + 1 if v else 0
        dd_durs.append(dur)
    mdd_dur_h = max(dd_durs) if dd_durs else 0

    # VaR / CVaR (historical)
    var_95  = float(np.percentile(pnl_diff, 5))
    var_99  = float(np.percentile(pnl_diff, 1))
    cvar_95 = float(pnl_diff[pnl_diff <= var_95].mean())

    # 7.3 Risk-adjusted
    rf_hourly = cfg.RISK_FREE_RATE / cfg.HOURS_PER_YEAR
    excess    = pnl_diff - rf_hourly
    sharpe    = float((excess.mean() / pnl_diff.std()) * ann_factor) if pnl_diff.std() > 0 else 0.0
    downside  = pnl_diff[pnl_diff < 0].std()
    sortino   = float((pnl_diff.mean() / downside) * ann_factor) if downside > 0 else 0.0
    calmar    = ann_return / abs(mdd) if mdd < 0 else np.nan

    # Benchmark: 50/50 portfolio (held static)
    # We don't have benchmark equity curve here, so IR is omitted with a note.

    # 7.4 Trade-level
    n_trades  = len(trades)
    if n_trades > 0 and "net_pnl" in trades.columns:
        wins      = trades[trades["net_pnl"] > 0]
        losses    = trades[trades["net_pnl"] <= 0]
        win_rate  = len(wins) / n_trades
        avg_win   = float(wins["net_pnl"].mean()) if len(wins) else 0.0
        avg_loss  = float(losses["net_pnl"].mean()) if len(losses) else 0.0
        profit_factor = (
            float(wins["net_pnl"].sum() / abs(losses["net_pnl"].sum()))
            if len(losses) and losses["net_pnl"].sum() != 0 else np.nan
        )
        avg_hold  = float(trades["hold_hours"].mean()) if "hold_hours" in trades.columns else np.nan
        avg_gross = float(trades["gross_pnl"].mean()) if "gross_pnl" in trades.columns else np.nan
        avg_net   = float(trades["net_pnl"].mean())
        max_win   = float(trades["net_pnl"].max())
        max_loss  = float(trades["net_pnl"].min())
    else:
        win_rate = avg_win = avg_loss = profit_factor = avg_hold = avg_gross = avg_net = max_win = max_loss = np.nan
        wins = losses = pd.DataFrame()

    return {
        "n_hours":         n_hours,
        "n_years":         round(n_years, 2),
        "total_net_pnl":   round(total_net_return, 4),
        "ann_return":      round(ann_return, 4),
        "ann_vol":         round(ann_vol, 4),
        "sharpe":          round(sharpe, 4),
        "sortino":         round(sortino, 4),
        "calmar":          round(float(calmar), 4) if not np.isnan(calmar) else None,
        "mdd":             round(mdd, 4),
        "mdd_duration_h":  mdd_dur_h,
        "var_95":          round(var_95, 4),
        "var_99":          round(var_99, 4),
        "cvar_95":         round(cvar_95, 4),
        "n_trades":        n_trades,
        "win_rate":        round(float(win_rate), 4) if not np.isnan(win_rate) else None,
        "avg_win":         round(avg_win, 4),
        "avg_loss":        round(avg_loss, 4),
        "profit_factor":   round(float(profit_factor), 3) if not np.isnan(profit_factor) else None,
        "avg_hold_hours":  round(avg_hold, 1) if not np.isnan(avg_hold) else None,
        "avg_gross_pnl":   round(avg_gross, 4) if not np.isnan(avg_gross) else None,
        "avg_net_pnl":     round(avg_net, 4),
        "max_win":         round(max_win, 4),
        "max_loss":        round(max_loss, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.5 — Regime Analysis
# ══════════════════════════════════════════════════════════════════════════════

def regime_analysis(trades: pd.DataFrame, break_date: str = None) -> dict:
    if trades.empty or "net_pnl" not in trades.columns:
        return {}

    results = {}

    # By direction
    for direction in ["long", "short"]:
        sub = trades[trades.get("direction", pd.Series()) == direction]
        if len(sub) > 0:
            wins = (sub["net_pnl"] > 0).sum()
            results[f"win_rate_{direction}"] = round(wins / len(sub), 3)
            results[f"avg_pnl_{direction}"]  = round(float(sub["net_pnl"].mean()), 4)
            results[f"n_{direction}"]         = len(sub)

    # By pre/post structural break
    if break_date and "exit_time" in trades.columns:
        bd = pd.Timestamp(break_date)
        trades["exit_time"] = pd.to_datetime(trades["exit_time"])
        pre  = trades[trades["exit_time"] < bd]
        post = trades[trades["exit_time"] >= bd]
        for label, sub in [("pre_break", pre), ("post_break", post)]:
            if len(sub) > 0:
                results[f"win_rate_{label}"] = round((sub["net_pnl"] > 0).mean(), 3)
                results[f"avg_pnl_{label}"]  = round(float(sub["net_pnl"].mean()), 4)
                results[f"n_{label}"]         = len(sub)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Visualizations
# ══════════════════════════════════════════════════════════════════════════════

def plot_cumulative_pnl(eq: pd.DataFrame, split_date: str = None):
    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.plot(eq.index, eq["cum_pnl"], color="#1f77b4", linewidth=1.0, label="Net P&L")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    if split_date:
        ax.axvline(pd.Timestamp(split_date), color="red", linestyle="--", linewidth=1.0,
                   label=f"IS/OOS split {split_date}")
    ax.fill_between(eq.index, eq["cum_pnl"], 0, where=eq["cum_pnl"] >= 0,
                    alpha=0.15, color="green")
    ax.fill_between(eq.index, eq["cum_pnl"], 0, where=eq["cum_pnl"] < 0,
                    alpha=0.15, color="red")
    ax.set_title("Cumulative Net P&L — Kalshi NEWSOM/AOC Pairs Trade")
    ax.set_ylabel("Cumulative Net P&L ($)")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_cumulative_pnl.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


def plot_drawdown(eq: pd.DataFrame, split_date: str = None):
    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.fill_between(eq.index, eq["drawdown"], 0, color="#d62728", alpha=0.6, label="Drawdown")
    ax.plot(eq.index, eq["drawdown"], color="#d62728", linewidth=0.6)
    if split_date:
        ax.axvline(pd.Timestamp(split_date), color="black", linestyle="--", linewidth=1.0,
                   label=f"IS/OOS split {split_date}")
    ax.set_title("Drawdown from Peak")
    ax.set_ylabel("Drawdown ($)")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_drawdown.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


def plot_trade_distribution(trades: pd.DataFrame):
    if trades.empty or "net_pnl" not in trades.columns:
        log.warning("No trades to plot distribution")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    net = trades["net_pnl"].dropna()
    ax.hist(net, bins=30, color="#1f77b4", edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
    ax.axvline(float(net.mean()), color="red", linewidth=1.2, linestyle="-",
               label=f"Mean ${net.mean():.2f}")
    ax.set_title("Per-Trade Net P&L Distribution")
    ax.set_xlabel("Net P&L per trade ($)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_trade_distribution.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


def plot_monthly_returns(eq: pd.DataFrame):
    pnl_diff = eq["cum_pnl"].diff().fillna(0)
    monthly  = pnl_diff.resample("ME").sum()

    if len(monthly) < 2:
        log.warning("Not enough data for monthly returns heatmap")
        return

    monthly_df = monthly.reset_index()
    monthly_df.columns = ["date", "pnl"]
    monthly_df["year"]  = monthly_df["date"].dt.year
    monthly_df["month"] = monthly_df["date"].dt.month

    pivot = monthly_df.pivot(index="year", columns="month", values="pnl")
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot.columns)]

    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.6 + 1)))
    sns.heatmap(
        pivot, annot=True, fmt=".1f", center=0,
        cmap="RdYlGn", linewidths=0.3, ax=ax,
        cbar_kws={"label": "Monthly P&L ($)"},
    )
    ax.set_title("Monthly Net P&L Heatmap ($)")
    ax.set_xlabel("")
    ax.set_ylabel("Year")
    fig.tight_layout()
    out = RD / "plot_monthly_returns.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


def plot_mc_sharpe(mc: dict):
    dist = mc.get("sharpe_distribution", [])
    if not dist:
        return
    actual = mc["actual_sharpe"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(dist, bins=50, color="#aec7e8", edgecolor="white", linewidth=0.4,
            label="Permuted Sharpe")
    ax.axvline(actual, color="#d62728", linewidth=2.0,
               label=f"Actual Sharpe = {actual:.3f}")
    p = mc["p_value"]
    ax.set_title(f"Monte Carlo Permutation Test  (p = {p:.3f})")
    ax.set_xlabel("Sharpe Ratio")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_mc_sharpe.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Performance Summary Text ───────────────────────────────────────────────────

def print_and_save_summary(m: dict, regime: dict, mc: dict, split_date: str):
    lines = []

    def row(label, val, indent=2):
        lines.append(f"{'  ' * indent}{label:<38}{val}")

    def sep(ch="─"):
        lines.append(ch * 62)

    sep("=")
    lines.append("  KALSHI PAIRS TRADE — FULL PERFORMANCE SUMMARY")
    lines.append("  NEWSOM vs. AOC — 2028 Democratic Nominee")
    sep("=")

    lines.append("\n  RETURN METRICS")
    sep()
    row("Total Net P&L",       f"${m['total_net_pnl']:>10,.2f}")
    row("Annualised Return",   f"${m['ann_return']:>10,.2f} / year")
    row("Annualised Volatility", f"${m['ann_vol']:>10,.2f} / year")
    row("Data span",           f"{m['n_years']:.2f} years  ({m['n_hours']:,} hourly bars)")

    lines.append("\n  RISK METRICS")
    sep()
    row("Max Drawdown",         f"${m['mdd']:>10,.2f}")
    row("MDD Duration",         f"{m['mdd_duration_h']:,} hours  ({m['mdd_duration_h']/24:.1f} days)")
    row("VaR 95% (per hour)",   f"${m['var_95']:>10,.4f}")
    row("VaR 99% (per hour)",   f"${m['var_99']:>10,.4f}")
    row("CVaR 95% (per hour)",  f"${m['cvar_95']:>10,.4f}")

    lines.append("\n  RISK-ADJUSTED METRICS")
    sep()
    row("Sharpe Ratio (ann.)",  f"{m['sharpe']:>+.4f}")
    row("Sortino Ratio (ann.)", f"{m['sortino']:>+.4f}")
    calmar_str = f"{m['calmar']:>+.4f}" if m['calmar'] is not None else "N/A"
    row("Calmar Ratio",         calmar_str)

    lines.append("\n  TRADE-LEVEL STATISTICS")
    sep()
    row("Total trades",         str(m["n_trades"]))
    row("Win rate",             f"{m['win_rate']:.1%}" if m["win_rate"] else "N/A")
    row("Average win",          f"${m['avg_win']:>8,.2f}" if m["avg_win"] else "N/A")
    row("Average loss",         f"${m['avg_loss']:>8,.2f}" if m["avg_loss"] else "N/A")
    row("Profit factor",        f"{m['profit_factor']:.3f}" if m["profit_factor"] else "N/A")
    row("Avg holding period",   f"{m['avg_hold_hours']:.1f} h" if m["avg_hold_hours"] else "N/A")
    row("Avg net P&L / trade",  f"${m['avg_net_pnl']:>8,.4f}" if m["avg_net_pnl"] else "N/A")
    row("Largest win",          f"${m['max_win']:>8,.2f}" if m["max_win"] else "N/A")
    row("Largest loss",         f"${m['max_loss']:>8,.2f}" if m["max_loss"] else "N/A")

    lines.append("\n  REGIME ANALYSIS")
    sep()
    for k, v in regime.items():
        lines.append(f"  {k:<38}{v}")

    lines.append("\n  WALK-FORWARD VALIDATION")
    sep()
    lines.append(f"  IS/OOS split: {split_date}")

    lines.append("\n  MONTE CARLO PERMUTATION TEST")
    sep()
    row("Actual Sharpe",        f"{mc.get('actual_sharpe', 'N/A')}")
    row("MC p-value",           f"{mc.get('p_value', 'N/A')}")
    row("MC Sharpe p95",        f"{mc.get('mc_sharpe_p95', 'N/A')}")
    sig = "SIGNIFICANT (p ≤ 0.05)" if mc.get("significant") else "NOT SIGNIFICANT (p > 0.05)"
    row("Verdict",              sig)

    lines.append("\n  FLAGS")
    sep()
    flags = []
    if m["sharpe"] < 0.5:
        flags.append(f"[!] OOS Sharpe < 0.5 ({m['sharpe']:.3f}) — poor generalization")
    if m["n_trades"] > 0 and m["n_trades"] < 30:
        flags.append(f"[!] Only {m['n_trades']} trades — insufficient for robust statistics")
    if not mc.get("significant"):
        flags.append("[!] Monte Carlo p-value > 0.05 — not statistically significant")
    if not flags:
        flags.append("[OK] No critical flags raised.")
    for f in flags:
        lines.append(f"  {f}")

    sep("=")
    text = "\n".join(lines)
    print(text)
    out = RD / "performance_summary.txt"
    out.write_text(text)
    log.info(f"  Saved {out.name}")


# ── Main ────────────────────────────────────────────────────────────────────────

def run() -> dict:
    log.info("=== Performance & Visualizations ===")
    eq, trades, summ, sz = _load()

    split_date = summ.get("split_date")
    mc         = summ.get("mc", {})

    stat_path = RD / "stat_test_results.json"
    stat = json.loads(stat_path.read_text()) if stat_path.exists() else {}
    break_date = stat.get("break_date")

    # Metrics
    m      = compute_metrics(eq, trades, split_date)
    regime = regime_analysis(trades, break_date)

    # Plots
    plot_cumulative_pnl(eq, split_date)
    plot_drawdown(eq, split_date)
    plot_trade_distribution(trades)
    plot_monthly_returns(eq)
    if mc:
        plot_mc_sharpe(mc)

    # Summary
    print_and_save_summary(m, regime, mc, split_date or "N/A")

    with open(RD / "performance_metrics.json", "w") as f:
        json.dump({**m, "regime": regime}, f, indent=2, default=str)

    log.info("=== Performance complete ===")
    return m


if __name__ == "__main__":
    run()

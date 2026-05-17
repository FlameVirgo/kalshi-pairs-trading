"""
04_signal_generation.py — Spread construction, z-score computation, and signal logic.

Section 5 of the spec.

Usage:
    python 04_signal_generation.py

Reads:  results/aligned_pairs_data.csv
        results/stat_test_results.json
        results/kalman_beta.csv
        results/kalman_alpha.csv
Saves:  results/spread_zscore.csv
        plot_zscore_signals.png
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    df = pd.read_csv(RD / "aligned_pairs_data.csv", index_col=0, parse_dates=True)
    stat_path = RD / "stat_test_results.json"
    stat = json.loads(stat_path.read_text()) if stat_path.exists() else {}
    kalman_beta  = pd.read_csv(RD / "kalman_beta.csv",  index_col=0, parse_dates=True).squeeze()
    kalman_alpha = pd.read_csv(RD / "kalman_alpha.csv", index_col=0, parse_dates=True).squeeze()
    return df, stat, kalman_beta, kalman_alpha


# ── Spread Construction ─────────────────────────────────────────────────────────

def build_spread(df: pd.DataFrame, beta: pd.Series, alpha: pd.Series) -> pd.Series:
    """
    spread_t = P_Newsom_t - beta_t * P_AOC_t - alpha_t
    Uses Kalman hedge ratio (primary).
    """
    n = df["newsom_close"]
    a = df["aoc_close"]
    beta_aligned  = beta.reindex(n.index).ffill()
    alpha_aligned = alpha.reindex(n.index).ffill()
    spread = n - beta_aligned * a - alpha_aligned
    return spread.rename("spread")


# ── Z-Score Normalization ──────────────────────────────────────────────────────

def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    mu    = spread.rolling(window, min_periods=10).mean()
    sigma = spread.rolling(window, min_periods=10).std()
    z = (spread - mu) / sigma.replace(0, np.nan)
    return z.rename("zscore_rolling")


def ewma_zscore(spread: pd.Series, halflife: float) -> pd.Series:
    mu    = spread.ewm(halflife=halflife, min_periods=10).mean()
    sigma = spread.ewm(halflife=halflife, min_periods=10).std()
    z = (spread - mu) / sigma.replace(0, np.nan)
    return z.rename("zscore_ewma")


# ── Signal Generation ──────────────────────────────────────────────────────────

def generate_signals(
    z: pd.Series,
    entry: float = cfg.ENTRY_Z,
    exit_: float = cfg.EXIT_Z,
    stop:  float = cfg.STOP_Z,
    min_hold: int = cfg.MIN_HOLDING_HOURS,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: signal, entry_flag, exit_flag.
    signal: +1 = long spread, -1 = short spread, 0 = flat.
    """
    signals = pd.Series(0, index=z.index, name="signal")
    entries = pd.Series(0, index=z.index, name="entry_flag")
    exits   = pd.Series(0, index=z.index, name="exit_flag")

    position = 0
    hold_count = 0

    for i, (t, z_val) in enumerate(z.items()):
        if np.isnan(z_val):
            signals.iloc[i] = position
            hold_count = hold_count + 1 if position != 0 else 0
            continue

        if position == 0:
            if z_val < -entry:
                position = 1      # long spread
                entries.iloc[i] = 1
                hold_count = 1
            elif z_val > entry:
                position = -1     # short spread
                entries.iloc[i] = -1
                hold_count = 1
        else:
            hold_count += 1
            close_cond = (
                hold_count >= min_hold
                and (abs(z_val) < exit_ or abs(z_val) > stop)
            )
            if close_cond:
                exits.iloc[i] = position
                position = 0
                hold_count = 0

        signals.iloc[i] = position

    return pd.DataFrame({"signal": signals, "entry_flag": entries, "exit_flag": exits})


# ── Plot Z-Score with Signals ──────────────────────────────────────────────────

def plot_zscore_signals(
    z: pd.Series,
    sig_df: pd.DataFrame,
    break_date=None,
    entry: float = cfg.ENTRY_Z,
    exit_: float = cfg.EXIT_Z,
    stop:  float = cfg.STOP_Z,
):
    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, 6))
    ax.plot(z.index, z, color="#333333", linewidth=0.6, label="Z-score", zorder=1)

    # Threshold lines
    for level, color, style in [
        (entry,   "#d62728", "--"),
        (-entry,  "#d62728", "--"),
        (exit_,   "#2ca02c", ":"),
        (-exit_,  "#2ca02c", ":"),
        (stop,    "#ff7f0e", "-."),
        (-stop,   "#ff7f0e", "-."),
    ]:
        ax.axhline(level, color=color, linestyle=style, linewidth=0.9, alpha=0.7)

    # Trade markers
    long_entries  = sig_df[sig_df["entry_flag"] ==  1].index
    short_entries = sig_df[sig_df["entry_flag"] == -1].index
    exits_idx     = sig_df[sig_df["exit_flag"]  != 0].index

    ax.scatter(long_entries,  z.reindex(long_entries),  marker="^", color="#1f77b4", s=40,
               zorder=3, label=f"Long entry ({len(long_entries)})")
    ax.scatter(short_entries, z.reindex(short_entries), marker="v", color="#d62728", s=40,
               zorder=3, label=f"Short entry ({len(short_entries)})")
    ax.scatter(exits_idx,     z.reindex(exits_idx),     marker="x", color="black",   s=30,
               zorder=3, label=f"Exit ({len(exits_idx)})")

    if break_date:
        ax.axvline(pd.Timestamp(break_date), color="purple", linestyle="--", linewidth=1.2,
                   label=f"Structural break {break_date}")

    ax.set_title(
        f"Z-Score with Trade Signals  (entry=±{entry}, exit=±{exit_}, stop=±{stop})",
        fontsize=11,
    )
    ax.set_ylabel("Z-score")
    ax.set_xlabel("Date")
    ax.legend(fontsize=8, ncol=3)
    ax.axhline(0, color="black", linewidth=0.5)

    fig.tight_layout()
    out = RD / "plot_zscore_signals.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Main ────────────────────────────────────────────────────────────────────────

def run() -> dict:
    log.info("=== Signal Generation ===")
    df, stat, kalman_beta, kalman_alpha = _load()

    half_life_h = stat.get("half_life_hours", 48)
    break_date  = stat.get("break_date")
    z_window    = max(int(half_life_h * cfg.ZSCORE_WINDOW_MULTIPLIER), cfg.ZSCORE_WINDOW_FLOOR)

    log.info(f"  Half-life: {half_life_h:.1f}h  Z-score window: {z_window}h")

    # Build spread
    spread = build_spread(df, kalman_beta, kalman_alpha)

    # Z-scores
    z_rolling = rolling_zscore(spread, z_window)
    z_ewma    = ewma_zscore(spread, halflife=half_life_h)

    # Signals (base case)
    sig_df = generate_signals(z_rolling)

    n_long  = (sig_df["entry_flag"] ==  1).sum()
    n_short = (sig_df["entry_flag"] == -1).sum()
    n_exit  = (sig_df["exit_flag"]  != 0).sum()
    log.info(f"  Signals: {n_long} long entries, {n_short} short entries, {n_exit} exits")

    # Plot
    plot_zscore_signals(z_rolling, sig_df, break_date=break_date)

    # Save spread_zscore.csv
    out_df = pd.DataFrame({
        "spread":         spread,
        "zscore_rolling": z_rolling,
        "zscore_ewma":    z_ewma,
        "kalman_beta":    kalman_beta.reindex(spread.index).ffill(),
        "signal":         sig_df["signal"],
        "entry_flag":     sig_df["entry_flag"],
        "exit_flag":      sig_df["exit_flag"],
    })
    out_df.to_csv(RD / "spread_zscore.csv")
    log.info("  spread_zscore.csv saved")

    summary = {
        "half_life_hours": float(half_life_h),
        "zscore_window":   z_window,
        "n_long_entries":  int(n_long),
        "n_short_entries": int(n_short),
        "n_exits":         int(n_exit),
        "spread_mean":     round(float(spread.mean()), 6),
        "spread_std":      round(float(spread.std()),  6),
    }

    log.info("=== Signal generation complete ===")
    return summary


if __name__ == "__main__":
    run()

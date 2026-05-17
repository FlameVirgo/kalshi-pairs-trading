"""
02_eda.py — Exploratory Data Analysis for the NEWSOM / AOC pair.

Usage:
    python 02_eda.py

Reads:  results/aligned_pairs_data.csv
Saves:  plot_raw_prices.png
        plot_spread_raw.png
        plot_acf_pacf.png
        plot_rolling_correlation.png
        results/eda_stats.json
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

plt.style.use(cfg.PLOT_STYLE)
RD = cfg.RESULTS_DIR


# ── Helpers ────────────────────────────────────────────────────────────────────

def _load_data() -> pd.DataFrame:
    path = RD / "aligned_pairs_data.csv"
    if not path.exists():
        log.error("aligned_pairs_data.csv not found. Run 01_data_acquisition.py first.")
        sys.exit(1)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    log.info(f"Loaded {len(df)} rows  ({df.index[0]} → {df.index[-1]})")
    return df


def _summary_stats(s: pd.Series, name: str) -> dict:
    return {
        "name":       name,
        "mean":       float(s.mean()),
        "std":        float(s.std()),
        "skewness":   float(stats.skew(s.dropna())),
        "kurtosis":   float(stats.kurtosis(s.dropna())),
        "min":        float(s.min()),
        "max":        float(s.max()),
        "p5":         float(s.quantile(0.05)),
        "p95":        float(s.quantile(0.95)),
        "n":          int(s.count()),
    }


# ── Plot 2.1: Raw Prices ───────────────────────────────────────────────────────

def plot_raw_prices(df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax2 = ax1.twinx()

    n_close = df["newsom_close"]
    a_close = df["aoc_close"]

    ax1.plot(n_close.index, n_close, color="#1f77b4", linewidth=0.8, label="NEWSOM (left)")
    ax2.plot(a_close.index, a_close, color="#d62728", linewidth=0.8, alpha=0.8, label="AOC (right)")

    ax1.set_ylabel("NEWSOM YES price (implied prob.)", color="#1f77b4")
    ax2.set_ylabel("AOC YES price (implied prob.)",    color="#d62728")
    ax1.set_xlabel("Date")
    ax1.set_title("Gavin Newsom vs. AOC — 2028 Democratic Nominee YES Prices")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    out = RD / "plot_raw_prices.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Plot 2.2: Spread ───────────────────────────────────────────────────────────

def plot_spread(df: pd.DataFrame, spread: pd.Series, break_date=None):
    window = 30 * 24  # 30-day rolling in hours
    roll_mean  = spread.rolling(window, min_periods=10).mean()
    roll_std   = spread.rolling(window, min_periods=10).std()

    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.plot(spread.index, spread, color="#2ca02c", linewidth=0.7, label="Spread")
    ax.plot(roll_mean.index, roll_mean, color="black", linewidth=1.2, label="30d mean")
    ax.fill_between(roll_mean.index,
                    roll_mean - roll_std, roll_mean + roll_std,
                    alpha=0.15, color="black", label="±1σ")
    ax.fill_between(roll_mean.index,
                    roll_mean - 2 * roll_std, roll_mean + 2 * roll_std,
                    alpha=0.08, color="black", label="±2σ")
    if break_date is not None:
        ax.axvline(pd.Timestamp(break_date), color="red", linestyle="--", linewidth=1.2,
                   label=f"Structural break {break_date}")

    ax.set_title("Spread (NEWSOM − AOC) with Rolling 30-Day Mean ± Bands")
    ax.set_ylabel("Spread (probability units)")
    ax.set_xlabel("Date")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = RD / "plot_spread_raw.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Plot 2.3: ACF / PACF ──────────────────────────────────────────────────────

def plot_acf_pacf(df: pd.DataFrame, spread: pd.Series):
    series_dict = {
        "NEWSOM": df["newsom_close"].dropna(),
        "AOC":    df["aoc_close"].dropna(),
        "Spread": spread.dropna(),
    }
    lags = cfg.ACF_LAGS
    fig, axes = plt.subplots(len(series_dict), 2, figsize=(14, 4 * len(series_dict)))

    for i, (name, s) in enumerate(series_dict.items()):
        plot_acf( s, lags=lags, ax=axes[i, 0], title=f"ACF — {name}")
        plot_pacf(s, lags=lags, ax=axes[i, 1], title=f"PACF — {name}", method="ywm")

    fig.suptitle("Autocorrelation & Partial Autocorrelation Functions", fontsize=13)
    fig.tight_layout()
    out = RD / "plot_acf_pacf.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Plot 2.4: Rolling Correlation ─────────────────────────────────────────────

def plot_rolling_correlation(df: pd.DataFrame, break_date=None):
    window = 30 * 24
    roll_corr = df["newsom_close"].rolling(window, min_periods=10).corr(df["aoc_close"])

    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.plot(roll_corr.index, roll_corr, color="#9467bd", linewidth=0.9)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axhline(roll_corr.mean(), color="grey", linewidth=1.0, linestyle=":", label=f"Mean={roll_corr.mean():.2f}")
    if break_date is not None:
        ax.axvline(pd.Timestamp(break_date), color="red", linestyle="--", linewidth=1.2,
                   label=f"Structural break {break_date}")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("Rolling 30-Day Correlation: NEWSOM vs. AOC")
    ax.set_ylabel("Pearson Correlation")
    ax.set_xlabel("Date")
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_rolling_correlation.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Main ────────────────────────────────────────────────────────────────────────

def run(break_date=None) -> dict:
    log.info("=== EDA ===")
    df = _load_data()

    n_close = df["newsom_close"]
    a_close = df["aoc_close"]
    spread  = n_close - a_close

    # Summary statistics
    stats_newsom = _summary_stats(n_close, "NEWSOM")
    stats_aoc    = _summary_stats(a_close, "AOC")
    stats_spread = _summary_stats(spread,  "Spread")

    print("\n" + "=" * 60)
    print("  SUMMARY STATISTICS")
    print("=" * 60)
    for s in [stats_newsom, stats_aoc, stats_spread]:
        print(f"\n  {s['name']}")
        print(f"    N={s['n']}  mean={s['mean']:.4f}  std={s['std']:.4f}")
        print(f"    skew={s['skewness']:.3f}  kurt={s['kurtosis']:.3f}")
        print(f"    min={s['min']:.4f}  max={s['max']:.4f}  p5={s['p5']:.4f}  p95={s['p95']:.4f}")
    print()

    # Save stats
    eda_stats = {
        "newsom": stats_newsom,
        "aoc":    stats_aoc,
        "spread": stats_spread,
        "n_obs":  len(df),
        "date_start": str(df.index[0]),
        "date_end":   str(df.index[-1]),
    }
    with open(RD / "eda_stats.json", "w") as f:
        json.dump(eda_stats, f, indent=2)

    # Plots
    plot_raw_prices(df)
    plot_spread(df, spread, break_date=break_date)
    plot_acf_pacf(df, spread)
    plot_rolling_correlation(df, break_date=break_date)

    log.info("=== EDA complete ===")
    return {"df": df, "spread": spread, "eda_stats": eda_stats}


if __name__ == "__main__":
    run()

"""
05_backtest.py — Event-driven backtest engine with walk-forward validation
                 and Monte Carlo permutation test.

Section 6 of the spec.

Usage:
    python 05_backtest.py

Reads:  results/aligned_pairs_data.csv
        results/spread_zscore.csv
        results/stat_test_results.json
Saves:  results/trade_log.csv
        results/backtest_results.csv
        results/backtest_summary.json
"""

import json
import logging
import sys
from pathlib import Path

import importlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

# Modules with numeric prefixes must be loaded via importlib
_sg = importlib.import_module("04_signal_generation")
generate_signals = _sg.generate_signals

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)
RD = cfg.RESULTS_DIR


# ── Data Loading ───────────────────────────────────────────────────────────────

def _load() -> tuple:
    df   = pd.read_csv(RD / "aligned_pairs_data.csv", index_col=0, parse_dates=True)
    sz   = pd.read_csv(RD / "spread_zscore.csv",      index_col=0, parse_dates=True)
    stat_path = RD / "stat_test_results.json"
    stat = json.loads(stat_path.read_text()) if stat_path.exists() else {}
    return df, sz, stat


# ── Cost Model ─────────────────────────────────────────────────────────────────

def _transaction_cost(dollar_per_leg: float, n_legs: int = 2) -> float:
    """
    cost = taker_fee_bps/10000 * notional + bid_ask_half_spread
    Applied on entry AND exit for both legs.
    """
    fee_per_leg = abs(dollar_per_leg) * (cfg.TAKER_FEE_BPS / 10_000)
    slip_per_leg = cfg.BID_ASK_HALF_SPREAD
    return (fee_per_leg + slip_per_leg) * n_legs


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Event-Driven Backtest
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    df:    pd.DataFrame,
    sz:    pd.DataFrame,
    entry: float = cfg.ENTRY_Z,
    exit_: float = cfg.EXIT_Z,
    stop:  float = cfg.STOP_Z,
    frozen_params: dict = None,
) -> tuple:
    """
    Single-pass event-driven backtest on a given dataset slice.

    frozen_params: if provided, use these z-score params (OOS mode).
                   Otherwise compute from the data (IS mode).

    Returns (equity_df, trade_log_df).
    """
    z   = sz["zscore_rolling"]
    beta = sz["kalman_beta"]

    n_close = df["newsom_close"]
    a_close = df["aoc_close"]

    notional = cfg.NOTIONAL_PER_LEG
    position  = 0       # +1 long spread, -1 short spread, 0 flat
    hold_count = 0
    entry_price_n = entry_price_a = entry_beta = 0.0
    entry_time    = None
    last_entry    = -cfg.MIN_HOLDING_HOURS - 1

    trades    = []
    equity    = []
    cum_pnl   = 0.0

    for i, t in enumerate(z.index):
        z_val  = z.iloc[i]
        beta_t = beta.iloc[i] if not np.isnan(beta.iloc[i]) else 1.0
        pn     = n_close.reindex([t]).iloc[0] if t in n_close.index else np.nan
        pa     = a_close.reindex([t]).iloc[0] if t in a_close.index else np.nan

        if np.isnan(z_val) or np.isnan(pn) or np.isnan(pa):
            equity.append({"timestamp": t, "cum_pnl": cum_pnl, "drawdown": 0.0, "position": position})
            continue

        # --- Position management ---
        new_trade = None

        if position == 0 and i - last_entry >= cfg.MIN_HOLDING_HOURS:
            if z_val < -entry:
                # LONG SPREAD: long Newsom, short AOC (scaled by beta)
                position       = 1
                entry_price_n  = pn
                entry_price_a  = pa
                entry_beta     = beta_t
                entry_time     = t
                last_entry     = i
                hold_count     = 0
                entry_cost     = _transaction_cost(notional)
                cum_pnl       -= entry_cost
            elif z_val > entry:
                # SHORT SPREAD: short Newsom, long AOC
                position       = -1
                entry_price_n  = pn
                entry_price_a  = pa
                entry_beta     = beta_t
                entry_time     = t
                last_entry     = i
                hold_count     = 0
                entry_cost     = _transaction_cost(notional)
                cum_pnl       -= entry_cost
        elif position != 0:
            hold_count += 1
            close_pos = hold_count >= cfg.MIN_HOLDING_HOURS and (
                abs(z_val) < exit_ or abs(z_val) > stop
            )
            if close_pos:
                # Mark-to-market PnL
                if position == 1:
                    pnl_n = (pn - entry_price_n) * notional / max(entry_price_n, 1e-6)
                    pnl_a = (entry_price_a - pa) * (notional * entry_beta) / max(entry_price_a, 1e-6)
                else:
                    pnl_n = (entry_price_n - pn) * notional / max(entry_price_n, 1e-6)
                    pnl_a = (pa - entry_price_a) * (notional * entry_beta) / max(entry_price_a, 1e-6)

                gross_pnl = pnl_n + pnl_a
                exit_cost = _transaction_cost(notional)
                net_pnl   = gross_pnl - exit_cost
                cum_pnl  += gross_pnl - exit_cost

                close_type = "exit" if abs(z_val) < exit_ else "stop"
                new_trade = {
                    "entry_time":   entry_time,
                    "exit_time":    t,
                    "direction":    "long" if position == 1 else "short",
                    "entry_z":      z.loc[entry_time] if entry_time in z.index else np.nan,
                    "exit_z":       z_val,
                    "close_type":   close_type,
                    "hold_hours":   hold_count,
                    "pnl_newsom":   round(pnl_n, 4),
                    "pnl_aoc":      round(pnl_a, 4),
                    "gross_pnl":    round(gross_pnl, 4),
                    "entry_cost":   round(entry_cost, 4),
                    "exit_cost":    round(exit_cost, 4),
                    "net_pnl":      round(net_pnl, 4),
                    "entry_beta":   round(entry_beta, 4),
                }
                trades.append(new_trade)
                position   = 0
                hold_count = 0

        equity.append({"timestamp": t, "cum_pnl": cum_pnl, "position": position})

    # Close any open position at last price
    if position != 0 and len(z) > 0:
        t   = z.index[-1]
        pn  = n_close.iloc[-1]
        pa  = a_close.iloc[-1]
        if position == 1:
            pnl_n = (pn - entry_price_n) * notional / max(entry_price_n, 1e-6)
            pnl_a = (entry_price_a - pa) * (notional * entry_beta) / max(entry_price_a, 1e-6)
        else:
            pnl_n = (entry_price_n - pn) * notional / max(entry_price_n, 1e-6)
            pnl_a = (pa - entry_price_a) * (notional * entry_beta) / max(entry_price_a, 1e-6)
        gross_pnl = pnl_n + pnl_a
        exit_cost = _transaction_cost(notional)
        net_pnl   = gross_pnl - exit_cost
        cum_pnl  += net_pnl
        trades.append({
            "entry_time": entry_time, "exit_time": t,
            "direction": "long" if position == 1 else "short",
            "entry_z": np.nan, "exit_z": np.nan,
            "close_type": "forced", "hold_hours": hold_count,
            "pnl_newsom": round(pnl_n, 4), "pnl_aoc": round(pnl_a, 4),
            "gross_pnl": round(gross_pnl, 4), "entry_cost": round(entry_cost, 4),
            "exit_cost": round(exit_cost, 4), "net_pnl": round(net_pnl, 4),
            "entry_beta": round(entry_beta, 4),
        })
        equity[-1]["cum_pnl"] = cum_pnl

    eq_df = pd.DataFrame(equity).set_index("timestamp")
    # Drawdown
    peak = eq_df["cum_pnl"].cummax()
    eq_df["drawdown"] = eq_df["cum_pnl"] - peak

    trade_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_time","exit_time","direction","gross_pnl","net_pnl"]
    )
    return eq_df, trade_df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.4 — Walk-Forward Validation
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward(df: pd.DataFrame, sz: pd.DataFrame, stat: dict) -> dict:
    n = len(df)
    if n < cfg.MIN_OBSERVATIONS:
        train_frac = cfg.TRAIN_FRAC_MIN
        log.warning(f"[!] Only {n} observations — using {train_frac:.0%} train split")
    else:
        train_frac = cfg.TRAIN_FRAC

    split = int(n * train_frac)
    split_date = df.index[split]
    log.info(f"  Walk-forward split: {split_date.date()}  ({split} IS / {n - split} OOS bars)")

    df_is, df_oos = df.iloc[:split], df.iloc[split:]
    sz_is, sz_oos = sz.iloc[:split], sz.iloc[split:]

    log.info("  Running in-sample backtest…")
    eq_is, trades_is = run_backtest(df_is, sz_is)

    log.info("  Running out-of-sample backtest…")
    eq_oos, trades_oos = run_backtest(df_oos, sz_oos)

    return {
        "split_date":  str(split_date.date()),
        "train_frac":  train_frac,
        "eq_is":       eq_is,
        "eq_oos":      eq_oos,
        "trades_is":   trades_is,
        "trades_oos":  trades_oos,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.5 — Monte Carlo Permutation Test
# ══════════════════════════════════════════════════════════════════════════════

def _sharpe_from_equity(eq_df: pd.DataFrame) -> float:
    pnl_diff = eq_df["cum_pnl"].diff().dropna()
    if pnl_diff.std() == 0 or len(pnl_diff) < 2:
        return 0.0
    ann_factor = np.sqrt(cfg.HOURS_PER_YEAR)
    return float((pnl_diff.mean() / pnl_diff.std()) * ann_factor)


def monte_carlo_permutation(
    df: pd.DataFrame,
    sz: pd.DataFrame,
    actual_sharpe: float,
    half_life_h: float,
    n_sims: int = cfg.MC_PERMUTATIONS,
) -> dict:
    log.info(f"  Monte Carlo: {n_sims} permutations  (block length = {half_life_h:.0f}h)…")
    block = max(int(half_life_h), 1)
    z_orig = sz["zscore_rolling"].values

    sharpe_dist = []
    for _ in range(n_sims):
        # Block bootstrap: shuffle blocks of length `block`
        n = len(z_orig)
        n_blocks = int(np.ceil(n / block))
        block_starts = np.random.randint(0, n - block + 1, size=n_blocks)
        permuted = np.concatenate([z_orig[s:s + block] for s in block_starts])[:n]

        sz_perm = sz.copy()
        sz_perm["zscore_rolling"] = permuted

        eq_perm, _ = run_backtest(df, sz_perm)
        sharpe_dist.append(_sharpe_from_equity(eq_perm))

    sharpe_arr = np.array(sharpe_dist)
    p_value = float(np.mean(sharpe_arr >= actual_sharpe))

    if p_value > 0.05:
        log.warning(
            f"[!] Monte Carlo p-value = {p_value:.3f} > 0.05 — "
            "strategy is NOT statistically distinguishable from noise"
        )
    else:
        log.info(f"  MC p-value = {p_value:.3f}  (strategy is significant at 5% level)")

    return {
        "actual_sharpe": round(actual_sharpe, 4),
        "p_value":        round(p_value, 4),
        "mc_sharpe_mean": round(float(sharpe_arr.mean()), 4),
        "mc_sharpe_std":  round(float(sharpe_arr.std()),  4),
        "mc_sharpe_p95":  round(float(np.percentile(sharpe_arr, 95)), 4),
        "significant":    p_value <= 0.05,
        "sharpe_distribution": sharpe_arr.tolist(),
    }


# ── Main ────────────────────────────────────────────────────────────────────────

def run() -> dict:
    log.info("=== Backtest ===")
    df, sz, stat = _load()
    half_life_h = stat.get("half_life_hours", 48)

    # Full-sample backtest (for MC and overall metrics)
    log.info("  Running full-sample backtest…")
    eq_full, trades_full = run_backtest(df, sz)

    sharpe_full = _sharpe_from_equity(eq_full)
    log.info(f"  Full-sample Sharpe: {sharpe_full:.3f}")

    # Walk-forward
    wf = walk_forward(df, sz, stat)

    # Monte Carlo
    mc = monte_carlo_permutation(df, sz, sharpe_full, half_life_h)

    # Save outputs
    trades_full.to_csv(RD / "trade_log.csv", index=False)
    eq_full.to_csv(RD / "backtest_results.csv")

    # Combine IS + OOS trade log with label
    if not wf["trades_is"].empty or not wf["trades_oos"].empty:
        t_is  = wf["trades_is"].copy();  t_is["sample"]  = "IS"
        t_oos = wf["trades_oos"].copy(); t_oos["sample"] = "OOS"
        pd.concat([t_is, t_oos]).to_csv(RD / "trade_log_wf.csv", index=False)

    summary = {
        "n_trades_full":   len(trades_full),
        "sharpe_full":     round(sharpe_full, 4),
        "total_net_pnl":   round(float(eq_full["cum_pnl"].iloc[-1]), 4),
        "max_drawdown":    round(float(eq_full["drawdown"].min()), 4),
        "split_date":      wf["split_date"],
        "n_trades_is":     len(wf["trades_is"]),
        "n_trades_oos":    len(wf["trades_oos"]),
        "sharpe_is":       round(_sharpe_from_equity(wf["eq_is"]),  4),
        "sharpe_oos":      round(_sharpe_from_equity(wf["eq_oos"]), 4),
        "mc_p_value":      mc["p_value"],
        "mc_significant":  mc["significant"],
    }

    with open(RD / "backtest_summary.json", "w") as f:
        json.dump({**summary, "mc": mc}, f, indent=2)

    _print_backtest_summary(summary, wf, mc)

    log.info("=== Backtest complete ===")
    return {**summary, "eq_full": eq_full, "trades_full": trades_full, "mc": mc, "wf": wf}


def _print_backtest_summary(s: dict, wf: dict, mc: dict):
    print("\n" + "=" * 60)
    print("  BACKTEST SUMMARY")
    print("=" * 60)
    print(f"  Full-sample Sharpe    : {s['sharpe_full']:>+.3f}")
    print(f"  Total Net P&L         : ${s['total_net_pnl']:>10,.2f}")
    print(f"  Max Drawdown          : {s['max_drawdown']:>+.4f}")
    print(f"  Total Trades          : {s['n_trades_full']}")
    print()
    print(f"  Walk-Forward Split    : {s['split_date']}")
    print(f"  IS  Sharpe ({s['n_trades_is']:>3} trades): {s['sharpe_is']:>+.3f}")
    print(f"  OOS Sharpe ({s['n_trades_oos']:>3} trades): {s['sharpe_oos']:>+.3f}")
    if s['sharpe_oos'] < 0.5:
        print("  [!] OOS Sharpe < 0.5 — poor out-of-sample generalization")
    if s['n_trades_oos'] < 30:
        print(f"  [!] Only {s['n_trades_oos']} OOS trades — insufficient sample for robust statistics")
    print()
    print(f"  Monte Carlo p-value   : {mc['p_value']:.3f}")
    sig = "SIGNIFICANT" if mc['significant'] else "NOT SIGNIFICANT"
    print(f"  MC verdict            : {sig} at 5% level")
    if not mc['significant']:
        print("  [!] Strategy is not statistically distinguishable from noise")
    print()


if __name__ == "__main__":
    run()

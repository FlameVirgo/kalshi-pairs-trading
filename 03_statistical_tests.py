"""
03_statistical_tests.py — Stationarity, cointegration, and hedge ratio estimation.

Sections covered:
    3.1  Unit root tests  (ADF, KPSS, Phillips-Perron)
    3.2  Cointegration    (Engle-Granger, Johansen, half-life)
    3.3  Structural break (Zivot-Andrews)
    4.1–4.5 Hedge ratios (OLS, TLS, Kalman, Rolling OLS)

Usage:
    python 03_statistical_tests.py

Reads:  results/aligned_pairs_data.csv
Saves:  results/stat_test_results.json
        plot_kalman_hedge_ratio.png
        plot_rolling_hedge_ratio.png
"""

import json
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

try:
    from arch.unitroot import PhillipsPerron as _PP
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False
    logging.getLogger(__name__).warning(
        "arch package not found — Phillips-Perron test will be skipped. "
        "Install with: pip install arch"
    )

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

plt.style.use(cfg.PLOT_STYLE)
RD = cfg.RESULTS_DIR


# ── Data Loading ───────────────────────────────────────────────────────────────

def _load() -> tuple:
    path = RD / "aligned_pairs_data.csv"
    if not path.exists():
        log.error("aligned_pairs_data.csv not found. Run 01_data_acquisition.py first.")
        sys.exit(1)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df["newsom_close"].dropna(), df["aoc_close"].dropna()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.1 — Unit Root Tests
# ══════════════════════════════════════════════════════════════════════════════

def _run_adf(s: pd.Series, label: str) -> dict:
    res = adfuller(s.dropna(), maxlag=cfg.ADF_MAXLAGS, autolag="AIC")
    return {
        "test":   "ADF",
        "series": label,
        "stat":   round(float(res[0]), 4),
        "pval":   round(float(res[1]), 4),
        "cv_1":   round(float(res[4]["1%"]), 4),
        "cv_5":   round(float(res[4]["5%"]), 4),
        "cv_10":  round(float(res[4]["10%"]), 4),
        "lags":   int(res[2]),
        "reject_null_5pct": res[1] < 0.05,
    }


def _run_kpss(s: pd.Series, label: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, lags, crit = kpss(s.dropna(), regression="c", nlags="auto")
    return {
        "test":   "KPSS",
        "series": label,
        "stat":   round(float(stat), 4),
        "pval":   round(float(pval), 4),
        "cv_1":   round(float(crit["1%"]), 4),
        "cv_5":   round(float(crit["5%"]), 4),
        "cv_10":  round(float(crit["10%"]), 4),
        "lags":   int(lags),
        "reject_null_5pct": pval < 0.05,   # KPSS null = stationary
    }


def _run_pp(s: pd.Series, label: str) -> dict:
    if not HAS_ARCH:
        return {"test": "PP", "series": label, "skipped": True}
    pp = _PP(s.dropna())
    return {
        "test":   "PP",
        "series": label,
        "stat":   round(float(pp.stat), 4),
        "pval":   round(float(pp.pvalue), 4),
        "cv_1":   round(float(pp.critical_values["1%"]), 4),
        "cv_5":   round(float(pp.critical_values["5%"]), 4),
        "cv_10":  round(float(pp.critical_values["10%"]), 4),
        "reject_null_5pct": pp.pvalue < 0.05,
    }


def _integration_verdict(adf: dict, kpss_r: dict, pp: dict) -> str:
    """
    ADF null: has unit root (non-stationary)
    KPSS null: is stationary
    I(1) if ADF fails to reject (p > 0.05) AND KPSS rejects (p < 0.05)
    """
    adf_rejects  = adf["reject_null_5pct"]     # True → stationary
    kpss_rejects = kpss_r["reject_null_5pct"]  # True → non-stationary
    if adf_rejects and not kpss_rejects:
        return "I(0) — stationary"
    if not adf_rejects and kpss_rejects:
        return "I(1) — unit root"
    return "Ambiguous — ADF and KPSS disagree"


def run_unit_root_tests(n: pd.Series, a: pd.Series) -> dict:
    log.info("--- Unit Root Tests ---")
    results = {}
    for label, s in [("NEWSOM", n), ("AOC", a)]:
        for diff_label, series in [("level", s), ("1st diff", s.diff().dropna())]:
            key = f"{label}_{diff_label.replace(' ', '_')}"
            adf_r  = _run_adf(series,  f"{label} ({diff_label})")
            kpss_r = _run_kpss(series, f"{label} ({diff_label})")
            pp_r   = _run_pp(series,   f"{label} ({diff_label})")
            verdict = _integration_verdict(adf_r, kpss_r, pp_r)
            results[key] = {"ADF": adf_r, "KPSS": kpss_r, "PP": pp_r, "verdict": verdict}

    _print_unit_root_table(results)
    return results


def _print_unit_root_table(results: dict):
    print("\n" + "=" * 70)
    print("  UNIT ROOT TEST RESULTS")
    print("=" * 70)
    fmt = "  {:<28} {:>8} {:>8}   {}"
    print(fmt.format("Series", "ADF p", "KPSS p", "Verdict"))
    print("  " + "-" * 66)
    for key, r in results.items():
        adf_p  = r["ADF"].get("pval", "N/A")
        kpss_p = r["KPSS"].get("pval", "N/A")
        verdict = r["verdict"]
        adf_s  = f"{adf_p:.3f}" if isinstance(adf_p, float) else str(adf_p)
        kpss_s = f"{kpss_p:.3f}" if isinstance(kpss_p, float) else str(kpss_p)
        print(fmt.format(key, adf_s, kpss_s, verdict))
    print()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.2 — Cointegration
# ══════════════════════════════════════════════════════════════════════════════

def _half_life_from_residuals(resid: np.ndarray) -> float:
    resid_lag = resid[:-1]
    resid_now = resid[1:]
    X = sm.add_constant(resid_lag)
    model = sm.OLS(resid_now, X).fit()
    phi = model.params.iloc[1]
    if phi <= 0 or phi >= 1:
        return np.nan
    return -np.log(2) / np.log(phi)


def run_cointegration_tests(n: pd.Series, a: pd.Series) -> dict:
    log.info("--- Cointegration Tests ---")
    results = {}

    # Align
    df = pd.concat([n, a], axis=1).dropna()
    n_arr = df.iloc[:, 0].values
    a_arr = df.iloc[:, 1].values

    # ── Engle-Granger ─────────────────────────────────────────────────
    X = sm.add_constant(a_arr)
    ols = sm.OLS(n_arr, X).fit()
    resid = ols.resid
    ols_beta = float(ols.params.iloc[1])
    ols_alpha = float(ols.params.iloc[0])
    ols_r2 = float(ols.rsquared)

    adf_resid = adfuller(resid, maxlag=cfg.ADF_MAXLAGS, autolag="AIC")
    eg_stat = float(adf_resid[0])
    eg_pval = float(adf_resid[1])

    half_life_h = _half_life_from_residuals(resid)

    dw = float(sm.stats.durbin_watson(resid))

    eg_result = {
        "ols_beta":    round(ols_beta, 4),
        "ols_alpha":   round(ols_alpha, 6),
        "ols_r2":      round(ols_r2, 4),
        "durbin_watson": round(dw, 3),
        "adf_stat":    round(eg_stat, 4),
        "adf_pval":    round(eg_pval, 4),
        "cointegrated_5pct": eg_pval < 0.05,
        "half_life_hours": round(float(half_life_h), 2) if not np.isnan(half_life_h) else None,
    }
    results["engle_granger"] = eg_result

    if abs(dw - 2) > 0.5:
        log.warning(f"[!] Durbin-Watson = {dw:.3f} — autocorrelation present in OLS residuals")

    # ── Johansen ──────────────────────────────────────────────────────
    try:
        joh_data = df.values
        joh = coint_johansen(joh_data, det_order=0, k_ar_diff=1)
        trace_stat  = joh.lr1.tolist()
        trace_cv    = joh.cvt.tolist()    # shape (r, 3) — 90%, 95%, 99%
        maxeig_stat = joh.lr2.tolist()
        maxeig_cv   = joh.cvm.tolist()

        # Rank: count how many trace stats exceed 95% critical value
        rank = sum(
            trace_stat[i] > trace_cv[i][1]
            for i in range(len(trace_stat))
        )
        johansen_result = {
            "trace_stat":       [round(x, 3) for x in trace_stat],
            "trace_cv_90_95_99": [[round(v, 3) for v in row] for row in trace_cv],
            "maxeig_stat":      [round(x, 3) for x in maxeig_stat],
            "maxeig_cv_90_95_99": [[round(v, 3) for v in row] for row in maxeig_cv],
            "rank":             rank,
            "cointegrated":     rank >= 1,
        }
    except Exception as e:
        johansen_result = {"error": str(e)}
        log.warning(f"Johansen test failed: {e}")

    results["johansen"] = johansen_result

    _print_coint_summary(eg_result, johansen_result, half_life_h)
    return results


def _print_coint_summary(eg: dict, joh: dict, hl: float):
    print("\n" + "=" * 70)
    print("  COINTEGRATION TEST RESULTS")
    print("=" * 70)
    print(f"  Engle-Granger ADF on residuals:  stat={eg['adf_stat']:.4f}  p={eg['adf_pval']:.4f}")
    print(f"  OLS beta (NEWSOM ~ AOC):  {eg['ols_beta']:.4f}  R²={eg['ols_r2']:.4f}")
    print(f"  Durbin-Watson: {eg['durbin_watson']:.3f}  (2.0 = no autocorrelation)")
    if hl and not np.isnan(hl):
        print(f"  Half-life of mean reversion: {hl:.1f} hours ({hl/24:.1f} days)")

    if "rank" in joh:
        print(f"\n  Johansen cointegration rank: {joh['rank']}")
        for i, (ts, tc) in enumerate(zip(joh["trace_stat"], joh["trace_cv_90_95_99"])):
            sig = "**" if ts > tc[1] else ""
            print(f"    r≤{i}: trace={ts:.3f}  cv(95%)={tc[1]:.3f} {sig}")

    eg_confirmed = eg.get("cointegrated_5pct", False)
    joh_confirmed = joh.get("cointegrated", False)

    if eg_confirmed and joh_confirmed:
        conf_str = "Cointegration CONFIRMED at 5% via Engle-Granger AND Johansen"
    elif eg_confirmed or joh_confirmed:
        which = "Engle-Granger" if eg_confirmed else "Johansen"
        conf_str = f"Cointegration PARTIALLY confirmed via {which} only — proceed with caution"
    else:
        conf_str = (
            "Cointegration NOT confirmed — proceeding with rolling z-score approach only.\n"
            "  [!] Spurious regression risk if either series is I(1)."
        )
    print(f"\n  VERDICT: {conf_str}")
    print()

    if eg.get("adf_pval", 1) > 0.05:
        print("  [!] ADF p-value on residuals > 0.05 — cointegration is weak")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.3 — Structural Break (Zivot-Andrews)
# ══════════════════════════════════════════════════════════════════════════════

def run_structural_break(n: pd.Series, a: pd.Series) -> dict:
    log.info("--- Zivot-Andrews Structural Break Test ---")
    results = {}
    for label, s in [("NEWSOM", n), ("AOC", a)]:
        try:
            za = zivot_andrews(s.dropna(), maxlag=12, regression="c")
            break_idx = int(za[3])
            break_date = str(s.dropna().index[break_idx])
            results[label] = {
                "stat":       round(float(za[0]), 4),
                "pval":       round(float(za[1]), 4),
                "cv_1":       round(float(za[2]["1%"]), 4),
                "cv_5":       round(float(za[2]["5%"]), 4),
                "cv_10":      round(float(za[2]["10%"]), 4),
                "break_date": break_date,
                "break_found": za[1] < 0.05,
            }
            flag = " ← BREAK FOUND" if za[1] < 0.05 else ""
            log.info(f"  {label}: stat={za[0]:.4f}  p={za[1]:.4f}  break_date={break_date}{flag}")
        except Exception as e:
            results[label] = {"error": str(e)}
            log.warning(f"  Zivot-Andrews failed for {label}: {e}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Hedge Ratios
# ══════════════════════════════════════════════════════════════════════════════

def compute_ols_hedge(n: pd.Series, a: pd.Series) -> dict:
    df = pd.concat([n, a], axis=1).dropna()
    X  = sm.add_constant(df.iloc[:, 1])
    m  = sm.OLS(df.iloc[:, 0], X).fit()
    return {
        "beta":  round(float(m.params.iloc[1]), 4),
        "alpha": round(float(m.params.iloc[0]), 6),
        "r2":    round(float(m.rsquared), 4),
        "dw":    round(float(sm.stats.durbin_watson(m.resid)), 3),
    }


def compute_tls_hedge(n: pd.Series, a: pd.Series) -> dict:
    df  = pd.concat([n, a], axis=1).dropna().values
    cov = np.cov(df.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    min_idx = np.argmin(eigenvalues)
    v = eigenvectors[:, min_idx]
    beta = -v[0] / v[1] if abs(v[1]) > 1e-12 else np.nan
    return {"beta": round(float(beta), 4) if not np.isnan(beta) else None}


def compute_kalman_hedge(n: pd.Series, a: pd.Series) -> tuple:
    """
    State: [beta, alpha]  (2D random walk)
    Observation: newsom_t = beta_t * aoc_t + alpha_t + noise
    Returns (summary_dict, beta_series)
    """
    df = pd.concat([n, a], axis=1).dropna()
    n_arr = df.iloc[:, 0].values
    a_arr = df.iloc[:, 1].values
    T = len(n_arr)

    delta = cfg.KALMAN_DELTA
    R_var = cfg.KALMAN_R_VAR
    Q = np.eye(2) * delta / (1 - delta)   # state noise

    # State [beta, alpha], init at OLS estimate
    ols = sm.OLS(n_arr, sm.add_constant(a_arr)).fit()
    x   = np.array([ols.params[1], ols.params[0]])
    P   = np.eye(2)

    betas  = np.zeros(T)
    alphas = np.zeros(T)

    for t in range(T):
        H = np.array([[a_arr[t], 1.0]])    # observation matrix row

        # Predict
        x_pred = x                          # identity transition
        P_pred = P + Q

        # Update
        S = float(H @ P_pred @ H.T) + R_var
        K = (P_pred @ H.T) / S              # Kalman gain (2,)
        innovation = n_arr[t] - float(H @ x_pred)
        x = x_pred + K.flatten() * innovation
        P = (np.eye(2) - np.outer(K, H)) @ P_pred

        betas[t]  = x[0]
        alphas[t] = x[1]

    beta_series = pd.Series(betas, index=df.index, name="kalman_beta")

    summary = {
        "beta_mean":   round(float(np.mean(betas)), 4),
        "beta_std":    round(float(np.std(betas)),  4),
        "beta_last":   round(float(betas[-1]),       4),
        "alpha_last":  round(float(alphas[-1]),      6),
    }
    return summary, beta_series, pd.Series(alphas, index=df.index, name="kalman_alpha")


def compute_rolling_ols_hedge(n: pd.Series, a: pd.Series, window: int) -> pd.Series:
    df = pd.concat([n, a], axis=1).dropna()
    betas = pd.Series(np.nan, index=df.index, name="rolling_beta")

    for end in range(window, len(df) + 1):
        slice_ = df.iloc[end - window:end]
        X = sm.add_constant(slice_.iloc[:, 1])
        try:
            b = sm.OLS(slice_.iloc[:, 0], X).fit().params.iloc[1]
            betas.iloc[end - 1] = float(b)
        except Exception:
            pass
    return betas


# ── Hedge Ratio Plots ──────────────────────────────────────────────────────────

def plot_kalman_beta(beta_series: pd.Series):
    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.plot(beta_series.index, beta_series, color="#1f77b4", linewidth=0.9)
    ax.axhline(beta_series.mean(), color="black", linestyle="--", linewidth=1.0,
               label=f"Mean β={beta_series.mean():.3f}")
    ax.set_title("Kalman Filter — Dynamic Hedge Ratio β(t)")
    ax.set_ylabel("Hedge ratio β")
    ax.set_xlabel("Date")
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_kalman_hedge_ratio.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


def plot_rolling_beta(rolling_beta: pd.Series, ols_beta: float):
    fig, ax = plt.subplots(figsize=(cfg.FIG_SIZE_W, cfg.FIG_SIZE_H))
    ax.plot(rolling_beta.index, rolling_beta, color="#ff7f0e", linewidth=0.9, label="Rolling OLS β")
    ax.axhline(ols_beta, color="black", linestyle="--", linewidth=1.0,
               label=f"Full-sample OLS β={ols_beta:.3f}")
    ax.set_title("Rolling OLS Hedge Ratio β(t)")
    ax.set_ylabel("Hedge ratio β")
    ax.set_xlabel("Date")
    ax.legend()
    fig.tight_layout()
    out = RD / "plot_rolling_hedge_ratio.png"
    fig.savefig(out, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    log.info(f"  Saved {out.name}")


# ── Main ────────────────────────────────────────────────────────────────────────

def run() -> dict:
    log.info("=== Statistical Tests & Hedge Ratios ===")
    n, a = _load()

    # 3.1 Unit root tests
    ur_results = run_unit_root_tests(n, a)

    # Check if both I(1)
    n_level = ur_results.get("NEWSOM_level", {})
    a_level = ur_results.get("AOC_level", {})
    both_i1 = (
        not n_level.get("ADF", {}).get("reject_null_5pct", True)
        and not a_level.get("ADF", {}).get("reject_null_5pct", True)
    )

    # 3.2 Cointegration (only if both I(1))
    if both_i1:
        coint_results = run_cointegration_tests(n, a)
        half_life_h = coint_results["engle_granger"].get("half_life_hours") or 48
    else:
        log.info("  One or both series are I(0) — skipping Johansen test.")
        print("  [Note] One/both series appear I(0) — using z-score mean reversion without cointegration framework.")
        coint_results = {}
        half_life_h = 48   # default

    # 3.3 Structural break
    break_results = run_structural_break(n, a)
    break_date = None
    for label, br in break_results.items():
        if br.get("break_found"):
            break_date = br["break_date"]
            log.info(f"  Structural break found in {label} at {break_date}")

    # 4.1 OLS hedge
    ols_h = compute_ols_hedge(n, a)
    if abs(ols_h["dw"] - 2) > 0.5:
        log.warning(f"[!] Durbin-Watson on OLS residuals = {ols_h['dw']:.3f} — autocorrelation present")

    # 4.2 TLS
    tls_h = compute_tls_hedge(n, a)

    # 4.3 Kalman
    kalman_h, kalman_beta, kalman_alpha = compute_kalman_hedge(n, a)
    plot_kalman_beta(kalman_beta)
    kalman_beta.to_csv(RD / "kalman_beta.csv")
    kalman_alpha.to_csv(RD / "kalman_alpha.csv")

    # 4.4 Rolling OLS
    roll_window = max(int(half_life_h * cfg.ROLLING_HEDGE_WINDOW_MULTIPLIER),
                      cfg.ROLLING_HEDGE_WINDOW_FLOOR)
    rolling_beta = compute_rolling_ols_hedge(n, a, roll_window)
    plot_rolling_beta(rolling_beta, ols_h["beta"])
    rolling_beta.to_csv(RD / "rolling_beta.csv")

    # 4.5 Summary table
    print("\n" + "=" * 60)
    print("  HEDGE RATIO COMPARISON")
    print("=" * 60)
    print(f"  {'Method':<30} {'Beta':>10}")
    print("  " + "-" * 42)
    print(f"  {'OLS (full sample)':<30} {ols_h['beta']:>10.4f}")
    print(f"  {'TLS / Orthogonal':<30} {tls_h.get('beta', 'N/A'):>10}")
    print(f"  {'Kalman (latest)':<30} {kalman_h['beta_last']:>10.4f}")
    print(f"  {'Kalman (mean)':<30} {kalman_h['beta_mean']:>10.4f}")
    print()

    all_results = {
        "unit_root":        ur_results,
        "cointegration":    coint_results,
        "structural_break": break_results,
        "hedge_ratios": {
            "ols":    ols_h,
            "tls":    tls_h,
            "kalman": kalman_h,
        },
        "half_life_hours": float(half_life_h),
        "break_date":      break_date,
    }

    with open(RD / "stat_test_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    log.info("=== Statistical tests complete ===")
    return all_results


if __name__ == "__main__":
    run()

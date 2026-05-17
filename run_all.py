"""
run_all.py — Run the full Kalshi pairs trading pipeline end-to-end.

Usage:
    python run_all.py
    python run_all.py --skip-download   # use cached CSV files in results/

Pipeline:
    1. Data Acquisition  (01_data_acquisition.py)
    2. EDA               (02_eda.py)
    3. Statistical Tests (03_statistical_tests.py)
    4. Signal Generation (04_signal_generation.py)
    5. Backtest          (05_backtest.py)
    6. Performance       (06_performance.py)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

_log_file = _HERE / "results" / "run.log"
_log_file.parent.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_log_file, mode="w"),
    ],
)
log = logging.getLogger("run_all")


def _step(name: str, fn, *args, **kwargs):
    log.info("=" * 60)
    log.info(f"  STEP: {name}")
    log.info("=" * 60)
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        log.info(f"  {name} complete ({elapsed:.1f}s)")
        return result
    except SystemExit:
        raise
    except Exception as e:
        log.error(f"  {name} FAILED: {e}", exc_info=True)
        raise


def main():
    parser = argparse.ArgumentParser(description="Kalshi NEWSOM/AOC Pairs Trading Pipeline")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip API download; use cached CSVs in results/",
    )
    args = parser.parse_args()

    t_start = time.time()
    log.info("=" * 60)
    log.info("  KALSHI PAIRS TRADING — NEWSOM vs. AOC")
    log.info("  Full pipeline starting…")
    log.info("=" * 60)

    import config as cfg

    # ── Step 1: Data ───────────────────────────────────────────────────────────
    if args.skip_download:
        aligned_path = cfg.RESULTS_DIR / "aligned_pairs_data.csv"
        if not aligned_path.exists():
            log.error(
                "--skip-download specified but aligned_pairs_data.csv not found in results/. "
                "Run without --skip-download first."
            )
            sys.exit(1)
        log.info("  Skipping download — using cached data.")
    else:
        import importlib
        da = importlib.import_module("01_data_acquisition")
        _step("Data Acquisition", da.run)

    # ── Step 2: EDA ────────────────────────────────────────────────────────────
    import importlib
    eda = importlib.import_module("02_eda")
    eda_result = _step("EDA", eda.run)

    # ── Step 3: Statistical Tests ──────────────────────────────────────────────
    st = importlib.import_module("03_statistical_tests")
    stat_result = _step("Statistical Tests & Hedge Ratios", st.run)

    break_date = stat_result.get("break_date")
    if break_date:
        # Re-run EDA plots with break date marked
        _step("EDA (with break date)", eda.run, break_date=break_date)

    # ── Step 4: Signal Generation ──────────────────────────────────────────────
    sg = importlib.import_module("04_signal_generation")
    _step("Signal Generation", sg.run)

    # ── Step 5: Backtest ───────────────────────────────────────────────────────
    bt = importlib.import_module("05_backtest")
    bt_result = _step("Backtest", bt.run)

    # ── Step 6: Performance ────────────────────────────────────────────────────
    perf = importlib.import_module("06_performance")
    metrics = _step("Performance & Visualizations", perf.run)

    # ── Final Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    log.info("=" * 60)
    log.info(f"  Pipeline complete in {elapsed:.1f}s")
    log.info(f"  Sharpe: {metrics.get('sharpe', 'N/A')}  |  "
             f"Net P&L: ${metrics.get('total_net_pnl', 0):,.2f}  |  "
             f"MDD: ${metrics.get('mdd', 0):,.2f}")
    log.info(f"  All outputs in: {cfg.RESULTS_DIR.resolve()}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()

"""
config.py — All parameters for the Kalshi pairs trading pipeline.
Edit this file to change any setting; all other modules import from here.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Kalshi API ─────────────────────────────────────────────────────────────────
KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# Kalshi v2 uses RSA-based authentication. You need both:
#   1. KALSHI_KEY_ID   — the API Key ID shown in your Kalshi dashboard
#   2. KALSHI_KEY_FILE — path to the private key .pem file you downloaded
#
# How to get them:
#   → kalshi.com → log in → Settings → API Keys → Create Key
#   → Copy the Key ID shown, download the private key .pem file
#
# Set via environment variables (recommended) or edit directly below:
import os as _os
KALSHI_KEY_ID   = _os.environ.get("KALSHI_KEY_ID", "your-api-key-id-here")
KALSHI_KEY_FILE = Path(_os.environ.get("KALSHI_KEY_FILE", str(BASE_DIR / "privateKey.txt")))

# ── Manual Ticker Override ─────────────────────────────────────────────────────
# If you know the exact Kalshi market tickers, set them here to skip the API
# search entirely. Leave as "" to search programmatically (requires API key).
# Find tickers by browsing https://kalshi.com and copying from the URL.
NEWSOM_TICKER = "KXPRESNOMD-28-GN"
AOC_TICKER    = "KXPRESNOMD-28-AOC"

# Tickers to search for (used only if manual tickers above are not set)
SEARCH_KEYWORDS = ["Newsom", "AOC", "Ocasio-Cortez", "2028", "Democratic"]

# ── Data ───────────────────────────────────────────────────────────────────────
CANDLE_PERIOD_MINUTES_PRIMARY   = 60    # 1H candles (primary dataset)
CANDLE_PERIOD_MINUTES_SECONDARY = 1440  # 1D candles (slow-signal reference)

FORWARD_FILL_LIMIT_HOURS = 2    # max gap to forward-fill before dropping row
MIN_OBSERVATIONS         = 500  # warn and relax train/test split below this

# ── Walk-Forward Split ─────────────────────────────────────────────────────────
TRAIN_FRAC     = 0.70   # 70% in-sample; drops to 0.60 if <MIN_OBSERVATIONS
TRAIN_FRAC_MIN = 0.60   # used when data is thin

# ── Statistical Tests ──────────────────────────────────────────────────────────
ADF_MAXLAGS  = 24   # max lags for ADF automatic selection (AIC)
ACF_LAGS     = 48   # lags for ACF/PACF plots (= 2 trading days at 1H)

# ── Hedge Ratio ────────────────────────────────────────────────────────────────
ROLLING_HEDGE_WINDOW_MULTIPLIER = 2    # rolling OLS window = half_life * this
ROLLING_HEDGE_WINDOW_FLOOR      = 30   # minimum hours for rolling hedge window

# Kalman filter noise parameters (tuned for prediction market price series)
KALMAN_DELTA = 1e-4   # state-transition variance (how fast beta can drift)
KALMAN_R_VAR = 1e-3   # observation noise variance

# ── Signal Generation ──────────────────────────────────────────────────────────
ZSCORE_WINDOW_MULTIPLIER = 2    # rolling z-score window = half_life * this
ZSCORE_WINDOW_FLOOR      = 30   # minimum hours

# Base-case thresholds
ENTRY_Z = 2.0
EXIT_Z  = 0.5
STOP_Z  = 3.5

MIN_HOLDING_HOURS = 1   # minimum bars between entry and exit

# Grid search combinations tested in backtest
ENTRY_GRID = [1.5, 2.0, 2.5]
EXIT_GRID  = [0.0, 0.5, 1.0]
STOP_GRID  = [3.5, 4.0]

# ── Backtest ───────────────────────────────────────────────────────────────────
NOTIONAL_PER_LEG = 1_000.0   # $1,000 per leg

# Transaction costs
TAKER_FEE_BPS       = 7      # Kalshi taker fee (bps of dollar wagered)
BID_ASK_HALF_SPREAD = 0.01   # $0.01 per leg per trade (half-spread slippage)

# Monte Carlo
MC_PERMUTATIONS  = 200
MC_BLOCK_LENGTH  = None      # set to half_life (computed at runtime)

# ── Performance ────────────────────────────────────────────────────────────────
RISK_FREE_RATE   = 0.05      # annualised, for Sharpe computation
HOURS_PER_YEAR   = 24 * 365  # 8,760

# ── Plot Style ─────────────────────────────────────────────────────────────────
PLOT_DPI    = 150
PLOT_STYLE  = "seaborn-v0_8-whitegrid"
FIG_SIZE_W  = 12
FIG_SIZE_H  =  5

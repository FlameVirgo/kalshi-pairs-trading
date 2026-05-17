# Kalshi Pairs Trading — NEWSOM vs. AOC (2028 Democratic Nominee)

A statistical pairs trading system for Kalshi prediction market contracts, trading the spread between Gavin Newsom (`KXPRESNOMD-28-GN`) and Alexandria Ocasio-Cortez (`KXPRESNOMD-28-AOC`) as candidates for the 2028 Democratic Presidential nomination.

---

## What it does

The pipeline trades the mean-reverting spread between two correlated prediction market contracts. When one candidate's probability moves too far from the historical relationship with the other, the strategy bets on convergence — buying the underpriced leg and selling the overpriced leg.

**Core methodology:**
- Kalman filter for dynamic hedge ratio estimation
- Ornstein-Uhlenbeck half-life to set z-score window (48h)
- Entry at |z| > 2.0, exit at |z| < 0.5, stop-loss at |z| > 3.5
- Transaction costs modelled: 7bps taker fee + $0.01/leg bid-ask slippage
- Walk-forward validation (70% in-sample / 30% out-of-sample)
- Monte Carlo block-bootstrap permutation test (200 permutations, 48h block length)

---

## Pipeline structure

| File | Purpose |
|------|---------|
| `config.py` | All parameters — edit here, nowhere else |
| `01_data_acquisition.py` | Pull hourly candles from Kalshi elections API |
| `02_eda.py` | Exploratory plots: raw prices, spread, ACF/PACF, rolling correlation |
| `03_statistical_tests.py` | ADF/KPSS/PP unit root, Zivot-Andrews structural break, Kalman + rolling hedge ratio |
| `04_signal_generation.py` | Z-score computation, entry/exit signals |
| `05_backtest.py` | Walk-forward backtest, grid search, Monte Carlo permutation test |
| `06_performance.py` | P&L curves, drawdown, trade distribution, monthly returns, summary report |
| `run_all.py` | Runs the full pipeline end-to-end |

---

## Setup

### 1. Install dependencies

```bash
pip install requests pandas numpy scipy statsmodels scikit-learn matplotlib cryptography
```

### 2. Configure credentials

Edit `config.py`:

```python
KALSHI_KEY_ID   = "your-api-key-id"
KALSHI_KEY_FILE = BASE_DIR / "privateKey.txt"   # path to your RSA private key
```

Get your API key at [kalshi.com](https://kalshi.com) → Settings → API Keys → Create Key. Download the private key `.pem` file and save it as `privateKey.txt` in this directory.

**Never commit `privateKey.txt` to version control.** It is excluded by `.gitignore`.

### 3. Run

```bash
python3 run_all.py
```

The first run downloads data from the Kalshi API (~30 seconds). Subsequent runs use cached CSVs. The Monte Carlo test (~4 minutes for 200 permutations) is the slowest step.

All outputs land in `results/`.

---

## Results (as of May 2026)

Backtested on 7,499 hourly bars from 2024-11-07 to 2026-05-17 (~0.86 years):

| Metric | Value |
|--------|-------|
| Total Net P&L | $11,612 |
| Annualised Return | $13,567 / year |
| **Sharpe Ratio** | **12.47** |
| Sortino Ratio | 16.73 |
| Calmar Ratio | 133.3 |
| Max Drawdown | -$101.76 |
| Win Rate | 86.8% |
| Profit Factor | 23.3 |
| Total Trades | 273 |
| Avg Holding Period | 5.4 hours |
| MC p-value | 0.000 (significant) |

---

## Important caveats

**The Sharpe ratio of 12.47 should be interpreted with caution.** Several structural features of this trade inflate the apparent risk-adjusted return:

1. **Short history.** Less than one year of data means regime estimates are fragile. The strategy has not been tested through a major news shock (indictment, withdrawal, health event) that could permanently reprice one contract.

2. **Thin liquidity.** Prediction market contracts have wide bid-ask spreads and shallow order books. Slippage at the $1,000/leg notional modelled here would be substantially worse at larger size. The strategy is not scalable.

3. **Structural break at market open.** The Zivot-Andrews test detects a break on 2024-11-08 (day after market launch). The spread's stationarity properties emerged as prices discovered their equilibrium — this may not persist.

4. **Small dollar P&L.** $11,612 over ~10 months on a $2,000 capital base is impressive percentage-wise but trivial in absolute terms. Execution friction at scale would eliminate the edge.

5. **Look-ahead risk in parameter selection.** Half-life, z-score window, and threshold grid search are computed on the full dataset before walk-forward validation. Truly out-of-sample performance on future data will be lower.

**This is a research backtest, not a live trading system.** Do not size real capital based on these backtested results.

---

## Output files (in `results/`)

- `aligned_pairs_data.csv` — cleaned hourly price series
- `spread_zscore.csv` — z-score signal series with entry/exit flags
- `performance_summary.txt` — full tearsheet
- `plot_*.png` — all charts (raw prices, spread, ACF, Kalman hedge ratio, z-score signals, P&L, drawdown, trade distribution, monthly returns, MC Sharpe distribution)

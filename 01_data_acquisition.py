"""
01_data_acquisition.py — Pull Kalshi market data for NEWSOM vs. AOC pairs trade.

Usage:
    python 01_data_acquisition.py

Outputs (all in results/):
    raw_newsom_candles.csv
    raw_aoc_candles.csv
    raw_newsom_trades.csv
    raw_aoc_trades.csv
    aligned_pairs_data.csv
"""

import base64
import os
import sys
import time
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── API Client ──────────────────────────────────────────────────────────────────

def _headers(method: str = "GET", path: str = "/") -> dict:
    """
    Build authenticated headers for a Kalshi API request.

    Uses RSA signing if kalshi.pem is present; otherwise falls back to
    Bearer token auth using the Key ID directly.
    """
    key_id = cfg.KALSHI_KEY_ID or os.environ.get("KALSHI_KEY_ID", "")

    if not key_id:
        log.warning("No Kalshi Key ID set — requests will fail with 401.")
        return {"Content-Type": "application/json", "Accept": "application/json"}

    base = {"Content-Type": "application/json", "Accept": "application/json"}

    # RSA signing (if .pem file is available)
    pem_path = Path(cfg.KALSHI_KEY_FILE)
    if pem_path.exists():
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding as crypto_padding
            with open(pem_path, "rb") as f:
                private_key = serialization.load_pem_private_key(f.read(), password=None)
            timestamp_ms = int(time.time() * 1000)
            full_path = "/trade-api/v2" + path
            message   = f"{timestamp_ms}{method.upper()}{full_path}".encode()
            signature = base64.b64encode(
                private_key.sign(message, crypto_padding.PKCS1v15(), hashes.SHA256())
            ).decode()
            return {**base,
                    "KALSHI-ACCESS-KEY":       key_id,
                    "KALSHI-ACCESS-TIMESTAMP": str(timestamp_ms),
                    "KALSHI-ACCESS-SIGNATURE": signature}
        except Exception as e:
            log.warning(f"RSA signing failed ({e}) — falling back to Bearer auth")

    # Bearer token fallback (works for some Kalshi endpoints)
    return {**base, "Authorization": f"Bearer {key_id}"}


def _get(endpoint: str, params: dict = None, retries: int = 3) -> dict:
    url = cfg.KALSHI_BASE_URL + endpoint
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=_headers("GET", endpoint), params=params or {}, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** attempt
                log.warning(f"Rate limited — waiting {wait}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            log.warning(f"Request failed ({e}), retrying…")
            time.sleep(1)
    return {}


# ── Ticker Discovery ────────────────────────────────────────────────────────────

def find_tickers() -> tuple:
    """
    Search for NEWSOM and AOC 2028 Democratic nominee markets.
    Returns (newsom_ticker, aoc_ticker).
    Prints all candidates found.
    """
    # Use manual overrides if set in config.py
    if cfg.NEWSOM_TICKER and cfg.AOC_TICKER:
        log.info(f"  Using manual tickers from config.py: {cfg.NEWSOM_TICKER} / {cfg.AOC_TICKER}")
        return cfg.NEWSOM_TICKER, cfg.AOC_TICKER

    log.info("=== Searching for NEWSOM and AOC market tickers ===")
    all_markets = []

    # Try searching via the markets endpoint with various keywords
    for kw in cfg.SEARCH_KEYWORDS:
        try:
            data = _get("/markets", {"limit": 100, "status": "all", "search": kw})
            markets = data.get("markets", [])
            all_markets.extend(markets)
            log.info(f"  Keyword '{kw}': {len(markets)} markets found")
        except Exception as e:
            log.warning(f"  Keyword '{kw}' search failed: {e}")

    # Deduplicate by ticker
    seen = set()
    unique = []
    for m in all_markets:
        t = m.get("ticker", "")
        if t and t not in seen:
            seen.add(t)
            unique.append(m)

    if not unique:
        # Try event-level search
        log.info("  Markets endpoint returned nothing — trying events endpoint…")
        for kw in cfg.SEARCH_KEYWORDS:
            try:
                data = _get("/events", {"limit": 100, "status": "all", "search": kw})
                events = data.get("events", [])
                for ev in events:
                    for m in ev.get("markets", []):
                        t = m.get("ticker", "")
                        if t and t not in seen:
                            seen.add(t)
                            unique.append(m)
            except Exception as e:
                log.warning(f"  Events keyword '{kw}' failed: {e}")

    print("\n" + "=" * 60)
    print("  ALL CANDIDATES FOUND")
    print("=" * 60)
    if not unique:
        print("  No markets found for any search keyword.")
    for m in unique:
        ticker = m.get("ticker", "N/A")
        title  = m.get("title",  m.get("subtitle", "N/A"))
        status = m.get("status", "N/A")
        print(f"  {ticker:<40} {status:<12} {title}")
    print("=" * 60 + "\n")

    # Try to identify the two tickers
    newsom_ticker = _pick_ticker(unique, ["newsom", "gavin"])
    aoc_ticker    = _pick_ticker(unique, ["aoc", "ocasio", "cortez", "alexandria"])

    if newsom_ticker is None or aoc_ticker is None:
        missing = []
        if newsom_ticker is None:
            missing.append("NEWSOM (search terms: newsom, gavin)")
        if aoc_ticker is None:
            missing.append("AOC (search terms: aoc, ocasio, cortez, alexandria)")
        print(
            "\nERROR: Could not automatically identify the following tickers:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + "\n\nPlease set NEWSOM_TICKER and AOC_TICKER manually in config.py "
            "after verifying the candidate list above."
        )
        sys.exit(1)

    log.info(f"  NEWSOM ticker → {newsom_ticker}")
    log.info(f"  AOC ticker    → {aoc_ticker}")
    return newsom_ticker, aoc_ticker


def _pick_ticker(markets: list, keywords: list) -> str:
    for m in markets:
        text = (
            (m.get("ticker", "") + " " + m.get("title", "") + " " + m.get("subtitle", ""))
            .lower()
        )
        if any(kw in text for kw in keywords):
            return m["ticker"]
    return None


# ── Candlestick Fetching ────────────────────────────────────────────────────────

def _series_from_ticker(ticker: str) -> str:
    """Extract series ticker from market ticker e.g. KXPRESNOMD-28-GN → KXPRESNOMD."""
    return ticker.split("-")[0]


def fetch_candles(ticker: str, period_minutes: int) -> pd.DataFrame:
    """
    Pull full candlestick history using the elections API:
      GET /series/{series}/markets/{ticker}/candlesticks
    Requires start_ts + end_ts; max 5000 candles per call — paginate by time.
    Prices are already in dollars on this API (no /100 needed).
    """
    log.info(f"  Fetching candles: {ticker}  period={period_minutes}m")
    series   = _series_from_ticker(ticker)
    endpoint = f"/series/{series}/markets/{ticker}/candlesticks"

    # Market opened 2024-11-06; start slightly before to be safe
    chunk_seconds = 5000 * period_minutes * 60
    start_ts = int(time.mktime(time.strptime("2024-11-01", "%Y-%m-%d")))
    end_ts   = int(time.time())

    all_candles = []
    chunk_start = start_ts

    while chunk_start < end_ts:
        chunk_end = min(chunk_start + chunk_seconds, end_ts)
        params = {
            "period_interval": period_minutes,
            "start_ts":        chunk_start,
            "end_ts":          chunk_end,
        }
        try:
            data = _get(endpoint, params)
        except Exception as e:
            log.error(f"  Candle fetch failed for {ticker}: {e}")
            break

        candles = data.get("candlesticks", [])
        all_candles.extend(candles)
        log.debug(f"    … {len(all_candles)} candles  (chunk end {chunk_end})")
        chunk_start = chunk_end
        time.sleep(0.15)

    if not all_candles:
        log.warning(f"  No candlestick data returned for {ticker}")
        return pd.DataFrame()

    df = pd.DataFrame(all_candles)
    df = _normalize_candles(df)
    log.info(f"  {ticker}: {len(df)} candles  ({df.index[0]} → {df.index[-1]})")
    return df


def _normalize_candles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elections API candle shape:
      end_period_ts, price:{open_dollars, high_dollars, low_dollars, close_dollars},
      volume_fp, open_interest_fp
    Prices are already in dollars.
    """
    # Timestamp
    df["timestamp"] = pd.to_datetime(df["end_period_ts"], unit="s", utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Unpack nested price dict
    if "price" in df.columns:
        price_df = pd.json_normalize(df["price"].tolist())
        price_df.index = df.index
        df["open"]  = pd.to_numeric(price_df.get("open_dollars",  price_df.get("mean_dollars")), errors="coerce")
        df["high"]  = pd.to_numeric(price_df.get("high_dollars"),  errors="coerce")
        df["low"]   = pd.to_numeric(price_df.get("low_dollars"),   errors="coerce")
        df["close"] = pd.to_numeric(price_df.get("close_dollars"), errors="coerce")

    df["volume"]        = pd.to_numeric(df.get("volume_fp"),        errors="coerce")
    df["open_interest"] = pd.to_numeric(df.get("open_interest_fp"), errors="coerce")

    keep = [c for c in ["open", "high", "low", "close", "volume", "open_interest"] if c in df.columns]
    return df[keep]


# ── Trade History Fetching ──────────────────────────────────────────────────────

def fetch_trades(ticker: str) -> pd.DataFrame:
    """Pull full trade-level history via cursor pagination."""
    log.info(f"  Fetching trades: {ticker}")
    series   = _series_from_ticker(ticker)
    endpoint = f"/series/{series}/markets/{ticker}/trades"
    all_trades = []
    cursor = None

    while True:
        params = {"limit": 1000}
        if cursor:
            params["cursor"] = cursor

        try:
            data = _get(endpoint, params)
        except Exception as e:
            log.warning(f"  Trade history unavailable for {ticker} ({e}) — skipping")
            return pd.DataFrame()

        trades = data.get("trades", [])
        if not trades:
            break

        all_trades.extend(trades)
        cursor = data.get("cursor")
        if not cursor:
            break
        time.sleep(0.1)

    if not all_trades:
        log.warning(f"  No trade data returned for {ticker}")
        return pd.DataFrame()

    df = pd.DataFrame(all_trades)
    # Normalize price cents → dollars
    for col in ["yes_price", "no_price", "price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    if "created_time" in df.columns:
        df["created_time"] = pd.to_datetime(df["created_time"], utc=True, errors="coerce")
        df = df.sort_values("created_time").reset_index(drop=True)

    log.info(f"  {ticker}: {len(df)} trades")
    return df


# ── Alignment ───────────────────────────────────────────────────────────────────

def align_series(df_newsom: pd.DataFrame, df_aoc: pd.DataFrame) -> pd.DataFrame:
    """
    Join both hourly candle series on a shared timestamp index.
    Forward-fill gaps <= FORWARD_FILL_LIMIT_HOURS, drop larger gaps.
    """
    log.info("=== Aligning series ===")

    close_n = df_newsom["close"].rename("newsom_close")
    close_a = df_aoc["close"].rename("aoc_close")

    aligned = pd.concat([close_n, close_a], axis=1)

    # Forward-fill small gaps
    limit = cfg.FORWARD_FILL_LIMIT_HOURS
    aligned = aligned.ffill(limit=limit)

    # Drop rows where either series still has NaN (gap > limit)
    n_before = len(aligned)
    aligned = aligned.dropna()
    n_dropped = n_before - len(aligned)
    if n_dropped:
        log.info(f"  Dropped {n_dropped} rows with gaps > {limit}h in either series")

    # Also carry over volume and open_interest if available
    for col in ["volume", "open_interest"]:
        if col in df_newsom.columns:
            aligned[f"newsom_{col}"] = df_newsom[col].reindex(aligned.index).ffill(limit=limit)
        if col in df_aoc.columns:
            aligned[f"aoc_{col}"] = df_aoc[col].reindex(aligned.index).ffill(limit=limit)

    n = len(aligned)
    log.info(f"  Aligned dataset: {n} hourly observations")
    if n < cfg.MIN_OBSERVATIONS:
        log.warning(
            f"[!] Only {n} observations — below minimum of {cfg.MIN_OBSERVATIONS}. "
            "Walk-forward split will be relaxed to 60/40."
        )

    return aligned


# ── Main ────────────────────────────────────────────────────────────────────────

def run():
    log.info("=" * 60)
    log.info("  KALSHI DATA ACQUISITION — NEWSOM vs. AOC")
    log.info("=" * 60)

    # 1. Discover tickers
    newsom_ticker, aoc_ticker = find_tickers()

    # 2. Pull hourly candles (primary)
    df_newsom_h = fetch_candles(newsom_ticker, cfg.CANDLE_PERIOD_MINUTES_PRIMARY)
    df_aoc_h    = fetch_candles(aoc_ticker,    cfg.CANDLE_PERIOD_MINUTES_PRIMARY)

    # 3. Pull daily candles (secondary reference)
    df_newsom_d = fetch_candles(newsom_ticker, cfg.CANDLE_PERIOD_MINUTES_SECONDARY)
    df_aoc_d    = fetch_candles(aoc_ticker,    cfg.CANDLE_PERIOD_MINUTES_SECONDARY)

    # 4. Pull trade histories
    df_newsom_trades = fetch_trades(newsom_ticker)
    df_aoc_trades    = fetch_trades(aoc_ticker)

    # 5. Save raw files
    rd = cfg.RESULTS_DIR
    df_newsom_h.to_csv(rd / "raw_newsom_candles.csv")
    df_aoc_h.to_csv(rd / "raw_aoc_candles.csv")
    if not df_newsom_trades.empty:
        df_newsom_trades.to_csv(rd / "raw_newsom_trades.csv", index=False)
    if not df_aoc_trades.empty:
        df_aoc_trades.to_csv(rd / "raw_aoc_trades.csv", index=False)
    log.info("  Raw CSVs saved.")

    # 6. Align and save
    if df_newsom_h.empty or df_aoc_h.empty:
        log.error("Cannot align — one or both hourly candle datasets are empty.")
        sys.exit(1)

    aligned = align_series(df_newsom_h, df_aoc_h)
    aligned.to_csv(rd / "aligned_pairs_data.csv")
    log.info(f"  aligned_pairs_data.csv saved ({len(aligned)} rows)")

    # 7. Save ticker info for downstream modules
    ticker_info = {"newsom": newsom_ticker, "aoc": aoc_ticker}
    import json
    with open(rd / "tickers.json", "w") as f:
        json.dump(ticker_info, f, indent=2)

    log.info("=== Data acquisition complete ===")
    return aligned


if __name__ == "__main__":
    run()

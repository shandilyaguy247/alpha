# data.py
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List
import pandas as pd
import yfinance as yf
import yaml

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def _safe_to_csv(df: pd.DataFrame, p: Path):
    try:
        df.to_csv(p, index=False)
    except Exception:
        pass

def _download_one_stooq(ticker: str, start, end) -> pd.DataFrame:
    """
    Try Stooq first (daily OHLC, generous limits).
    Stooq sometimes prefers .US suffix. We try both.
    Returns MultiIndex (Date, Ticker) OHLCV or empty DF.
    """
    try:
        from pandas_datareader import data as web
    except Exception:
        return pd.DataFrame()

    def _try(sym: str) -> pd.DataFrame:
        try:
            df = web.DataReader(sym, "stooq", start=start, end=end)
            # Stooq returns most-recent-first; sort ascending by date
            if df is not None and not df.empty:
                df = df.sort_index()
                # Normalize column names
                cols = {c: c.title() for c in df.columns}
                df = df.rename(columns=cols)
                if not {"Open","High","Low","Close","Volume"}.issubset(df.columns):
                    return pd.DataFrame()
                # Add Ticker, set MultiIndex
                df["Ticker"] = ticker
                return df.reset_index().set_index(["Date","Ticker"]).sort_index()[["Open","High","Low","Close","Volume"]]
            return pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    # Try raw ticker and ticker.US variant
    df = _try(ticker)
    if df.empty:
        df = _try(f"{ticker}.US")
    return df

def _download_one_yf(ticker: str, start, end, auto_adjust=True, max_retries=7) -> pd.DataFrame:
    """
    Yahoo fallback with exponential backoff and explicit cooldown on 429s.
    """
    backoff = 2.0
    cooldown_long = 60.0
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                auto_adjust=auto_adjust,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                raise RuntimeError("Empty data")
            df = df.rename(columns=str.title)
            needed = {"Open", "High", "Low", "Close", "Volume"}
            if not needed.issubset(df.columns):
                raise RuntimeError(f"Missing cols for {ticker}: {df.columns.tolist()}")
            df["Ticker"] = ticker
            df = df.reset_index().set_index(["Date", "Ticker"]).sort_index()
            return df[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:
            msg = str(e)
            if attempt == max_retries:
                return pd.DataFrame()
            if "Too Many Requests" in msg or "Rate limited" in msg:
                time.sleep(cooldown_long)
            time.sleep(backoff + random.uniform(0, 0.5))
            backoff *= 1.8

def _download_one_any(ticker: str, start, end, auto_adjust=True) -> pd.DataFrame:
    """
    Try Stooq first, then Yahoo as fallback.
    """
    df = _download_one_stooq(ticker, start, end)
    if not df.empty:
        return df
    return _download_one_yf(ticker, start, end, auto_adjust=auto_adjust)

def fetch_prices_universe(tickers: List[str], start, end, cache_dir="cache", batch_size=20, auto_adjust=True) -> pd.DataFrame:
    """
    Robust, cache-first downloader. Per-ticker CSV cache stored as cache/PX_<TICKER>.csv
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    out_frames = []
    downloaded = 0
    skipped = []

    total = len(tickers)
    for idx, t in enumerate(tickers, 1):
        print(f"[data] {idx}/{total} {t}: checking cache...", flush=True)
        cache_file = Path(cache_dir) / f"PX_{t}.csv"

        # 1) Use cache if present
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file, parse_dates=["Date"])
                if not df.empty:
                    print(f"[data] {t}: from cache ({len(df)} rows)", flush=True)
                    df["Ticker"] = t
                    out_frames.append(
                        df.set_index(["Date", "Ticker"]).sort_index()[["Open","High","Low","Close","Volume"]]
                    )
                    continue
            except Exception:
                cache_file.unlink(missing_ok=True)

        # 2) Download (Stooq first, then Yahoo)
        print(f"[data] {t}: downloading (Stooq→Yahoo fallback)...", flush=True)
        df_one = _download_one_any(t, start, end, auto_adjust=auto_adjust)
        if not df_one.empty:
            try:
                df_one.reset_index().to_csv(cache_file, index=False)
            except Exception:
                pass
            out_frames.append(df_one)
            downloaded += 1
            print(f"[data] {t}: ok ({len(df_one)} rows)", flush=True)
        else:
            skipped.append(t)
            print(f"[data] {t}: skipped (no data / rate-limited)", flush=True)

        # 3) Gentle throttle (keeps providers happy)
        time.sleep(0.2)
        if downloaded and downloaded % 30 == 0:
            time.sleep(3.5)

    if skipped:
        print(f"Note: {len(skipped)} symbols skipped this run (no data or rate-limited), e.g. {skipped[:5]}", flush=True)

    if not out_frames:
        return pd.DataFrame()
    return pd.concat(out_frames).sort_index()

def pivot_close(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert MultiIndex OHLCV (Date, Ticker) -> wide Close price matrix (rows=Date, cols=Ticker).
    """
    if prices_df is None or prices_df.empty:
        return pd.DataFrame()
    return prices_df["Close"].unstack("Ticker").sort_index()

def load_cached_prices(tickers: list[str], cache_dir="cache") -> pd.DataFrame:
    """
    Strict cache loader: reads cache/PX_<TICKER>.csv files only.
    Raises if a requested ticker is missing from cache.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    frames = []
    missing = []
    for t in tickers:
        p = Path(cache_dir) / f"PX_{t}.csv"
        if not p.exists():
            missing.append(t); continue
        df = pd.read_csv(p, parse_dates=["Date"])
        if df.empty:
            continue
        df["Ticker"] = t
        frames.append(df.set_index(["Date","Ticker"]).sort_index()[["Open","High","Low","Close","Volume"]])
    if missing:
        raise FileNotFoundError(f"Missing cached files for: {missing[:10]}{'...' if len(missing)>10 else ''}")
    if not frames:
        raise RuntimeError("No cached price files loaded.")
    return pd.concat(frames).sort_index()

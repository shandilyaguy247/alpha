import math
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
from utils import ensure_dir, first_trading_day_of_month, bps
from data import load_cached_prices, load_config, pivot_close
from universe import build_universe
from indicators import atr_from_ohlc
from risk import enforce_kill_switch, compute_adtv
from strategy import MomentumTrendStrategy

def _rebalance_points(dates, frequency, day_rule):
    if frequency == "monthly":
        return [i for i in range(len(dates)) if i in first_trading_day_of_month(dates)]
    elif frequency == "weekly":
        marks = []
        prev = None
        for i, d in enumerate(dates):
            key = (d.isocalendar()[0], d.isocalendar()[1])
            if key != prev:
                marks.append(i)
                prev = key
        return marks
    else:
        raise ValueError("Unsupported frequency")

def _symbols_with_cache(symbols, cache_dir: Path):
    """Filter to symbols that have a PX_<TICKER>.csv in cache."""
    have, miss = [], []
    for s in symbols:
        p = cache_dir / f"PX_{s}.csv"
        (have if p.exists() else miss).append(s)
    return have, miss

def run_backtest(cfg_path="config.yaml"):
    print("[run] loading config & preparing dirs...")
    cfg = load_config(cfg_path)
    out_dir = Path(cfg["out_dir"]); cache_dir = Path(cfg["cache_dir"])
    ensure_dir(out_dir); ensure_dir(cache_dir)

    # 1) Build base symbol universe (constituents or full listings)
    print("[run] building base universe...")
    base_uni = build_universe(cfg)  # columns: Symbol, Company, Sector, ETF, Exchange
    symbols_all = base_uni["Symbol"].dropna().astype(str).unique().tolist()
    print(f"[run] universe size: {len(symbols_all)}")

    # Cap by config (this mirrors download_data.py behavior)
    cap = cfg["universe"]["max_universe_tickers"]
    symbols_capped = symbols_all[:cap]
    print(f"[run] applying cap from config: {cap} -> taking first {len(symbols_capped)} symbols")

    # Only load symbols that have cached files
    have, miss = _symbols_with_cache(symbols_capped, cache_dir)
    if miss:
        print(f"[warn] {len(miss)} symbols missing from cache (will skip), e.g. {miss[:6]}")
        print("[warn] If you want them included, run download_data.py again to fill the cache.")

    symbols = have
    if not symbols:
        raise RuntimeError("No cached symbols available. Run download_data.py first to seed the cache.")

    # 2) Pull price history for the filtered universe (cache only)
    print("[run] loading OHLC from cache (no network)...")
    ohlc = load_cached_prices(symbols, cache_dir=cfg["cache_dir"])
    if ohlc.empty:
        raise RuntimeError("No OHLC data loaded from cache. Check cache directory or rerun download_data.py.")

    # 3) Liquidity / price filters (on most recent window)
    print("[run] building close matrix & applying price/liquidity filters...")
    close = pivot_close(ohlc)
    latest = close.dropna(how="all").iloc[-1]
    keep_by_price = latest[latest >= cfg["universe"]["min_price"]].index.tolist()

    # compute ADTV for candidates
    eligible = []
    for t in keep_by_price:
        try:
            df_t = ohlc.xs(t, level="Ticker")
        except KeyError:
            continue
        adtv = compute_adtv(df_t, days=60)
        if adtv >= cfg["universe"]["min_adtv_usd"]:
            eligible.append(t)

    # Crop to safety cap (again, on the filtered set)
    if len(eligible) > cfg["universe"]["max_universe_tickers"]:
        eligible = eligible[:cfg["universe"]["max_universe_tickers"]]
    print(f"[run] eligible after filters: {len(eligible)}")

    if not eligible:
        raise RuntimeError("No eligible tickers after price/liquidity filters. Consider reducing min_adtv_usd or min_price.")

    # 4) Sector metadata (prefer from base table; fill missing via cached metadata if present)
    print("[run] assembling sector metadata...")
    meta_cache_path = cache_dir / "metadata_cache.json"

    # base_uni contains Sector when source=sp500
    sector_map = {}
    if "Sector" in base_uni.columns:
        for _, row in base_uni.iterrows():
            sym = str(row["Symbol"])
            sec = row.get("Sector")
            if pd.notna(sec):
                sector_map[sym] = {"sector": str(sec), "industry": None}

    # For any eligible symbols without sector, load from metadata cache if available (no network)
    if meta_cache_path.exists():
        try:
            import json
            ycache = json.loads(meta_cache_path.read_text())
            for k in eligible:
                if k not in sector_map and k in ycache:
                    sector_map[k] = {
                        "sector": ycache.get(k, {}).get("sector"),
                        "industry": ycache.get(k, {}).get("industry"),
                    }
            print("[run] sector metadata augmented from metadata_cache.json")
        except Exception:
            print("[warn] could not read metadata_cache.json; continuing with base sectors only")

    # 5) Build working close matrix for eligible only
    close = close[eligible].dropna(how="all")
    dates = close.index.to_list()
    print(f"[run] price history length: {len(dates)} trading days")
    if len(dates) < 260:
        raise RuntimeError("Not enough history after filters. Try earlier data.start or ensure cache is filled.")

    # Build meta dictionary for eligible tickers
    meta = {t: sector_map.get(t, {"sector": None, "industry": None}) for t in eligible}

    # 6) Indicators needed for stops
    print("[run] computing ATR for stops...")
    atr = atr_from_ohlc(ohlc, eligible, lookback=cfg["risk"]["atr_lookback"])

    # 7) Backtest loop
    print("[run] starting backtest loop...")
    rebal_points = _rebalance_points(close.index, cfg["rebalance"]["frequency"], cfg["rebalance"]["day_rule"])
    capital = cfg["capital"]; cash = capital
    fee = cfg["fee_per_trade"]; slippage_bp = cfg["slippage_bps"]
    positions = {}  # ticker -> {"shares": float, "entry": float}
    equity_series = []
    trades = []

    strat = MomentumTrendStrategy(cfg)

    for i, d in enumerate(dates):
        px_today = close.iloc[i]

        # Mark-to-market
        port_val = sum(positions[t]["shares"] * px_today.get(t, np.nan) for t in list(positions.keys()))
        port_val = 0.0 if math.isnan(port_val) else port_val
        equity = cash + port_val
        equity_series.append((d, equity))

        # Kill switch
        if len(equity_series) > 30 and enforce_kill_switch(pd.Series([e for _, e in equity_series]), cfg["risk"]["max_portfolio_drawdown_pct"]):
            for t in list(positions.keys()):
                fill = px_today.get(t, np.nan)
                if math.isnan(fill):
                    continue
                cash += positions[t]["shares"] * fill * (1 - bps(slippage_bp)) - fee
                trades.append((d, "EXIT_KILLSWITCH", t, positions[t]["shares"], float(fill)))
                del positions[t]
            print("[run] kill-switch triggered; exiting all positions.")
            break

        # Daily stop checks
        for t in list(positions.keys()):
            fill = px_today.get(t, np.nan)
            if math.isnan(fill):
                continue
            entry = positions[t]["entry"]
            hard = entry * (1 - cfg["risk"]["hard_stop_pct"])
            trail = hard
            if not atr.empty and t in atr.columns:
                atr_val = atr[t].iloc[i]
                if not pd.isna(atr_val):
                    trail = max(hard, fill - cfg["risk"]["trail_atr_mult"] * atr_val)
            stop_level = max(hard, trail)
            if fill < stop_level:
                cash += positions[t]["shares"] * fill * (1 - bps(slippage_bp)) - fee
                trades.append((d, "STOP", t, positions[t]["shares"], float(fill)))
                del positions[t]

        # Rebalance
        if i in rebal_points:
            weights, diag = strat.select_and_weight(close, d, meta)

            # Target dollars
            port_val = sum(positions.get(t, {}).get("shares", 0) * px_today.get(t, np.nan) for t in positions.keys())
            port_val = 0.0 if math.isnan(port_val) else port_val
            equity = cash + port_val
            targets = {t: equity * w for t, w in weights.items()}

            # Exits (names no longer in targets)
            for t in list(positions.keys()):
                if t not in targets:
                    fill = px_today.get(t, np.nan)
                    if math.isnan(fill):
                        continue
                    cash += positions[t]["shares"] * fill * (1 - bps(slippage_bp)) - fee
                    trades.append((d, "EXIT", t, positions[t]["shares"], float(fill)))
                    del positions[t]

            # Entries/Resizes
            for t, tgt_val in targets.items():
                fill = px_today.get(t, np.nan)
                if math.isnan(fill):
                    continue
                cur_val = positions.get(t, {}).get("shares", 0) * fill
                diff = tgt_val - cur_val
                if abs(diff) / max(1.0, equity) < 0.005:  # ignore tiny drifts
                    continue
                shares = diff / (fill * (1 + bps(slippage_bp)))
                if shares > 0:
                    # buy
                    cost = shares * fill * (1 + bps(slippage_bp)) + fee
                    if cost > cash:
                        shares = max(0, (cash - fee) / (fill * (1 + bps(slippage_bp))))
                        cost = shares * fill * (1 + bps(slippage_bp)) + fee
                    cash -= cost
                    if shares > 0:
                        if t not in positions:
                            positions[t] = {"shares": 0.0, "entry": fill}
                        tot_sh = positions[t]["shares"] + shares
                        avg_entry = (positions[t]["shares"] * positions[t]["entry"] + shares * fill) / max(1e-9, tot_sh)
                        positions[t]["shares"] = tot_sh
                        positions[t]["entry"] = avg_entry
                        trades.append((d, "BUY", t, float(shares), float(fill)))
                else:
                    # sell
                    sell_sh = min(-shares, positions.get(t, {}).get("shares", 0))
                    if sell_sh > 0:
                        proceeds = sell_sh * fill * (1 - bps(slippage_bp)) - fee
                        cash += proceeds
                        positions[t]["shares"] -= sell_sh
                        if positions[t]["shares"] <= 1e-9:
                            del positions[t]
                        trades.append((d, "SELL", t, float(sell_sh), float(fill)))

    # Save results
    print("[run] saving outputs...")
    eq = pd.DataFrame(equity_series, columns=["Date","Equity"]).set_index("Date")
    trades_df = pd.DataFrame(trades, columns=["Date","Side","Ticker","Shares","Price"])
    eq.to_csv(out_dir / "equity.csv")
    trades_df.to_csv(out_dir / "trades.csv", index=False)
    print(f"[run] done. equity -> {out_dir / 'equity.csv'}; trades -> {out_dir / 'trades.csv'}")

if __name__ == "__main__":
    run_backtest("config.yaml")

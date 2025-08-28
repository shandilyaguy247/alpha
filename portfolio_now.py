# portfolio_now.py
from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from data import load_config, load_cached_prices, pivot_close

SELL_SIDES = {"SELL", "EXIT", "STOP", "EXIT_KILLSWITCH"}
BUY_SIDES = {"BUY"}

def load_equity(out_dir: Path) -> pd.Series:
    p = out_dir / "equity.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run backtest.py first.")
    eq = pd.read_csv(p, parse_dates=["Date"]).set_index("Date")["Equity"]
    if eq.empty:
        raise RuntimeError(f"{p} exists but is empty.")
    return eq

def load_trades(out_dir: Path) -> pd.DataFrame:
    p = out_dir / "trades.csv"
    if not p.exists():
        # not fatal—just means no trades yet
        return pd.DataFrame(columns=["Date","Side","Ticker","Shares","Price"])
    df = pd.read_csv(p, parse_dates=["Date"])
    if df.empty:
        return df
    df["Date"] = df["Date"].dt.normalize()
    return df

def compute_positions(trades: pd.DataFrame, asof: pd.Timestamp) -> pd.Series:
    """Return net shares per ticker up to and including 'asof'."""
    if trades.empty:
        return pd.Series(dtype=float)
    df = trades[trades["Date"] <= asof].copy()
    if df.empty:
        return pd.Series(dtype=float)
    # Buy positive, everything else negative
    df["signed_shares"] = np.where(df["Side"].isin(BUY_SIDES), df["Shares"], -df["Shares"])
    pos = df.groupby("Ticker")["signed_shares"].sum()
    pos = pos[pos.abs() > 1e-9]
    return pos

def main():
    try:
        print("[portfolio] starting…", flush=True)
        cfg = load_config("config.yaml")
        out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

        print("[portfolio] loading equity…", flush=True)
        eq = load_equity(out_dir)

        print("[portfolio] loading trades…", flush=True)
        trades = load_trades(out_dir)

        # Snapshot on the last backtested date
        asof = eq.index.max().normalize()
        print(f"[portfolio] snapshot as of {asof.date()}", flush=True)

        positions = compute_positions(trades, asof)
        out_path = out_dir / "portfolio_snapshot.csv"

        if positions.empty:
            # No positions → all cash
            cash = float(eq.loc[asof])
            snap = pd.DataFrame(columns=["Ticker","Shares","LastPrice","MarketValue","Weight"])
            snap.to_csv(out_path, index=False)
            print(f"[portfolio] no open positions. Cash: ${cash:,.2f}", flush=True)
            print(f"[portfolio] written (empty holdings): {out_path}", flush=True)
            return

        tickers = positions.index.tolist()
        print(f"[portfolio] computing prices for {len(tickers)} tickers…", flush=True)

        # Load cached prices ONLY for tickers we hold
        ohlc = load_cached_prices(tickers, cache_dir=cfg["cache_dir"])
        close = pivot_close(ohlc)

        # Align to asof; forward fill within available history
        if asof not in close.index:
            close = close.loc[:asof]
            if close.empty:
                raise RuntimeError("No close prices on or before as-of date in cache.")
        last_row = close.iloc[-1]
        last_px = last_row.reindex(tickers)

        # If any missing prices, drop those tickers
        missing = last_px[last_px.isna()].index.tolist()
        if missing:
            print(f"[portfolio][warn] missing last price for: {missing[:8]}{'…' if len(missing)>8 else ''} (dropping)", flush=True)
            positions = positions.drop(index=missing)
            last_px = last_px.drop(index=missing)
            if positions.empty:
                cash = float(eq.loc[asof])
                pd.DataFrame(columns=["Ticker","Shares","LastPrice","MarketValue","Weight"]).to_csv(out_path, index=False)
                print(f"[portfolio] no priced positions; all cash: ${cash:,.2f}", flush=True)
                print(f"[portfolio] written (empty holdings): {out_path}", flush=True)
                return

        last_px = last_px.astype(float)
        mv = positions * last_px
        total_mv = float(mv.sum())

        # Equity as of that day tells us cash = equity - sum(position market values)
        equity_asof = float(eq.loc[asof])
        cash = equity_asof - total_mv

        weights = mv / max(1e-12, total_mv)
        snap = pd.DataFrame({
            "Ticker": positions.index,
            "Shares": positions.values,
            "LastPrice": last_px.values,
            "MarketValue": mv.values,
            "Weight": weights.values
        }).sort_values("MarketValue", ascending=False).reset_index(drop=True)

        print("\n[portfolio] current holdings:\n", flush=True)
        with pd.option_context("display.float_format", lambda v: f"{v:,.4f}"):
            print(snap.to_string(index=False), flush=True)

        print(f"\n[portfolio] Total Positions MV: ${total_mv:,.2f}", flush=True)
        print(f"[portfolio] Cash (derived):      ${cash:,.2f}", flush=True)
        print(f"[portfolio] Equity (as-of):       ${equity_asof:,.2f}", flush=True)

        snap.to_csv(out_path, index=False)
        print(f"\n[portfolio] written: {out_path}", flush=True)

    except Exception as e:
        # Make sure you see the error instead of silent exit
        print(f"[portfolio][ERROR] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise

if __name__ == "__main__":
    main()

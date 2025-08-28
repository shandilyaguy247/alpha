# daily_actions.py
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from data import load_config

def load_trades(out_dir: Path) -> pd.DataFrame:
    p = out_dir / "trades.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run backtest.py first.")
    df = pd.read_csv(p, parse_dates=["Date"])
    df["Date"] = df["Date"].dt.normalize()
    return df

def main():
    cfg = load_config("config.yaml")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser(description="Show daily actions (BUY/SELL/STOP/EXIT)")
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD (default: most recent date in trades)")
    args = parser.parse_args()

    trades = load_trades(out_dir)
    if trades.empty:
        print("[actions] no trades recorded yet.")
        return

    if args.date:
        target_date = pd.to_datetime(args.date).normalize()
    else:
        target_date = trades["Date"].max()

    day_trades = trades[trades["Date"] == target_date].copy().sort_values(["Side","Ticker"])
    if day_trades.empty:
        print(f"[actions] no actions on {target_date.date()}.")
        return

    print(f"[actions] actions on {target_date.date()}:\n")
    print(day_trades.to_string(index=False))

    # also save a CSV snapshot for that day
    out_path = out_dir / f"actions_{target_date.date()}.csv"
    day_trades.to_csv(out_path, index=False)
    print(f"\n[actions] written: {out_path}")

if __name__ == "__main__":
    main()

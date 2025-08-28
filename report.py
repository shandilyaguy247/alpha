# report.py
from pathlib import Path
import pandas as pd
import numpy as np
from data import load_config, pivot_close, _download_one_stooq

def compute_stats(equity: pd.Series, bench_close: pd.Series | None) -> pd.Series:
    eq = equity.dropna()
    eq_ret = eq.pct_change().dropna()
    if len(eq_ret) == 0:
        raise RuntimeError("Empty equity series.")

    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (252 / len(eq_ret)) - 1
    peak = eq.cummax()
    dd = (eq - peak) / peak
    max_dd = float(dd.min())

    vol = eq_ret.std() * np.sqrt(252)
    sharpe = eq_ret.mean() / (eq_ret.std() + 1e-12) * np.sqrt(252)

    out = {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "MaxDrawdown": max_dd,
    }

    if bench_close is not None and bench_close.dropna().shape[0] > 5:
        b = bench_close.dropna()
        bret = b.pct_change().dropna()
        bench_cagr = (b.iloc[-1] / b.iloc[0]) ** (252 / len(bret)) - 1 if len(bret) > 0 else np.nan
        bench_vol = bret.std() * np.sqrt(252) if len(bret) > 0 else np.nan
        bench_sharpe = bret.mean() / (bret.std() + 1e-12) * np.sqrt(252) if len(bret) > 0 else np.nan
        out.update({
            "Benchmark_CAGR": bench_cagr,
            "Benchmark_Volatility": bench_vol,
            "Benchmark_Sharpe": bench_sharpe,
        })
    else:
        out.update({
            "Benchmark_CAGR": np.nan,
            "Benchmark_Volatility": np.nan,
            "Benchmark_Sharpe": np.nan,
        })

    return pd.Series(out)

def load_benchmark_close_stooq_only(cfg, index_like: pd.DatetimeIndex) -> pd.Series | None:
    """
    Stooq-only benchmark loader. Try many ETF/index candidates (.US variants too).
    Return None if all attempts fail so the report can proceed.
    """
    c = cfg["benchmark"]
    candidates = [
        c, f"{c}.US",
        "VOO", "VOO.US",
        "IVV", "IVV.US",
        "SPLG", "SPLG.US",
        "VTI", "VTI.US",
        "SCHX", "SCHX.US",
        "^SPX", "^SPXTR", "^GSPC", "SPX", "SPX.US",
    ]

    print("[report] loading benchmark candidates from Stooq...", flush=True)
    for sym in candidates:
        try:
            df = _download_one_stooq(sym, start=cfg["data"]["start"], end=cfg["data"]["end"])
        except Exception:
            df = None
        if df is None or df.empty:
            continue

        mat = pivot_close(df)
        if isinstance(mat, pd.DataFrame):
            # Prefer matching column (strip .US), else first column
            col = sym.replace(".US", "")
            series = mat[col] if col in mat.columns else mat.iloc[:, 0]
        else:
            series = mat

        s = series.reindex(index_like).ffill()
        if s.notna().any():
            print(f"[report] benchmark loaded from Stooq: {sym}", flush=True)
            return s

    print("[report] benchmark could not be loaded from Stooq; proceeding without benchmark.", flush=True)
    return None

def main():
    print("[report] loading config & equity...", flush=True)
    cfg = load_config("config.yaml")
    out_dir = Path(cfg["out_dir"])

    eq_path = out_dir / "equity.csv"
    if not eq_path.exists():
        raise FileNotFoundError(f"Missing {eq_path}. Run backtest.py first.")

    eq = pd.read_csv(eq_path, parse_dates=["Date"]).set_index("Date")["Equity"]

    # Load benchmark from Stooq-only sources (graceful if none)
    bench_close = load_benchmark_close_stooq_only(cfg, eq.index)

    print("[report] computing stats...", flush=True)
    stats = compute_stats(eq, bench_close)
    pd.set_option("display.precision", 4)
    print(stats)
    stats.to_csv(out_dir / "summary_stats.csv")
    print("[report] summary written to out/summary_stats.csv", flush=True)

if __name__ == "__main__":
    main()

# download_data.py
from __future__ import annotations
import json, time
from pathlib import Path
import pandas as pd
from data import load_config, fetch_prices_universe, _download_one_stooq
from universe import build_universe

def save_manifest(cache_dir: Path, tickers_ok: list[str], bench_ok: str | None):
    manifest = {
        "tickers_cached": sorted(tickers_ok),
        "benchmark_cached": bench_ok,
        "last_updated_utc": pd.Timestamp.utcnow().isoformat(),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

def main():
    cfg = load_config("config.yaml")
    cache_dir = Path(cfg["cache_dir"]); cache_dir.mkdir(parents=True, exist_ok=True)
    print("[prefetch] building universe...", flush=True)
    base_uni = build_universe(cfg)
    symbols = base_uni["Symbol"].dropna().astype(str).unique().tolist()

    # Cap by config to keep first-run gentle
    maxu = cfg["universe"]["max_universe_tickers"]
    symbols = symbols[:maxu]
    print(f"[prefetch] universe symbols: {len(symbols)} (capped at {maxu})", flush=True)

    # --- prices for all symbols (Stooq-first via data.fetch_prices_universe) ---
    print("[prefetch] downloading/caching OHLC for symbols...", flush=True)
    px = fetch_prices_universe(
        symbols,
        start=cfg["data"]["start"],
        end=cfg["data"]["end"],
        cache_dir=cfg["cache_dir"],
        batch_size=cfg["data"]["batch_size"],
        auto_adjust=cfg["data"]["adjust_dividends"],
    )
    if px is None or px.empty:
        raise RuntimeError("No symbol data cached. Check network or retry shortly.")

    uni_cached = sorted(px.index.get_level_values("Ticker").unique().tolist())
    print(f"[prefetch] cached symbols this run: {len(uni_cached)}", flush=True)

    # --- benchmark via Stooq only; store as its own CSV for reporting ---
    print("[prefetch] downloading/caching benchmark via Stooq...", flush=True)
    bench_candidates = [cfg["benchmark"], f"{cfg['benchmark']}.US", "SPLG", "SPLG.US", "VTI", "VTI.US", "VOO", "VOO.US", "IVV", "IVV.US"]
    bench_ok = None
    for sym in bench_candidates:
        try:
            df = _download_one_stooq(sym, start=cfg["data"]["start"], end=cfg["data"]["end"])
        except Exception:
            df = None
        if df is not None and not df.empty:
            # flatten and save
            out = df.reset_index()
            out.to_csv(cache_dir / f"PX_{sym.replace('.US','')}_BENCH.csv", index=False)
            bench_ok = sym
            print(f"[prefetch] benchmark cached as {sym}", flush=True)
            break

    # Save manifest
    save_manifest(cache_dir, uni_cached, bench_ok)
    print("[prefetch] done.", flush=True)

if __name__ == "__main__":
    main()

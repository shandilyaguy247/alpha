import io, time, json, re
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd
import requests
import yaml

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_NASDAQ100 = "https://en.wikipedia.org/wiki/Nasdaq-100"

# NasdaqTrader symbol directories (fast, plain text)
NASDAQ_TRADED = "https://ftp.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"
OTHER_LISTED = "https://ftp.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def _fetch_df_from_url(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.text

def get_sp500() -> pd.DataFrame:
    cache_file = Path("cache/sp500_constituents.csv")
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file)
            print("[universe] S&P 500 loaded from cache", flush=True)
            return df
        except Exception:
            cache_file.unlink(missing_ok=True)

    print("[universe] fetching S&P 500 from Wikipedia...", flush=True)
    tables = pd.read_html(WIKI_SP500)
    # first table typically contains constituents
    df = tables[0]
    df.rename(columns={df.columns[0]: "Symbol"}, inplace=True)
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B for Yahoo
    df = df[["Symbol", "Security", "GICS Sector"]].rename(columns={"GICS Sector": "Sector"})
    Path("cache").mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_file, index=False)
    return df

def get_nasdaq100() -> pd.DataFrame:
    tables = pd.read_html(WIKI_NASDAQ100)
    # find table with Ticker
    df = None
    for t in tables:
        if "Ticker" in t.columns or "Ticker symbol" in t.columns:
            df = t
            break
    if df is None:
        return pd.DataFrame(columns=["Symbol","Company","Sector"])
    sym_col = "Ticker" if "Ticker" in df.columns else "Ticker symbol"
    name_col = "Company" if "Company" in df.columns else (df.columns[1])
    sec_col = "GICS Sector" if "GICS Sector" in df.columns else ("Sector" if "Sector" in df.columns else None)
    out = pd.DataFrame({
        "Symbol": df[sym_col].astype(str).str.upper().str.replace(".", "-", regex=False),
        "Company": df[name_col].astype(str)
    })
    if sec_col:
        out["Sector"] = df[sec_col].astype(str)
    else:
        out["Sector"] = None
    return out

def get_symbol_directory_full() -> pd.DataFrame:
    # NASDAQ list
    txt1 = _fetch_df_from_url(NASDAQ_TRADED)
    df1 = pd.read_csv(io.StringIO(txt1), sep="|")
    df1 = df1[df1["Test Issue"] == "N"]
    df1 = df1[df1["NextShares"] == "N"]
    df1 = df1.rename(columns={"Symbol":"SymbolRaw"})
    df1["Symbol"] = df1["SymbolRaw"].astype(str)
    df1["Exchange"] = "NASDAQ"
    df1["ETF"] = df1["ETF"].astype(str).str.upper() == "Y"

    # NYSE/AMEX list
    txt2 = _fetch_df_from_url(OTHER_LISTED)
    df2 = pd.read_csv(io.StringIO(txt2), sep="|")
    df2 = df2[df2["Test Issue"] == "N"]
    df2 = df2.rename(columns={"ACT Symbol":"SymbolRaw"})
    df2["Symbol"] = df2["SymbolRaw"].astype(str)
    # Exchange from 'Exchange' column (A=AMEX, N=NYSE, P=NYSE ARCA)
    exch_map = {"A":"AMEX","N":"NYSE","P":"NYSE","Z":"BATS"}
    df2["Exchange"] = df2["Exchange"].map(exch_map).fillna(df2["Exchange"])
    # otherlisted has 'ETF' flag as well
    df2["ETF"] = df2["ETF"].astype(str).str.upper() == "Y"

    df = pd.concat([df1[["Symbol","Exchange","ETF"]], df2[["Symbol","Exchange","ETF"]]], ignore_index=True)
    # Clean symbols to Yahoo format (replace '.' with '-')
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
    # Drop weird non-standard symbols
    df = df[~df["Symbol"].str.contains(r"[/^~=\s]", regex=True)]
    df = df.drop_duplicates("Symbol")
    return df.reset_index(drop=True)

def build_universe(cfg) -> pd.DataFrame:
    print("[universe] building universe...", flush=True)
    cache_dir = Path(cfg["cache_dir"]); cache_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg["universe"]["mode"]
    if mode == "fast_large_caps":
        frames = []
        if "sp500" in cfg["universe"]["sources"]:
            frames.append(get_sp500().rename(columns={"Security":"Company"}))
        if "nasdaq100" in cfg["universe"]["sources"]:
            frames.append(get_nasdaq100().rename(columns={"Company":"Company"}))
        uni = pd.concat(frames, ignore_index=True).drop_duplicates("Symbol")
        uni["ETF"] = False
        uni["Exchange"] = None
        print(f"[universe] universe built: {len(uni)} symbols", flush=True)
        return uni[["Symbol","Company","Sector","ETF","Exchange"]]
    elif mode == "full_listings":
        df = get_symbol_directory_full()
        print(f"[universe] full listings size: {len(df)} symbols", flush=True)
        return df.assign(Company=None, Sector=None)
    else:
        raise ValueError("universe.mode must be fast_large_caps or full_listings")

def save_metadata_cache(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2))

def load_metadata_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}

def annotate_sector_yf(symbols: List[str], cache_path: Path, sleep_sec: float = 0.5) -> Dict[str, dict]:
    """
    Fetch sector/industry via yfinance.get_info() with caching + backoff.
    """
    import random, time
    import yfinance as yf

    cache = load_metadata_cache(cache_path)  # existing JSON cache
    out = {}
    to_fetch = [s for s in symbols if s not in cache]

    if not to_fetch:
        return cache

    print(f"[universe] fetching sector/industry for {len(to_fetch)} tickers via yfinance (polite backoff)...", flush=True)

    backoff = 2.0
    long_cooldown = 60.0
    fetched = 0
    for i, s in enumerate(to_fetch, 1):
        for attempt in range(1, 7):
            try:
                info = yf.Ticker(s).get_info()
                sec = info.get("sector") or info.get("Sector")
                ind = info.get("industry") or info.get("Industry")
                out[s] = {"sector": sec, "industry": ind}
                fetched += 1
                break
            except Exception as e:
                msg = str(e)
                if attempt == 6:
                    out[s] = {"sector": None, "industry": None}
                    break
                # explicit rate limit? take a long nap
                if "Too Many Requests" in msg or "Rate limited" in msg:
                    time.sleep(long_cooldown)
                # regular exponential backoff + jitter
                time.sleep(backoff + random.uniform(0, 0.5))
                backoff *= 1.8

        # gentle pacing between symbols + occasional cooldown
        time.sleep(sleep_sec)
        if fetched and fetched % 25 == 0:
            time.sleep(4.0)

        # incremental save to avoid losing progress on long runs
        if i % 20 == 0:
            cache.update(out)
            save_metadata_cache(cache_path, cache)
            out.clear()

    cache.update(out)
    save_metadata_cache(cache_path, cache)
    return cache

def tech_like_flag(sector: str | None, industry: str | None, cfg) -> bool:
    """
    Return True if the given sector/industry matches the tech tilt criteria from config.
    """
    if not cfg["tech_tilt"]["enabled"]:
        return False

    # Check sector aliases
    aliases = cfg["tech_tilt"]["sector_aliases"]
    if sector:
        for canonical, arr in aliases.items():
            if sector.strip() in arr:
                return True

    # Fallback: keyword search in industry
    if industry:
        kws = [k.lower() for k in cfg["tech_tilt"]["industry_keywords"]]
        text = industry.lower()
        return any(k in text for k in kws)

    return False

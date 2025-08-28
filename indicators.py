import numpy as np
import pandas as pd
import pandas_ta as ta

def momentum_score(close, lookback=252, skip=21):
    # Avoid pandas FutureWarning: be explicit about fill_method
    ret = close.pct_change(fill_method=None).add(1.0)
    roll = ret.rolling(lookback).apply(np.prod, raw=True)
    skip_roll = ret.rolling(skip).apply(np.prod, raw=True)
    score = roll / skip_roll
    return score

def simple_sma(close, length=200):
    return close.rolling(length).mean()

def daily_vol(close, lookback=20):
    return close.pct_change(fill_method=None).rolling(lookback).std() * np.sqrt(252)

def atr_from_ohlc(ohlc, tickers, lookback=14):
    out = {}
    for t in tickers:
        try:
            df = ohlc.xs(t, level="Ticker").copy()
        except KeyError:
            continue
        df["TR"] = ta.true_range(df["High"], df["Low"], df["Close"])
        out[t] = df["TR"].rolling(lookback).mean()
    if not out:
        return pd.DataFrame()
    atr = pd.DataFrame(out)
    return atr

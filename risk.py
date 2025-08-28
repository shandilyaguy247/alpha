import numpy as np
import pandas as pd

def apply_trend_filter(close_row, sma_row):
    return close_row > sma_row

def equal_weight(n, max_weight=0.2):
    if n <= 0:
        return []
    base = 1.0 / n
    w = np.clip([base]*n, 0.0, max_weight)
    s = sum(w)
    return [x/s for x in w]

def position_sizing_from_series(weights_raw: pd.Series, max_weight=0.2) -> pd.Series:
    if weights_raw.sum() <= 0:
        return weights_raw
    w = weights_raw / weights_raw.sum()
    w = w.clip(upper=max_weight)
    if w.sum() <= 0:
        return w
    return w / w.sum()

def enforce_kill_switch(equity_curve: pd.Series, max_dd=0.2) -> bool:
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak
    return dd.min() < -max_dd

def compute_adtv(ohlc_slice: pd.DataFrame, days=60) -> float:
    # expects a single-ticker df with columns Close, Volume
    d = ohlc_slice.tail(days)
    if d.empty:
        return 0.0
    return float((d["Close"] * d["Volume"]).mean())

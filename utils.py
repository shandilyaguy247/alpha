import datetime as dt
from pathlib import Path

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def first_trading_day_of_month(dates):
    marks = set()
    prev = None
    for i, d in enumerate(dates):
        key = (d.year, d.month)
        if key != prev:
            marks.add(i)
            prev = key
    return marks

def bps(x):  # basis points to decimal
    return x / 10000.0

def today_date_str():
    return dt.date.today().isoformat()

def normalize_sector(sec: str | None) -> str | None:
    if not sec:
        return None
    return sec.strip()

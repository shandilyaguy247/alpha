import numpy as np
import pandas as pd
from indicators import momentum_score, simple_sma, daily_vol
from risk import apply_trend_filter, equal_weight, position_sizing_from_series

def pick_with_sector_targets(ranked: pd.Index,
                             sector_map: dict[str, dict],
                             cfg) -> list[str]:
    """
    Enforce tech tilt: aim for >= min_fraction_of_portfolio from tech-like names.
    """
    top_n = cfg["selection"]["top_n_total"]
    out = []
    tech_needed = 0
    if cfg["tech_tilt"]["enabled"]:
        tech_needed = int(np.floor(cfg["tech_tilt"]["min_fraction_of_portfolio"] * top_n))

    tech_like = []
    non_tech = []
    # classify based on sector/industry in sector_map
    aliases = cfg["tech_tilt"]["sector_aliases"]
    kw = [k.lower() for k in cfg["tech_tilt"]["industry_keywords"]]

    def is_tech(meta):
        sec = (meta.get("sector") or "").strip()
        ind = (meta.get("industry") or "").strip()
        for canon, arr in aliases.items():
            if sec in arr:
                return True
        text = ind.lower()
        return any(k in text for k in kw)

    for t in ranked:
        meta = sector_map.get(t, {"sector":None, "industry":None})
        if is_tech(meta):
            tech_like.append(t)
        else:
            non_tech.append(t)

    # fill tech quota first
    out.extend(tech_like[:tech_needed])
    # fill remaining from overall ranking (skipping already added)
    for t in ranked:
        if len(out) >= top_n:
            break
        if t not in out:
            out.append(t)
    return out[:top_n]

class MomentumTrendStrategy:
    def __init__(self, cfg):
        self.cfg = cfg

    def select_and_weight(self, close_df: pd.DataFrame, asof_idx, sector_map: dict[str, dict]):
        sel = self.cfg["selection"]
        mom = momentum_score(close_df, sel["momentum_lookback_days"],
                             sel["momentum_skip_recent_days"]).loc[:asof_idx].iloc[-1]
        sma = simple_sma(close_df, sel["trend_sma_days"]).loc[:asof_idx].iloc[-1]
        c = close_df.loc[:asof_idx].iloc[-1]

        trend_ok = apply_trend_filter(c, sma)
        ranked = mom[trend_ok].dropna().sort_values(ascending=False).index

        # Tech-tilted pick list
        picks = pick_with_sector_targets(ranked, sector_map, self.cfg)

        # weights
        if self.cfg["sizing"]["scheme"] == "equal_weight":
            w = equal_weight(len(picks), self.cfg["sizing"]["max_weight"])
            weights = dict(zip(picks, w))
        else:
            vol = daily_vol(close_df[picks], self.cfg["sizing"]["vol_lookback_days"]).loc[:asof_idx].iloc[-1]
            inv_vol = 1.0 / vol.replace(0.0, np.nan)
            raw = inv_vol / inv_vol.sum() if inv_vol.sum() > 0 else inv_vol
            weights = position_sizing_from_series(raw, self.cfg["sizing"]["max_weight"]).to_dict()

        diag = {
            "momentum_head": mom[picks].to_dict(),
            "trend_ok": trend_ok[picks].to_dict()
        }
        return weights, diag

"""Cross-sectional scores: Cycle, Quality and Value pillars and the RCQ composite.

On each signal date, over *eligible* securities only:

* Cycle   = z( tailwind_i x OL_i / median(OL) ), tailwind_i = sum_c w_ic R_c (revenue-weighted
            commodity regime), OL_i = 1 / max(cost margin, floor) capped (operating leverage).
            In a tight regime it favours higher-leverage producers of the strongest commodities;
            in a loose regime the sign flips and it favours low-cost producers.
* Quality = z( mean of z(cost margin), -z(asset growth), -z(net issuance), -z(net debt/EBITDA)
            [, z(reserve life)] )
* Value   = z( mean of z(book-to-market), z(EBITDA/EV) )
* RCQ     = weighted mean of the three pillar z-scores (default: equal weights).

``z`` is a winsorised cross-sectional z-score. Missing pillars count as neutral (0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features.fundamentals import operating_leverage

PILLARS = ("cycle", "quality", "value")


def winsorized_z(x: pd.Series, pct: float) -> pd.Series:
    """Winsorise at the ``pct`` and ``1-pct`` quantiles, then standardise (population s.d.)."""
    v = x.astype(float)
    valid = v.notna()
    if valid.sum() < 3:
        return pd.Series(np.where(valid, 0.0, np.nan), index=x.index)
    lo, hi = v[valid].quantile([pct, 1.0 - pct])
    w = v.clip(lo, hi)
    sd = w.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.where(valid, 0.0, np.nan), index=x.index)
    return (w - w.mean()) / sd


def gz(series: pd.Series, pct: float) -> pd.Series:
    """Winsorised z-score within each signal date of a (date, ticker)-indexed series."""
    return series.groupby(level="date", group_keys=False).transform(lambda s: winsorized_z(s, pct))


def weighted_mean(components: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    num = None
    den = None
    for name, comp in components.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        n = comp.fillna(0.0) * w
        d = comp.notna().astype(float) * w
        num = n if num is None else num + n
        den = d if den is None else den + d
    if num is None:
        raise ValueError("at least one component needs a positive weight")
    return num / den.where(den > 0)


def score_components(eligible: pd.DataFrame, cfg: dict, lookback: int | None = None) -> pd.DataFrame:
    """Pillar z-scores for eligible rows (index (date, ticker))."""
    cs = cfg["company_signal"]
    pct = float(cs["winsor_pct"])
    lb = int(lookback or cfg["commodity_signal"]["momentum_lookback_months"])
    df = eligible
    ol = operating_leverage(df["cost_margin"], cs["margin_floor"], cs["max_operating_leverage"])
    ol_rel = ol / ol.groupby(level="date").transform("median")
    tail = df[f"tailwind_lb{lb}"]
    cycle_raw = tail * ol_rel if cs["cycle_use_operating_leverage"] else tail

    qc = cs["quality_components"]
    quality_parts = {
        "cost_margin": gz(df["cost_margin"], pct),
        "asset_growth": -gz(df["asset_growth"], pct),
        "net_issuance": -gz(df["net_issuance"], pct),
        "net_debt_to_ebitda": -gz(df["net_debt_to_ebitda"], pct),
    }
    if qc.get("reserve_life", 0) > 0:
        quality_parts["reserve_life"] = gz(df["reserve_life_years"], pct)
    value_parts = {
        "book_to_market": gz(df["book_to_market"], pct),
        "ebitda_to_ev": gz(df["ebitda_to_ev"], pct),
    }
    out = pd.DataFrame(index=df.index)
    out["tailwind"] = tail
    out["operating_leverage"] = ol
    out["cycle_raw"] = cycle_raw
    out["cycle"] = gz(cycle_raw, pct).fillna(0.0)
    out["quality"] = gz(weighted_mean(quality_parts, qc), pct).fillna(0.0)
    out["value"] = gz(weighted_mean(value_parts, cs["value_components"]), pct).fillna(0.0)
    out["market_cap"] = df["market_cap"]
    return out


def composite(components: pd.DataFrame, pillar_weights: dict[str, float]) -> pd.Series:
    total = sum(float(pillar_weights.get(p, 0.0)) for p in PILLARS)
    if total <= 0:
        raise ValueError("pillar weights must have a positive sum")
    score = sum(float(pillar_weights.get(p, 0.0)) * components[p] for p in PILLARS) / total
    return score.rename("score")


def aggregate_regime(components: pd.DataFrame) -> pd.Series:
    """Market-cap-weighted commodity tailwind of the eligible universe, per signal date."""
    w = components["market_cap"].where(components["tailwind"].notna())
    num = (w * components["tailwind"]).groupby(level="date").sum(min_count=1)
    den = w.groupby(level="date").sum(min_count=1)
    return (num / den).rename("aggregate_regime")

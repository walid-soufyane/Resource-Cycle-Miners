"""Commodity-market conditions.

For each commodity ``c`` and month-end signal date ``t`` (all inputs observed on
or before ``t``):

* time-series momentum   ``mom = ln P(t-s) - ln P(t-s-L)``, scaled by trailing volatility;
* carry / term structure ``carry = (ln F1 - ln F2) / (T2 - T1)``; positive = backwardation;
* inventory tightness    ``-(ln I - mean) / sd`` over a trailing window (optional);

each mapped to [-1, 1] by clipping at +/-``clip`` and dividing by ``clip``. The
regime score is the weight-averaged available components.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def sample_asof(wide: pd.DataFrame, dates: pd.DatetimeIndex, max_gap_days: int) -> pd.DataFrame:
    """Last observation on or before each date; NaN when that observation is older than ``max_gap_days``."""
    out = pd.DataFrame(index=dates, columns=wide.columns, dtype=float)
    target = dates.values.astype("datetime64[ns]")
    for col in wide.columns:
        s = wide[col].dropna()
        if s.empty:
            continue
        obs = s.index.values.astype("datetime64[ns]")
        pos = np.searchsorted(obs, target, side="right") - 1
        idx = np.clip(pos, 0, None)
        vals = s.to_numpy(dtype=float)[idx]
        age_days = (target - obs[idx]) / np.timedelta64(1, "D")
        vals = np.where((pos >= 0) & (age_days <= max_gap_days), vals, np.nan)
        out[col] = vals
    return out


def _bound(x: pd.DataFrame, clip: float) -> pd.DataFrame:
    return x.clip(-clip, clip) / clip


def combine(components: dict[str, pd.DataFrame | None], weights: dict[str, float]) -> pd.DataFrame:
    """Weighted mean of the available components (missing components are skipped, not zero-filled)."""
    num = None
    den = None
    for name, frame in components.items():
        w = float(weights.get(name, 0.0))
        if frame is None or w <= 0:
            continue
        n = frame.fillna(0.0) * w
        d = frame.notna().astype(float) * w
        num = n if num is None else num + n
        den = d if den is None else den + d
    if num is None:
        raise ValueError("no commodity signal component has positive weight and data")
    return num / den.where(den > 0)


def commodity_signals(
    commodities: pd.DataFrame,
    dates: pd.DatetimeIndex,
    cfg: dict,
    lookbacks: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Commodity features on monthly ``dates`` (long format, index = (date, commodity))."""
    cs = cfg["commodity_signal"]
    names = list(cfg["universe"]["commodities"])
    lookbacks = sorted(set(lookbacks or [cs["momentum_lookback_months"]]))
    skip = int(cs["momentum_skip_months"])
    clip = float(cs["clip"])
    gap = int(cs["max_sample_gap_days"])
    c = commodities[commodities["commodity"].isin(names)]

    def wide(field: str) -> pd.DataFrame:
        w = c.pivot(index="date", columns="commodity", values=field).sort_index()
        return w.reindex(columns=names)

    price = sample_asof(wide("price"), dates, gap)
    logp = np.log(price)
    monthly = logp.diff()
    vol = monthly.rolling(int(cs["vol_window_months"]), min_periods=int(cs["min_vol_months"])).std() * np.sqrt(12.0)
    vol = vol.where(vol > 1e-8)
    feats: dict[str, pd.DataFrame] = {"vol": vol}

    carry_z = None
    if c["next_price"].notna().any():
        nxt = sample_asof(wide("next_price"), dates, gap)
        gap_years = sample_asof(wide("tenor_gap_years"), dates, gap)
        carry = (logp - np.log(nxt)) / gap_years.where(gap_years > 0)
        carry_z = _bound(carry / vol, clip)
        feats["carry_raw"] = carry
        feats["carry_z"] = carry_z

    inv_z = None
    if c["inventory"].notna().any():
        inv = sample_asof(wide("inventory"), dates, max(gap, 35))
        li = np.log(inv.where(inv > 0))
        win = int(cs["inventory_window_months"])
        mean = li.rolling(win, min_periods=win // 2).mean()
        sd = li.rolling(win, min_periods=win // 2).std()
        inv_z = _bound(-(li - mean) / sd.where(sd > 1e-8), clip)
        feats["inventory_z"] = inv_z

    for lb in lookbacks:
        mom = logp.shift(skip) - logp.shift(skip + lb)
        mom_z = _bound(mom / (vol * np.sqrt(lb / 12.0)), clip)
        feats[f"mom_raw_lb{lb}"] = mom
        feats[f"mom_z_lb{lb}"] = mom_z
        feats[f"regime_lb{lb}"] = combine({"momentum": mom_z, "carry": carry_z, "inventory": inv_z}, cs["weights"])

    index = pd.MultiIndex.from_product([dates, names], names=["date", "commodity"])
    data = {k: v.reindex(index=dates, columns=names).to_numpy(dtype=float).ravel() for k, v in feats.items()}
    return pd.DataFrame(data, index=index)

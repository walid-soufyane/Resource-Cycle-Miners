"""Company fundamentals: cost position, operating leverage, capital discipline, balance sheet.

All derived ratios are computed per reported period. Year-on-year changes use
the report closest to 365 days earlier (+/-45 days); the derived row becomes
available only once *both* reports are public.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..pit import add_available_date


def fundamentals_lag_days(f: pd.DataFrame, cfg: dict) -> pd.Series:
    lags = cfg["lags"]
    is_annual = f["frequency"].astype("string").eq("A").fillna(False).to_numpy(dtype=bool)
    return pd.Series(
        np.where(is_annual, lags["annual_report_days"], lags["quarterly_report_days"]),
        index=f.index,
    )


def _prior_year(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    left = df[["ticker", "period_end"]].copy()
    left["_row"] = np.arange(len(df))
    left["_target"] = left["period_end"] - pd.Timedelta(days=365)
    right = df[["ticker", "period_end", "available_date", *cols]].rename(
        columns={
            "period_end": "prior_period_end",
            "available_date": "prior_available_date",
            **{c: f"prior_{c}" for c in cols},
        }
    )
    merged = pd.merge_asof(
        left.sort_values("_target", kind="mergesort"),
        right.sort_values("prior_period_end", kind="mergesort"),
        left_on="_target",
        right_on="prior_period_end",
        by="ticker",
        direction="nearest",
        tolerance=pd.Timedelta(days=45),
    )
    return merged.sort_values("_row").reset_index(drop=True)


def prepare_fundamentals(f: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add availability dates and derived per-period ratios."""
    out = add_available_date(f, fundamentals_lag_days(f, cfg)).reset_index(drop=True)
    rev = out["revenue_ttm"]
    ebitda = out["ebitda_ttm"]
    out["ebitda_margin"] = (ebitda / rev).where(rev > 0)
    if "aisc_margin" in out.columns:
        # Company-reported all-in sustaining cost margins (gold/silver) are closer to unit-cost
        # position than EBITDA margins; fall back to EBITDA margin where they are not reported.
        out["cost_margin"] = out["aisc_margin"].where(out["aisc_margin"].notna(), out["ebitda_margin"])
    else:
        out["cost_margin"] = out["ebitda_margin"]
    out["net_debt"] = out["total_debt"] - out["cash"]
    out["net_debt_to_ebitda"] = (out["net_debt"] / ebitda).where(ebitda > 0)
    prior = _prior_year(out, ["total_assets", "shares_outstanding"])
    out["asset_growth"] = out["total_assets"] / prior["prior_total_assets"].to_numpy() - 1.0
    ratio = out["shares_outstanding"] / prior["prior_shares_outstanding"].to_numpy()
    out["net_issuance"] = np.log(ratio.where(ratio > 0))
    prior_avail = pd.Series(prior["prior_available_date"].to_numpy(), index=out.index)
    later = prior_avail.notna() & (prior_avail > out["available_date"])
    out.loc[later, "available_date"] = prior_avail[later]
    return out


def operating_leverage(cost_margin: pd.Series, floor: float, cap: float) -> pd.Series:
    """Profit elasticity to the commodity price, ``dln(profit)/dln(P) = P/(P-C) = 1/margin``.

    Margins below ``floor`` are floored (the elasticity explodes near break-even) and the
    result is capped at ``cap``.
    """
    m = cost_margin.astype(float)
    return (1.0 / np.maximum(m, floor)).clip(1.0, cap).where(m.notna())

"""Point-in-time helpers.

The single rule enforced here: a record may be used on date ``t`` only if its
``available_date`` is on or before ``t``. ``available_date`` is the public
report/publication date when known, otherwise ``period_end`` plus a
conservative lag from the configuration.
"""

from __future__ import annotations

import pandas as pd


def add_available_date(
    df: pd.DataFrame,
    lag_days: int | pd.Series,
    period_col: str = "period_end",
    report_col: str = "report_date",
) -> pd.DataFrame:
    """Return a copy of ``df`` with an ``available_date`` column."""
    out = df.copy()
    default = out[period_col] + pd.to_timedelta(lag_days, unit="D")
    if report_col in out.columns:
        avail = out[report_col].where(out[report_col].notna(), default)
    else:
        avail = default
    out["available_date"] = pd.to_datetime(avail).astype("datetime64[ns]")
    return out


def country_risk_available(cr: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Risk scores for reference year ``y`` become usable ``lag_days`` after 31 Dec of ``y``."""
    out = cr.copy()
    year_end = pd.to_datetime(out["year"].astype(int).astype(str) + "-12-31").astype("datetime64[ns]")
    default = year_end + pd.Timedelta(days=lag_days)
    if "available_date" in out.columns:
        out["available_date"] = out["available_date"].where(out["available_date"].notna(), default)
    else:
        out["available_date"] = default
    out["available_date"] = out["available_date"].astype("datetime64[ns]")
    return out


def latest_available(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    key: str = "ticker",
    order_col: str = "period_end",
    date_col: str = "available_date",
) -> pd.DataFrame:
    """Latest record per ``key`` among those available on ``as_of`` (indexed by ``key``)."""
    sub = df[df[date_col] <= as_of]
    if sub.empty:
        return sub.set_index(key)
    sub = sub.sort_values([key, order_col, date_col], kind="mergesort")
    return sub.groupby(key, sort=False).tail(1).set_index(key)


def latest_period_rows(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    key: str = "ticker",
    period_col: str = "period_end",
    date_col: str = "available_date",
) -> pd.DataFrame:
    """All rows of the latest available period per ``key`` (e.g. every commodity of a revenue split)."""
    sub = df[df[date_col] <= as_of]
    if sub.empty:
        return sub
    latest = sub.groupby(key)[period_col].transform("max")
    return sub[sub[period_col] == latest]


def truncate_bundle(bundle, as_of: pd.Timestamp, cfg: dict):
    """Return a copy of ``bundle`` containing only information published on or before ``as_of``.

    Used by tests: features computed on the truncated bundle must equal features
    computed on the full bundle for every date <= ``as_of``.
    """
    from copy import deepcopy

    from .features.fundamentals import fundamentals_lag_days

    b = deepcopy(bundle)
    b.prices = b.prices[b.prices["date"] <= as_of].reset_index(drop=True)
    b.commodities = b.commodities[b.commodities["date"] <= as_of].reset_index(drop=True)
    b.rates = b.rates[b.rates["date"] <= as_of].reset_index(drop=True)
    f = add_available_date(b.fundamentals, fundamentals_lag_days(b.fundamentals, cfg))
    b.fundamentals = b.fundamentals[f["available_date"] <= as_of].reset_index(drop=True)
    lags = cfg["lags"]
    if b.revenue_mix is not None:
        m = add_available_date(b.revenue_mix, lags["revenue_mix_days"])
        b.revenue_mix = b.revenue_mix[m["available_date"] <= as_of].reset_index(drop=True)
    if b.company_countries is not None:
        c = add_available_date(b.company_countries, lags["country_exposure_days"])
        b.company_countries = b.company_countries[c["available_date"] <= as_of].reset_index(drop=True)
    if b.country_risk is not None:
        r = country_risk_available(b.country_risk, lags["country_risk_days"])
        b.country_risk = b.country_risk[r["available_date"] <= as_of].reset_index(drop=True)
    # A delisting that happens after as_of is not yet known: the security is simply still listed.
    later = b.securities["delisting_date"] > as_of
    b.securities.loc[later, ["delisting_date", "delisting_reason", "delisting_return"]] = [pd.NaT, pd.NA, float("nan")]
    return b

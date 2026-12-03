"""Point-in-time feature panel and universe eligibility.

``build_panel`` produces one row per (signal date, listed ticker) with every raw
feature, the eligibility flag and the first failed eligibility rule. Each row is
computed only from information available on its signal date, so the panel can
be audited (and is tested) for look-ahead: truncating the input data after a date
leaves all earlier rows unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.loaders import DataBundle
from .features.commodity import commodity_signals
from .features.fundamentals import prepare_fundamentals
from .features.market import MarketData, build_market_data, month_end_dates
from .pit import add_available_date, country_risk_available, latest_available, latest_period_rows

EXCLUSION_ORDER = (
    "stale_price",
    "short_history",
    "low_price",
    "small_cap",
    "illiquid",
    "zero_returns",
    "no_fundamentals",
    "old_fundamentals",
    "non_producer",
    "negative_ebitda",
    "low_commodity_coverage",
    "jurisdiction_risk",
)

FUNDAMENTAL_COLUMNS = (
    "period_end",
    "available_date",
    "revenue_ttm",
    "ebitda_ttm",
    "ebitda_margin",
    "cost_margin",
    "net_debt",
    "net_debt_to_ebitda",
    "asset_growth",
    "net_issuance",
    "book_equity",
    "reserve_life_years",
)


@dataclass
class Panel:
    frame: pd.DataFrame  # index (date, ticker)
    commodity: pd.DataFrame  # index (date, commodity)
    signal_dates: pd.DatetimeIndex
    market: MarketData
    lookbacks: tuple[int, ...]
    cfg: dict

    def eligible(self) -> pd.DataFrame:
        return self.frame[self.frame["eligible"]]

    def exclusion_counts(self) -> pd.DataFrame:
        """Average number of listed securities removed by each rule (first failing rule only)."""
        counts = self.frame.groupby(level="date")["exclusion"].value_counts().unstack(fill_value=0)
        return counts


def _weights_from_rows(rows: pd.DataFrame, item_col: str, tickers: pd.Index) -> pd.DataFrame:
    if rows is None or rows.empty:
        return pd.DataFrame(index=tickers, dtype=float)
    w = rows.pivot_table(index="ticker", columns=item_col, values="share", aggfunc="sum")
    return w.reindex(tickers)


def commodity_exposures(
    mix_rows: pd.DataFrame | None, tickers: pd.Index, primary: pd.Series, names: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Revenue weights over the covered commodities and the covered share of revenue.

    Falls back to a 100% weight on the security master's primary commodity when no
    revenue split is available yet (e.g. in a company's first year after listing).
    """
    raw = _weights_from_rows(mix_rows, "commodity", tickers)
    total = raw.sum(axis=1, min_count=1)
    covered = raw.reindex(columns=names).fillna(0.0)
    coverage = covered.sum(axis=1) / total
    weights = covered.div(covered.sum(axis=1).where(lambda s: s > 0), axis=0)
    missing = total.isna()
    if missing.any():
        prim = primary.reindex(tickers[missing])
        fallback = pd.DataFrame(0.0, index=prim.index, columns=names)
        for t, c in prim.items():
            if c in names:
                fallback.loc[t, c] = 1.0
        weights.loc[missing] = fallback
        coverage.loc[missing] = fallback.sum(axis=1)
    return weights.reindex(columns=names).fillna(0.0), coverage.fillna(0.0)


def jurisdiction_risk(
    country_rows: pd.DataFrame | None,
    risk_snapshot: pd.Series | None,
    tickers: pd.Index,
    master_country: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Exposure-weighted country risk score and the main country of operations."""
    w = _weights_from_rows(country_rows, "country", tickers)
    missing = w.sum(axis=1, min_count=1).isna()
    for t in tickers[missing]:
        c = master_country.get(t)
        if isinstance(c, str):
            if c not in w.columns:
                w[c] = np.nan
            w.loc[t, c] = 1.0
    w = w.fillna(0.0)
    main = w.idxmax(axis=1).where(w.sum(axis=1) > 0)
    if risk_snapshot is None or risk_snapshot.empty:
        return pd.Series(np.nan, index=tickers), main
    r = risk_snapshot.reindex(w.columns)
    known = w.loc[:, r.notna()]
    denom = known.sum(axis=1)
    score = (known * r[r.notna()]).sum(axis=1) / denom.where(denom > 0)
    return score, main


def tailwind(weights: pd.DataFrame, regime: pd.Series) -> pd.Series:
    """Revenue-weighted commodity regime; commodities without a signal are skipped."""
    r = regime.reindex(weights.columns)
    num = (weights * r.fillna(0.0)).sum(axis=1)
    den = (weights * r.notna()).sum(axis=1)
    return num / den.where(den > 0)


def build_panel(
    bundle: DataBundle,
    cfg: dict,
    lookbacks: Iterable[int] | None = None,
    market: MarketData | None = None,
) -> Panel:
    u = cfg["universe"]
    lags = cfg["lags"]
    names = list(u["commodities"])
    lookbacks = tuple(sorted(set(lookbacks or [cfg["commodity_signal"]["momentum_lookback_months"]])))
    market = market or build_market_data(bundle.prices, bundle.rates, cfg)

    feature_dates = month_end_dates(market.dates)
    start = pd.Timestamp(cfg["calendar"]["start"])
    end = pd.Timestamp(cfg["calendar"]["end"]) if cfg["calendar"]["end"] else market.dates[-1]
    signal_dates = feature_dates[(feature_dates >= start) & (feature_dates <= end)]
    if len(signal_dates) == 0:
        raise ValueError("no signal dates inside calendar.start/end and the data range")

    comm = commodity_signals(bundle.commodities, feature_dates, cfg, lookbacks)
    fund = prepare_fundamentals(bundle.fundamentals, cfg)
    mix = add_available_date(bundle.revenue_mix, lags["revenue_mix_days"]) if bundle.revenue_mix is not None else None
    cc = (
        add_available_date(bundle.company_countries, lags["country_exposure_days"])
        if bundle.company_countries is not None
        else None
    )
    cr = (
        country_risk_available(bundle.country_risk, lags["country_risk_days"])
        if bundle.country_risk is not None
        else None
    )

    sec = bundle.securities.set_index("ticker")
    close_ff = market.close.ffill().to_numpy()
    mcap_ff = market.market_cap.ffill().to_numpy()
    n_obs = market.n_obs.to_numpy()
    adv = market.adv.to_numpy()
    vol = market.vol.to_numpy()
    zfrac = market.zero_frac.to_numpy()
    exclude_above = u.get("exclude_jurisdiction_risk_above")

    frames = []
    for s in signal_dates:
        p = market.pos(s)
        listed_mask = (sec["listing_date"] <= s) & (sec["delisting_date"].isna() | (sec["delisting_date"] > s))
        tick = pd.Index(sec.index[listed_mask]).intersection(market.tickers, sort=False)
        if len(tick) == 0:
            continue
        cols = market.tickers.get_indexer(tick)
        lvp = market.last_valid_pos[p, cols]
        df = pd.DataFrame(index=pd.Index(tick, name="ticker"))
        df["stale_days"] = np.where(lvp >= 0, p - lvp, 10**6)
        df["n_obs"] = n_obs[p, cols]
        df["close"] = close_ff[p, cols]
        df["market_cap"] = mcap_ff[p, cols]
        df["adv"] = adv[p, cols]
        df["vol"] = vol[p, cols]
        df["zero_frac"] = zfrac[p, cols]

        fs = latest_available(fund, s).reindex(tick)
        for col in FUNDAMENTAL_COLUMNS:
            df[col] = fs[col] if col in fs.columns else np.nan
        df["fund_age_days"] = (s - df["period_end"]).dt.days
        df["book_to_market"] = (df["book_equity"] / df["market_cap"]).where(df["book_equity"] > 0)
        ev = df["market_cap"] + df["net_debt"]
        df["ebitda_to_ev"] = (df["ebitda_ttm"] / ev).where(ev > 0)

        mix_rows = latest_period_rows(mix, s) if mix is not None else None
        weights, coverage = commodity_exposures(mix_rows, tick, sec["primary_commodity"], names)
        df["commodity_coverage"] = coverage
        df["primary_commodity"] = weights.idxmax(axis=1).where(weights.sum(axis=1) > 0)
        regime_at = comm.xs(s, level="date")
        for lb in lookbacks:
            df[f"tailwind_lb{lb}"] = tailwind(weights, regime_at[f"regime_lb{lb}"])

        cc_rows = latest_period_rows(cc, s) if cc is not None else None
        risk_snap = latest_available(cr, s, key="country", order_col="year")["risk_score"] if cr is not None else None
        score, main_country = jurisdiction_risk(cc_rows, risk_snap, tick, sec["country"])
        df["jurisdiction_risk"] = score
        df["main_country"] = main_country

        rules = {
            "stale_price": df["stale_days"] > u["max_stale_days"],
            "short_history": df["n_obs"] < u["min_history_days"],
            "low_price": ~(df["close"] >= u["min_price"]),
            "small_cap": ~(df["market_cap"] >= u["min_market_cap"]),
            "illiquid": ~(df["adv"] >= u["min_adv"]),
            "zero_returns": df["zero_frac"] > u["max_zero_return_frac"],
            "no_fundamentals": df["period_end"].isna(),
            "old_fundamentals": df["fund_age_days"] > lags["max_fundamental_age_days"],
            "non_producer": ~(df["revenue_ttm"] > 0),
            "negative_ebitda": (~(df["ebitda_ttm"] > 0)) if u["require_positive_ebitda"] else False,
            "low_commodity_coverage": df["commodity_coverage"] < u["min_commodity_coverage"],
            "jurisdiction_risk": (df["jurisdiction_risk"] > exclude_above) if exclude_above is not None else False,
        }
        exclusion = pd.Series("", index=df.index, dtype=object)
        for name in reversed(EXCLUSION_ORDER):  # reversed so the first failing rule wins
            mask = pd.Series(rules[name], index=df.index).fillna(False).astype(bool)
            exclusion[mask] = name
        df["exclusion"] = exclusion
        df["eligible"] = exclusion.eq("")
        df["date"] = s
        frames.append(df.reset_index())

    frame = pd.concat(frames, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    return Panel(
        frame=frame,
        commodity=comm,
        signal_dates=pd.DatetimeIndex(sorted(frame.index.get_level_values("date").unique())),
        market=market,
        lookbacks=lookbacks,
        cfg=cfg,
    )

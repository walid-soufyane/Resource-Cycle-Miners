"""Weight functions for the RCQ strategy, its ablations, simple baselines and a placebo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import WeightFn
from .panel import Panel
from .portfolio import construct_portfolio
from .signals import aggregate_regime, composite, score_components


def rebalance_dates(panel: Panel, frequency: str) -> pd.DatetimeIndex:
    dates = panel.signal_dates
    if frequency == "monthly":
        return dates
    if frequency == "quarterly":
        return dates[dates.month.isin([3, 6, 9, 12])]
    raise ValueError(f"unknown rebalance frequency {frequency!r}")


def _by_date(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    return {d: g.droplevel("date") for d, g in frame.groupby(level="date")}


class Components:
    """Caches pillar scores per (lookback, use-operating-leverage) so variants reuse work."""

    def __init__(self, panel: Panel):
        self.panel = panel
        self.eligible = panel.eligible()
        self.eligible_by_date = _by_date(self.eligible)
        self._cache: dict[tuple[int, bool], pd.DataFrame] = {}

    def get(self, cfg: dict) -> pd.DataFrame:
        lb = int(cfg["commodity_signal"]["momentum_lookback_months"])
        use_ol = bool(cfg["company_signal"]["cycle_use_operating_leverage"])
        key = (lb, use_ol)
        if key not in self._cache:
            if lb not in self.panel.lookbacks:
                raise KeyError(f"lookback {lb} not in panel lookbacks {self.panel.lookbacks}")
            self._cache[key] = score_components(self.eligible, cfg, lookback=lb)
        return self._cache[key]


def rcq_weight_fn(comps: Components, cfg: dict) -> WeightFn:
    c = comps.get(cfg)
    score = composite(c, cfg["company_signal"]["pillar_weights"])
    score_by_date = {d: s.droplevel("date") for d, s in score.groupby(level="date")}
    agg = aggregate_regime(c)

    def fn(date: pd.Timestamp, previous: pd.Series) -> pd.Series:
        if date not in score_by_date:
            return pd.Series(dtype=float)
        return construct_portfolio(
            comps.eligible_by_date[date], score_by_date[date], set(previous.index), cfg, agg.get(date, np.nan)
        )

    return fn


def universe_weight_fn(comps: Components, scheme: str, vol_floor: float = 0.10) -> WeightFn:
    """Baselines over the whole eligible universe: cap-weighted, equal-weighted or inverse-volatility."""

    def fn(date: pd.Timestamp, previous: pd.Series) -> pd.Series:
        day = comps.eligible_by_date.get(date)
        if day is None or day.empty:
            return pd.Series(dtype=float)
        if scheme == "cap":
            w = day["market_cap"].clip(lower=0)
        elif scheme == "equal":
            w = pd.Series(1.0, index=day.index)
        elif scheme == "inverse_vol":
            v = day["vol"].fillna(day["vol"].median())
            w = 1.0 / np.maximum(v, vol_floor)
        else:
            raise ValueError(scheme)
        return w / w.sum()

    return fn


def score_persistence(score: pd.Series) -> float:
    """Mean month-to-month cross-sectional rank correlation of a (date, ticker) score."""
    ranks = score.unstack("ticker").rank(axis=1)
    cors = [ranks.iloc[k].corr(ranks.iloc[k - 1]) for k in range(1, len(ranks))]
    cors = [c for c in cors if np.isfinite(c)]
    return float(np.mean(cors)) if cors else 0.0


def placebo_weight_fn(comps: Components, cfg: dict, seed: int, persistence: float = 0.0) -> WeightFn:
    """Identical construction (buffers, caps, overlay) driven by random scores.

    Scores follow a per-ticker AR(1) with coefficient ``persistence`` so that the placebo trades
    about as much as the real score; i.i.d. scores would churn far more and lose to costs alone.
    """
    agg = aggregate_regime(comps.get(cfg))
    rng = np.random.default_rng(seed)
    rho = float(np.clip(persistence, 0.0, 0.999))
    state: dict[str, float] = {}

    def fn(date: pd.Timestamp, previous: pd.Series) -> pd.Series:
        day = comps.eligible_by_date.get(date)
        if day is None or day.empty:
            return pd.Series(dtype=float)
        values = []
        for ticker in day.index:
            shock = rng.standard_normal()
            prev = state.get(ticker)
            value = shock if prev is None else rho * prev + np.sqrt(1.0 - rho**2) * shock
            state[ticker] = value
            values.append(value)
        scores = pd.Series(values, index=day.index)
        return construct_portfolio(day, scores, set(previous.index), cfg, agg.get(date, np.nan))

    return fn

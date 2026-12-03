"""Portfolio construction: selection with a turnover buffer, risk-based weights, caps and overlay."""

from __future__ import annotations

import numpy as np
import pandas as pd

UNKNOWN = "__unknown__"


def select_names(
    scores: pd.Series,
    previous: set[str] | frozenset[str],
    entry_quantile: float,
    exit_quantile: float,
    min_holdings: int,
    max_holdings: int,
) -> list[str]:
    """Top-``entry_quantile`` names, keeping current holdings while they stay in the top ``exit_quantile``.

    The buffer (exit >= entry) reduces turnover from names oscillating around the cut-off.
    """
    s = scores.dropna().sort_values(ascending=False, kind="mergesort")
    if s.empty:
        return []
    pct = s.rank(pct=True, method="average")
    # rank pct = r/N with r = N for the best name; 'top q' means r > N(1-q)
    keep = [t for t in s.index if t in previous and pct[t] > 1.0 - exit_quantile + 1e-12]
    keep = keep[:max_holdings]
    chosen = list(keep)
    for t in s.index:
        if len(chosen) >= max_holdings:
            break
        if t not in chosen and pct[t] > 1.0 - entry_quantile + 1e-12:
            chosen.append(t)
    for t in s.index:
        if len(chosen) >= min(min_holdings, len(s)):
            break
        if t not in chosen:
            chosen.append(t)
    return sorted(chosen, key=lambda t: -s[t])


def base_weights(
    names: list[str],
    vol: pd.Series,
    method: str,
    scores: pd.Series | None = None,
    vol_floor: float = 0.10,
    market_cap: pd.Series | None = None,
) -> pd.Series:
    if not names:
        return pd.Series(dtype=float)
    idx = pd.Index(names)
    if method == "equal":
        w = pd.Series(1.0, index=idx)
    elif method == "market_cap":
        if market_cap is None:
            raise ValueError("market_cap weighting needs market capitalisations")
        w = market_cap.reindex(idx).astype(float).fillna(0.0).clip(lower=0.0)
        if w.sum() <= 0:
            w = pd.Series(1.0, index=idx)
    elif method == "inverse_vol":
        v = vol.reindex(idx).astype(float)
        v = v.fillna(v.median() if v.notna().any() else 0.3)
        w = 1.0 / np.maximum(v, vol_floor)
    elif method == "score":
        if scores is None:
            raise ValueError("score weighting needs scores")
        r = scores.reindex(idx).rank(method="average")
        w = r.astype(float)
    else:
        raise ValueError(f"unknown weighting {method!r}")
    return w / w.sum()


def apply_caps(
    weights: pd.Series,
    name_cap: pd.Series | float,
    groups: list[tuple[pd.Series, float]] | None = None,
    high_risk: pd.Series | None = None,
    high_risk_cap: float | None = None,
    max_iter: int = 500,
) -> pd.Series:
    """Enforce per-name, per-group and high-risk-bucket caps.

    Excess weight is redistributed pro rata to names that are below every cap that
    applies to them; whatever cannot be placed stays in cash, so the result always
    satisfies the caps and sums to at most the input total.
    """
    index = weights.index
    w = np.clip(weights.to_numpy(dtype=float), 0.0, None)
    if w.sum() > 1.0:
        w = w / w.sum()
    target = float(w.sum())
    if isinstance(name_cap, (int, float)):
        cap = np.full(len(w), float(name_cap))
    else:
        cap = np.clip(name_cap.reindex(index).fillna(0.0).to_numpy(dtype=float), 0.0, None)
    coded = []
    for labels, c in groups or []:
        codes, uniques = pd.factorize(labels.reindex(index).astype(object).fillna(UNKNOWN))
        coded.append((codes, len(uniques), float(c)))
    hr = high_risk.reindex(index).fillna(False).to_numpy(dtype=bool) if high_risk is not None else None
    tol = 1e-12

    def enforce(x: np.ndarray) -> np.ndarray:
        x = np.minimum(x, cap)
        for codes, k, c in coded:
            sums = np.bincount(codes, weights=x, minlength=k)
            scale = np.where(sums > c, c / np.where(sums > 0, sums, 1.0), 1.0)
            x = x * scale[codes]
        if hr is not None and high_risk_cap is not None:
            s = x[hr].sum()
            if s > high_risk_cap:
                x = np.where(hr, x * high_risk_cap / s, x)
        return x

    for _ in range(max_iter):
        w = enforce(w)
        deficit = target - w.sum()
        if deficit <= 1e-10:
            break
        free = (w > 0) & (w < cap - tol)
        for codes, k, c in coded:
            sums = np.bincount(codes, weights=w, minlength=k)
            free &= sums[codes] < c - tol
        if hr is not None and high_risk_cap is not None and w[hr].sum() >= high_risk_cap - tol:
            free &= ~hr
        if not free.any():
            break
        w = np.where(free, w + deficit * w / w[free].sum(), w)
    return pd.Series(enforce(w), index=index)


def liquidity_caps(adv: pd.Series, aum: float, max_participation: float, max_days: float) -> pd.Series:
    """Largest weight that can be traded within ``max_days`` at ``max_participation`` of ADV."""
    return (max_participation * max_days * adv.fillna(0.0) / aum).clip(lower=0.0)


def overlay_exposure(aggregate_regime: float, enabled: bool, threshold: float, min_exposure: float) -> float:
    """Equity exposure: 1 above ``threshold``, falling linearly to ``min_exposure`` at a regime of -1."""
    if not enabled or aggregate_regime is None or not np.isfinite(aggregate_regime):
        return 1.0
    if aggregate_regime >= threshold:
        return 1.0
    frac = (aggregate_regime + 1.0) / (threshold + 1.0)
    return float(min_exposure + (1.0 - min_exposure) * np.clip(frac, 0.0, 1.0))


def construct_portfolio(
    day: pd.DataFrame,
    scores: pd.Series,
    previous: set[str],
    cfg: dict,
    aggregate_regime: float | None = None,
) -> pd.Series:
    """Target weights for one signal date. ``day`` holds the eligible rows (indexed by ticker)."""
    p = cfg["portfolio"]
    names = select_names(
        scores,
        previous,
        p["entry_quantile"],
        max(p["exit_quantile"], p["entry_quantile"]),
        int(p["min_holdings"]),
        int(p["max_holdings"]),
    )
    if not names:
        return pd.Series(dtype=float)
    sub = day.loc[names]
    w = base_weights(names, sub["vol"], p["weighting"], scores, p["vol_floor"], sub["market_cap"])
    liq = p["liquidity"]
    cap = np.minimum(
        float(p["max_name_weight"]),
        liquidity_caps(sub["adv"], liq["aum"], liq["max_participation"], liq["max_days_to_trade"]),
    )
    group_cols = {"primary_commodity": "primary_commodity", "country": "main_country"}
    groups = [(sub[group_cols[g]], c) for g, c in p["group_caps"].items() if g in group_cols]
    risk = sub["jurisdiction_risk"]
    unknown_is_high = cfg["universe"]["missing_jurisdiction_risk"] == "high"
    high = (risk > p["high_risk_threshold"]) | (risk.isna() & unknown_is_high)
    w = apply_caps(w, cap, groups, high, p["max_high_risk_weight"])
    ov = p["regime_overlay"]
    exposure = overlay_exposure(aggregate_regime, ov["enabled"], ov["threshold"], ov["min_exposure"])
    return (w * exposure)[w > 0]

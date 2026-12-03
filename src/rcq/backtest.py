"""Daily backtest engine with monthly (or quarterly) rebalancing.

Timing convention (see the thesis, Section "Implementation"):

1. On signal date ``s`` (a month-end close) target weights are computed from data dated <= ``s``.
2. Trades execute at the close ``execution_lag_days`` trading days later (default 1).
3. Between rebalances, positions drift with total returns; cash earns the risk-free rate.
4. A security that stops trading because of a delisting is converted to cash on the
   next trading day at its delisting return (the actual one when supplied, otherwise
   a conservative default by delisting reason).
5. Trading costs are charged on every executed trade and deducted from cash.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel
from .features.market import TRADING_DAYS, MarketData

WeightFn = Callable[[pd.Timestamp, pd.Series], pd.Series]


@dataclass
class BacktestResult:
    name: str
    nav: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    exposure: pd.Series
    trades: pd.DataFrame
    weights: dict = field(default_factory=dict)
    delistings: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def delisting_schedule(
    market: MarketData, securities: pd.DataFrame, cfg: dict
) -> dict[int, list[tuple[int, float, str]]]:
    """Map trading-day position -> [(ticker column, delisting return, reason)].

    A position is closed on the first trading day after its last available price.
    Price histories that end early without a delisting record are treated as
    'other' delistings (conservative default return).
    """
    d = cfg["delisting"]
    defaults = {
        "performance": d["performance_return_if_missing"],
        "merger": d["merger_return_if_missing"],
        "other": d["other_return_if_missing"],
    }
    T = len(market.dates)
    last_pos = market.last_valid_pos[-1]
    sec = securities.set_index("ticker")
    out: dict[int, list[tuple[int, float, str]]] = {}
    for j, ticker in enumerate(market.tickers):
        lp = int(last_pos[j])
        if lp < 0 or lp >= T - 1:
            continue
        row = sec.loc[ticker] if ticker in sec.index else None
        delisted = row is not None and pd.notna(row["delisting_date"])
        if not delisted and lp >= T - 6:
            continue  # data simply ends a few days early
        reason = str(row["delisting_reason"]) if delisted and pd.notna(row["delisting_reason"]) else "other"
        actual = row["delisting_return"] if delisted else np.nan
        ret = float(actual) if pd.notna(actual) else float(defaults.get(reason, defaults["other"]))
        out.setdefault(lp + 1, []).append((j, ret, reason))
    return out


def run_backtest(
    market: MarketData,
    weight_fn: WeightFn,
    rebalance_dates: pd.DatetimeIndex,
    securities: pd.DataFrame,
    cfg: dict,
    name: str = "strategy",
    cost_model: CostModel | None = None,
    initial_capital: float | None = None,
) -> BacktestResult:
    lag = int(cfg["calendar"]["execution_lag_days"])
    band = float(cfg["portfolio"].get("trade_band", 0.0))
    if lag == 0:
        warnings.warn("execution_lag_days=0: trades assumed at the signal close", stacklevel=2)
    capital = float(initial_capital or cfg["evaluation"]["initial_capital"])
    T, N = len(market.dates), len(market.tickers)
    R = market.returns.to_numpy()
    has_price = market.adj_close.notna().to_numpy()
    rf = market.rf_daily.to_numpy()
    adv = market.adv.to_numpy()
    dvol = market.vol.to_numpy() / np.sqrt(TRADING_DAYS)
    mcap = market.market_cap.ffill().to_numpy()

    schedule: dict[int, pd.Timestamp] = {}
    for s in rebalance_dates:
        ps = market.pos(s)
        if ps + lag < T:
            schedule[ps + lag] = s
    if not schedule:
        raise ValueError("no rebalance can be executed inside the data range")
    start = min(schedule)
    delist = delisting_schedule(market, securities, cfg)

    positions = np.zeros(N)
    cash = capital
    nav = np.full(T, np.nan)
    cost_day = np.zeros(T)
    expo = np.full(T, np.nan)
    trade_rows = []
    weights_hist: dict[pd.Timestamp, pd.Series] = {}
    delist_log = []
    prev_target = pd.Series(dtype=float)

    for t in range(start, T):
        if t > start:
            r = R[t]
            positions = positions * (1.0 + np.nan_to_num(r, nan=0.0))
            cash = cash * (1.0 + rf[t])
        for j, dret, reason in delist.get(t, []):
            if positions[j] != 0.0:
                proceeds = positions[j] * (1.0 + dret)
                delist_log.append(
                    {
                        "date": market.dates[t],
                        "ticker": market.tickers[j],
                        "value": positions[j],
                        "return": dret,
                        "reason": reason,
                    }
                )
                cash += proceeds
                positions[j] = 0.0
        if t in schedule:
            s = schedule[t]
            target = weight_fn(s, prev_target)
            target = target[target > 0]
            weights_hist[s] = target
            prev_target = target
            w = np.zeros(N)
            if len(target):
                idx = market.tickers.get_indexer(target.index)
                if (idx < 0).any():
                    raise KeyError("weights reference tickers without price data")
                w[idx] = target.to_numpy()
            value = cash + positions.sum()
            tradable = has_price[t]
            hold = np.zeros(N, dtype=bool)
            if band > 0 and value > 0:
                current = positions / value
                hold = (w > 0) & (current > 0) & (np.abs(w - current) < band)
            ps = market.pos(s)
            cost = 0.0
            new_pos = positions
            for _ in range(2):  # second pass sizes the book net of the estimated cost
                tgt = np.where(tradable & ~hold, w * (value - cost), positions)
                trades = tgt - positions
                cost = float(cost_model.cost(trades, adv[ps], dvol[ps], mcap[ps]).sum()) if cost_model else 0.0
                new_pos = tgt
            trades = new_pos - positions
            positions = new_pos
            cash = cash - trades.sum() - cost
            cost_day[t] += cost
            trade_rows.append(
                {
                    "date": market.dates[t],
                    "signal_date": s,
                    "turnover": 0.5 * np.abs(trades).sum() / value if value > 0 else np.nan,
                    "cost": cost,
                    "cost_frac": cost / value if value > 0 else np.nan,
                    "n_holdings": int((positions > 0).sum()),
                    "target_exposure": float(w.sum()),
                }
            )
        nav[t] = cash + positions.sum()
        expo[t] = positions.sum() / nav[t] if nav[t] > 0 else np.nan

    idx = market.dates[start:]
    nav_s = pd.Series(nav[start:], index=idx, name=name)
    ret = nav_s.pct_change().fillna(0.0)
    gross = ((nav_s + pd.Series(cost_day[start:], index=idx)) / nav_s.shift(1) - 1.0).fillna(0.0)
    return BacktestResult(
        name=name,
        nav=nav_s,
        returns=ret,
        gross_returns=gross,
        exposure=pd.Series(expo[start:], index=idx),
        trades=pd.DataFrame(trade_rows),
        weights=weights_hist,
        delistings=delist_log,
        meta={"execution_lag_days": lag, "initial_capital": capital, "costs": cost_model is not None},
    )

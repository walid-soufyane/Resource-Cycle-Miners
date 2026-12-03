"""Market data in wide (date x ticker) form plus trailing risk and liquidity statistics.

Every rolling statistic on date ``t`` uses observations up to and including ``t``.
Returns across trading halts are attributed to the first day prices resume.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    tickers: pd.Index
    close: pd.DataFrame
    adj_close: pd.DataFrame
    returns: pd.DataFrame
    market_cap: pd.DataFrame
    dollar_volume: pd.DataFrame
    vol: pd.DataFrame
    adv: pd.DataFrame
    zero_frac: pd.DataFrame
    n_obs: pd.DataFrame
    last_valid_pos: np.ndarray
    rf_daily: pd.Series

    def pos(self, date: pd.Timestamp) -> int:
        return int(self.dates.get_loc(date))


def month_end_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in ``dates``."""
    s = pd.Series(dates, index=dates)
    last = s.groupby(dates.to_period("M")).max()
    return pd.DatetimeIndex(last.to_numpy()).astype("datetime64[ns]")


def build_market_data(prices: pd.DataFrame, rates: pd.DataFrame, cfg: dict) -> MarketData:
    u = cfg["universe"]
    p = cfg["portfolio"]

    def wide(col: str) -> pd.DataFrame:
        return prices.pivot(index="date", columns="ticker", values=col).sort_index()

    adj = wide("adj_close")
    close = wide("close").reindex_like(adj)
    volume = wide("volume").reindex_like(adj)
    mcap = wide("market_cap").reindex_like(adj)
    prev = adj.ffill().shift(1)
    rets = adj / prev - 1.0
    dollar_volume = close * volume
    vw = int(p["vol_window"])
    vol = rets.rolling(vw, min_periods=max(20, vw // 2)).std() * np.sqrt(TRADING_DAYS)
    aw = int(u["adv_window"])
    adv = dollar_volume.rolling(aw, min_periods=max(5, (2 * aw) // 3)).median()
    zw = int(u["zero_return_window"])
    zero = (rets == 0).astype(float).where(rets.notna())
    zero_frac = zero.rolling(zw, min_periods=max(5, (2 * zw) // 3)).mean()
    n_obs = adj.notna().cumsum()
    T = len(adj)
    pos = np.where(adj.notna().to_numpy(), np.arange(T)[:, None], -1)
    last_valid_pos = np.maximum.accumulate(pos, axis=0)

    rf = rates.set_index("date")["rf_annual"].sort_index()
    rf = rf[~rf.index.duplicated(keep="last")]
    rf = rf.reindex(adj.index.union(rf.index)).ffill().reindex(adj.index).fillna(0.0)
    rf_daily = (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0

    return MarketData(
        dates=pd.DatetimeIndex(adj.index).astype("datetime64[ns]"),
        tickers=adj.columns,
        close=close,
        adj_close=adj,
        returns=rets,
        market_cap=mcap,
        dollar_volume=dollar_volume,
        vol=vol,
        adv=adv,
        zero_frac=zero_frac,
        n_obs=n_obs,
        last_valid_pos=last_valid_pos,
        rf_daily=rf_daily,
    )

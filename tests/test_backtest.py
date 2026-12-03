import numpy as np
import pandas as pd
import pytest

from rcq.backtest import run_backtest
from rcq.costs import CostModel
from rcq.features.market import build_market_data

from .conftest import make_prices, make_securities, small_cfg


def _market(returns, rf=0.0, **kw):
    prices = make_prices(returns, **kw)
    rates = pd.DataFrame({"date": [prices["date"].min()], "rf_annual": [rf]})
    cfg = small_cfg(**{"portfolio.trade_band": 0.0})
    return build_market_data(prices, rates, cfg), cfg


def _fixed(weights):
    def fn(date, previous):
        return pd.Series(weights, dtype=float)

    return fn


def test_nav_tracks_single_asset_after_execution():
    rets = [0.0, 0.01, -0.02, 0.03, 0.05, -0.01, 0.02]
    market, cfg = _market({"A": rets})
    signal = market.dates[1]
    res = run_backtest(market, _fixed({"A": 1.0}), pd.DatetimeIndex([signal]), make_securities(["A"]), cfg)
    # executed at the close of dates[2] (lag 1): the return of dates[2] itself is NOT earned
    assert res.nav.index[0] == market.dates[2]
    expected = np.cumprod(1 + np.array(rets[3:]))
    np.testing.assert_allclose(res.nav.to_numpy()[1:] / res.nav.iloc[0], expected)


def test_same_day_information_cannot_be_traded():
    """A signal that 'knows' the next day's return is useless with a one-day execution lag."""
    rets = {"A": [0, 0.0, 0.10, -0.10, 0.10, -0.10, 0.10, -0.10], "B": [0, 0.0, -0.10, 0.10, -0.10, 0.10, -0.10, 0.10]}
    market, cfg = _market(rets)

    def peeking(date, previous):
        p = market.pos(date)
        nxt = market.returns.iloc[p + 1]
        return pd.Series({nxt.idxmax(): 1.0})

    res = run_backtest(market, peeking, market.dates[1:6], make_securities(["A", "B"]), cfg)
    assert res.nav.iloc[-1] < res.nav.iloc[0]  # always holds yesterday's winner, i.e. today's loser


def test_costs_are_deducted_exactly():
    market, cfg = _market({"A": [0.0] * 6})
    cm = CostModel(
        commission_bps=10,
        half_spread_large_bps=0,
        half_spread_mid_bps=0,
        half_spread_small_bps=0,
        impact_coefficient=0.0,
    )
    res = run_backtest(
        market,
        _fixed({"A": 1.0}),
        pd.DatetimeIndex([market.dates[1]]),
        make_securities(["A"]),
        cfg,
        cost_model=cm,
        initial_capital=1e6,
    )
    cost = res.trades["cost"].iloc[0]
    assert cost == pytest.approx(1e6 * (1 - 1e-3) * 1e-3, rel=1e-6)
    assert res.nav.iloc[-1] == pytest.approx(1e6 - cost)


def test_delisting_uses_actual_or_default_return():
    rets = {"A": [0.0] * 4 + [np.nan] * 4, "B": [0.0] * 8}
    market, cfg = _market(rets)
    last_a = market.dates[3]
    sec = make_securities(["A", "B"], {"A": {"date": last_a, "reason": "merger", "return": 0.30}})
    res = run_backtest(
        market, _fixed({"A": 0.5, "B": 0.5}), pd.DatetimeIndex([market.dates[0]]), sec, cfg, initial_capital=1.0
    )
    assert res.nav.iloc[-1] == pytest.approx(0.5 * 1.30 + 0.5)
    assert res.delistings[0]["reason"] == "merger"
    sec = make_securities(["A", "B"], {"A": {"date": last_a, "reason": "performance"}})
    res = run_backtest(
        market, _fixed({"A": 0.5, "B": 0.5}), pd.DatetimeIndex([market.dates[0]]), sec, cfg, initial_capital=1.0
    )
    assert res.nav.iloc[-1] == pytest.approx(0.5 * (1 + cfg["delisting"]["performance_return_if_missing"]) + 0.5)


def test_cash_earns_the_risk_free_rate_and_overlay_cash_is_kept():
    market, cfg = _market({"A": [0.0] * 30}, rf=0.05)
    res = run_backtest(
        market,
        _fixed({"A": 0.5}),
        pd.DatetimeIndex([market.dates[0]]),
        make_securities(["A"]),
        cfg,
        initial_capital=1.0,
    )
    daily = (1.05) ** (1 / 252) - 1
    assert res.nav.iloc[-1] == pytest.approx(0.5 + 0.5 * (1 + daily) ** (len(res.nav) - 1))
    assert res.exposure.iloc[0] == pytest.approx(0.5)


def test_trade_band_skips_small_reweights():
    market, cfg = _market({"A": [0.0] * 10, "B": [0.0] * 10})
    cfg = small_cfg(**{"portfolio.trade_band": 0.05})
    weights = iter([{"A": 0.5, "B": 0.5}, {"A": 0.52, "B": 0.48}])
    res = run_backtest(
        market, lambda d, p: pd.Series(next(weights)), market.dates[[0, 3]], make_securities(["A", "B"]), cfg
    )
    assert res.trades["turnover"].iloc[1] == pytest.approx(0.0)

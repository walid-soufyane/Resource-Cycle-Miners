import numpy as np
import pandas as pd
import pytest

from rcq.signals import composite, score_components, weighted_mean, winsorized_z


def test_winsorized_z_standardises_and_clips():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    z = winsorized_z(x, 0.2)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std(ddof=0) == pytest.approx(1.0)
    raw = (x - x.mean()) / x.std(ddof=0)
    # the outlier is clipped to the 80th percentile, so it sits closer to the rest of the sample
    assert (z.iloc[-1] - z.iloc[-2]) < (raw.iloc[-1] - raw.iloc[-2])


def test_winsorized_z_degenerate_cases():
    assert winsorized_z(pd.Series([1.0, np.nan]), 0.05).tolist()[0] == 0.0
    assert (winsorized_z(pd.Series([2.0, 2.0, 2.0, 2.0]), 0.05) == 0.0).all()


def test_weighted_mean_ignores_missing_components():
    a = pd.Series([1.0, np.nan, np.nan])
    b = pd.Series([3.0, 2.0, np.nan])
    out = weighted_mean({"a": a, "b": b, "c": a}, {"a": 1.0, "b": 1.0, "c": 0.0})
    assert out.tolist()[:2] == [2.0, 2.0]
    assert np.isnan(out.iloc[2])


def _toy_eligible():
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2020-01-31")], list("ABCDEF")], names=["date", "ticker"])
    return pd.DataFrame(
        {
            "cost_margin": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            "asset_growth": [0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
            "net_issuance": [0.0] * 6,
            "net_debt_to_ebitda": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "reserve_life_years": [10.0] * 6,
            "book_to_market": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "ebitda_to_ev": [0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            "tailwind_lb12": [0.5] * 6,
            "market_cap": [1e9] * 6,
        },
        index=idx,
    )


def test_pillar_sign_conventions(cfg):
    c = score_components(_toy_eligible(), cfg, lookback=12)
    q = c["quality"].droplevel("date")
    v = c["value"].droplevel("date")
    assert q["A"] > q["F"]  # high margin, low growth, low leverage = high quality
    assert v["F"] > v["A"]  # cheaper = higher value
    cyc = c["cycle"].droplevel("date")
    assert cyc["F"] > cyc["A"]  # positive tailwind favours higher operating leverage


def test_negative_tailwind_favours_low_cost_producers(cfg):
    e = _toy_eligible()
    e["tailwind_lb12"] = -0.5
    cyc = score_components(e, cfg, lookback=12)["cycle"].droplevel("date")
    assert cyc["A"] > cyc["F"]


def test_composite_weights(cfg):
    c = score_components(_toy_eligible(), cfg, lookback=12)
    only_value = composite(c, {"cycle": 0.0, "quality": 0.0, "value": 1.0})
    pd.testing.assert_series_equal(only_value, c["value"].rename("score"))
    with pytest.raises(ValueError):
        composite(c, {"cycle": 0.0, "quality": 0.0, "value": 0.0})

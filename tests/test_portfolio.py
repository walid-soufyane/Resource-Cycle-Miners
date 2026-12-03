import numpy as np
import pandas as pd
import pytest

from rcq.portfolio import apply_caps, base_weights, construct_portfolio, liquidity_caps, overlay_exposure, select_names
from rcq.signals import composite, score_components


def _scores(n=20):
    return pd.Series(np.linspace(1, -1, n), index=[f"T{i:02d}" for i in range(n)])


def test_selection_entry_exit_buffer():
    s = _scores(20)  # T00 best ... T19 worst
    fresh = select_names(s, set(), 0.4, 0.5, 2, 25)
    assert set(fresh) == {f"T{i:02d}" for i in range(8)}  # top 40%
    held = select_names(s, {"T09"}, 0.4, 0.5, 2, 25)  # T09 in top 50%: kept
    assert "T09" in held
    dropped = select_names(s, {"T12"}, 0.4, 0.5, 2, 25)  # T12 outside top 50%: sold
    assert "T12" not in dropped


def test_selection_respects_min_and_max_holdings():
    s = _scores(20)
    assert len(select_names(s, set(), 0.1, 0.1, 5, 25)) == 5
    assert len(select_names(s, set(), 0.9, 0.9, 2, 6)) == 6
    assert select_names(pd.Series(dtype=float), set(), 0.4, 0.5, 2, 6) == []


def test_caps_are_satisfied_and_weights_bounded():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = rng.integers(5, 30)
        w = pd.Series(rng.random(n), index=[f"N{i}" for i in range(n)])
        w /= w.sum()
        comm = pd.Series(rng.choice(["gold", "copper", "zinc"], n), index=w.index)
        ctry = pd.Series(rng.choice(["A", "B", "C", "D"], n), index=w.index)
        hr = pd.Series(rng.random(n) < 0.3, index=w.index)
        cap = pd.Series(rng.uniform(0.03, 0.2, n), index=w.index)
        out = apply_caps(w, cap, [(comm, 0.4), (ctry, 0.4)], hr, 0.2)
        assert (out >= -1e-12).all()
        assert out.sum() <= 1.0 + 1e-9
        assert (out <= cap + 1e-9).all()
        assert out.groupby(comm).sum().max() <= 0.4 + 1e-9
        assert out.groupby(ctry).sum().max() <= 0.4 + 1e-9
        assert out[hr].sum() <= 0.2 + 1e-9


def test_caps_redistribute_and_leave_infeasible_excess_in_cash():
    w = pd.Series([0.7, 0.1, 0.1, 0.1], index=list("ABCD"))
    out = apply_caps(w, 0.4)
    assert out["A"] == pytest.approx(0.4)
    assert out.sum() == pytest.approx(1.0)  # 0.3 excess redistributed to B, C, D
    out = apply_caps(pd.Series([0.5, 0.5], index=list("AB")), 0.3)
    assert out.sum() == pytest.approx(0.6)  # only 2 x 30% can be placed; the rest is cash
    untouched = pd.Series([0.25, 0.25, 0.25, 0.25], index=list("ABCD"))
    pd.testing.assert_series_equal(apply_caps(untouched, 0.5), untouched)


def test_overlay_exposure_ramp():
    assert overlay_exposure(0.3, True, -0.25, 0.5) == 1.0
    assert overlay_exposure(-1.0, True, -0.25, 0.5) == pytest.approx(0.5)
    assert overlay_exposure(-0.625, True, -0.25, 0.5) == pytest.approx(0.75)
    assert overlay_exposure(-0.9, False, -0.25, 0.5) == 1.0
    assert overlay_exposure(float("nan"), True, -0.25, 0.5) == 1.0


def test_liquidity_cap_and_weighting_schemes():
    adv = pd.Series([1e6, 1e7, np.nan], index=list("ABC"))
    caps = liquidity_caps(adv, aum=5e7, max_participation=0.1, max_days=5)
    assert caps.tolist() == pytest.approx([0.01, 0.10, 0.0])
    vol = pd.Series([0.2, 0.4], index=list("AB"))
    iv = base_weights(["A", "B"], vol, "inverse_vol")
    assert iv["A"] == pytest.approx(2 / 3)
    mc = base_weights(["A", "B"], vol, "market_cap", market_cap=pd.Series([3.0, 1.0], index=list("AB")))
    assert mc["A"] == pytest.approx(0.75)


def test_constructed_portfolio_meets_all_constraints(small_panel, cfg):
    comps = score_components(small_panel.eligible(), cfg)
    score = composite(comps, cfg["company_signal"]["pillar_weights"])
    p = cfg["portfolio"]
    for date in small_panel.signal_dates[::6]:
        day = small_panel.eligible().xs(date, level="date")
        w = construct_portfolio(day, score.xs(date, level="date"), set(), cfg, aggregate_regime=0.0)
        if w.empty:
            continue
        assert w.sum() <= 1.0 + 1e-9
        assert (w <= p["max_name_weight"] + 1e-9).all()
        assert (
            w.groupby(day.loc[w.index, "primary_commodity"]).sum().max() <= p["group_caps"]["primary_commodity"] + 1e-9
        )
        assert w.groupby(day.loc[w.index, "main_country"]).sum().max() <= p["group_caps"]["country"] + 1e-9
        assert set(w.index) <= set(day.index)  # only eligible names

import numpy as np
import pandas as pd
import pytest

from rcq.features.commodity import combine, commodity_signals, sample_asof
from rcq.features.market import month_end_dates


def _commodities(n_months=48, carry=0.10, drift=0.02):
    days = pd.bdate_range("2015-01-01", periods=n_months * 21)
    t = np.arange(len(days))
    price = 100 * np.exp(drift * t / 21)
    df = pd.DataFrame(
        {
            "date": days.astype("datetime64[ns]"),
            "commodity": "copper",
            "price": price,
            "next_price": price * np.exp(-carry * 0.25),
            "tenor_gap_years": 0.25,
            "inventory": np.nan,
        }
    )
    return df, month_end_dates(pd.DatetimeIndex(days))


def _cfg(cfg):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    out["universe"] = dict(cfg["universe"], commodities=["copper"])
    return out


def test_sample_asof_never_looks_forward_and_respects_gap():
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-10", "2020-03-01"]).astype("datetime64[ns]")
    wide = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    dates = pd.DatetimeIndex(["2020-01-09", "2020-01-15", "2020-02-28", "2020-03-01"]).astype("datetime64[ns]")
    out = sample_asof(wide, dates, max_gap_days=20)
    assert out["x"].tolist()[:2] == [1.0, 2.0]
    assert np.isnan(out["x"].iloc[2])  # last obs 49 days old
    assert out["x"].iloc[3] == 3.0


def test_momentum_and_carry_formulas(cfg):
    comm, dates = _commodities()
    sig = commodity_signals(comm, dates, _cfg(cfg), lookbacks=[12]).xs("copper", level="commodity")
    p = sample_asof(comm.pivot(index="date", columns="commodity", values="price"), dates, 10)["copper"]
    expected = np.log(p).diff(12)
    pd.testing.assert_series_equal(sig["mom_raw_lb12"], expected, check_names=False)
    assert sig["carry_raw"].dropna().iloc[-1] == pytest.approx(0.10)  # backwardation -> positive carry
    for col in ("mom_z_lb12", "carry_z", "regime_lb12"):
        s = sig[col].dropna()
        assert ((s >= -1) & (s <= 1)).all()


def test_contango_gives_negative_carry(cfg):
    comm, dates = _commodities(carry=-0.08)
    sig = commodity_signals(comm, dates, _cfg(cfg), lookbacks=[12]).xs("copper", level="commodity")
    assert (sig["carry_raw"].dropna() < 0).all()


def test_combine_skips_missing_components():
    a = pd.DataFrame({"c": [0.5, np.nan]})
    b = pd.DataFrame({"c": [-0.5, 0.2]})
    out = combine({"momentum": a, "carry": b, "inventory": None}, {"momentum": 0.5, "carry": 0.5, "inventory": 0.0})
    assert out["c"].tolist() == pytest.approx([0.0, 0.2])


def test_commodity_signals_are_truncation_invariant(small_bundle, cfg):
    dates = month_end_dates(pd.DatetimeIndex(small_bundle.prices["date"].unique()).sort_values())
    cut = dates[40]
    full = commodity_signals(small_bundle.commodities, dates, cfg, lookbacks=[6, 12])
    trunc_comm = small_bundle.commodities[small_bundle.commodities["date"] <= cut]
    trunc = commodity_signals(trunc_comm, dates[dates <= cut], cfg, lookbacks=[6, 12])
    left = full.loc[full.index.get_level_values("date") <= cut]
    pd.testing.assert_frame_equal(left, trunc)

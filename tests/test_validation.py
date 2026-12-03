from copy import deepcopy

import numpy as np
import pandas as pd

from rcq.data.validation import validate_bundle


def test_clean_synthetic_bundle_has_no_errors(small_bundle, cfg):
    rep = validate_bundle(small_bundle, cfg)
    assert rep.ok, rep.summary()


def test_detects_schema_and_point_in_time_violations(small_bundle, cfg):
    b = deepcopy(small_bundle)
    b.prices = pd.concat([b.prices, b.prices.iloc[[0]]], ignore_index=True)  # duplicate row
    b.prices.loc[5, "adj_close"] = -1.0
    b.fundamentals.loc[0, "report_date"] = b.fundamentals.loc[0, "period_end"] - pd.Timedelta(days=1)
    rep = validate_bundle(b, cfg)
    errors = rep.checks("ERROR")
    assert {"duplicate_rows", "non_positive_adj_close", "report_before_period_end"} <= errors


def test_detects_prices_after_delisting(small_bundle, cfg):
    b = deepcopy(small_bundle)
    t = b.prices["ticker"].iloc[0]
    first = b.prices.loc[b.prices["ticker"] == t, "date"].min()
    b.securities.loc[b.securities["ticker"] == t, ["delisting_date", "delisting_reason"]] = [first, "merger"]
    assert "price_after_delisting" in validate_bundle(b, cfg).checks("ERROR")


def test_warns_on_survivorship_stale_and_units(small_bundle, cfg):
    b = deepcopy(small_bundle)
    b.securities["delisting_date"] = pd.NaT
    b.securities["delisting_reason"] = pd.NA
    t = b.prices["ticker"].iloc[0]
    idx = b.prices.index[b.prices["ticker"] == t][10:20]
    b.prices.loc[idx, "adj_close"] = b.prices.loc[idx[0], "adj_close"]  # 10 unchanged prices
    b.rates["rf_annual"] = b.rates["rf_annual"] * 100  # percent instead of decimal
    warns = validate_bundle(b, cfg).checks("WARN")
    assert {"no_delistings", "stale_prices", "rate_units"} <= warns


def test_flags_extreme_returns_and_bad_mix(small_bundle, cfg):
    b = deepcopy(small_bundle)
    i = b.prices.index[50]
    b.prices.loc[i, "adj_close"] *= 3.0
    b.revenue_mix.loc[0, "share"] = 0.1
    rep = validate_bundle(b, cfg)
    assert "extreme_return" in rep.checks("WARN")
    assert "shares_do_not_sum_to_one" in rep.checks("WARN")
    assert np.isfinite(rep.to_frame()["count"]).all()

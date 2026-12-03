"""Look-ahead guards on the whole feature pipeline.

If any feature at date t depended on information published after t, truncating or
perturbing the data after t would change it. These tests fail in that case.
"""

from copy import deepcopy

import numpy as np
import pandas as pd

from rcq.panel import build_panel
from rcq.pit import truncate_bundle
from rcq.signals import score_components


def _cut(panel, k=30):
    return panel.signal_dates[k]


def test_panel_is_truncation_invariant(small_bundle, small_panel, cfg):
    cut = _cut(small_panel)
    trunc = build_panel(truncate_bundle(small_bundle, cut, cfg), cfg, lookbacks=[6, 12])
    full = small_panel.frame.loc[small_panel.frame.index.get_level_values("date") <= cut]
    pd.testing.assert_frame_equal(full, trunc.frame, check_dtype=False)


def test_future_perturbation_does_not_change_past_scores(small_bundle, small_panel, cfg):
    cut = _cut(small_panel)
    b = deepcopy(small_bundle)
    rng = np.random.default_rng(0)
    later = b.prices["date"] > cut
    shock = rng.uniform(0.5, 1.5, later.sum())
    for col in ("close", "adj_close", "market_cap"):
        b.prices.loc[later, col] = b.prices.loc[later, col] * shock
    b.prices.loc[later, "volume"] *= rng.uniform(0.1, 10.0, later.sum())
    b.fundamentals.loc[b.fundamentals["period_end"] > cut, ["ebitda_ttm", "total_assets"]] *= 3.0
    b.commodities.loc[b.commodities["date"] > cut, ["price", "next_price"]] *= 2.0
    perturbed = build_panel(b, cfg, lookbacks=[6, 12])
    mask_a = small_panel.frame.index.get_level_values("date") <= cut
    mask_b = perturbed.frame.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(small_panel.frame.loc[mask_a], perturbed.frame.loc[mask_b])
    sa = score_components(small_panel.eligible(), cfg)
    sb = score_components(perturbed.eligible(), cfg)
    pd.testing.assert_frame_equal(
        sa.loc[sa.index.get_level_values("date") <= cut], sb.loc[sb.index.get_level_values("date") <= cut]
    )


def test_unpublished_fundamentals_are_invisible(small_bundle, small_panel, cfg):
    """A report dated after the signal date must not be used, even if its period ended before."""
    date = small_panel.signal_dates[20]
    row = small_panel.frame.xs(date, level="date")
    assert (row["available_date"].dropna() <= date).all()


def test_delisted_securities_leave_the_universe(small_bundle, small_panel):
    sec = small_bundle.securities.dropna(subset=["delisting_date"])
    frame = small_panel.frame.reset_index()
    for _, s in sec.iterrows():
        rows = frame[frame["ticker"] == s["ticker"]]
        assert (rows["date"] < s["delisting_date"]).all()

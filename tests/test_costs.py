import numpy as np
import pytest

from rcq.costs import CostModel


def test_zero_trade_costs_nothing_and_cost_is_monotone():
    cm = CostModel()
    q = np.array([0.0, 1e5, 1e6, 1e7])
    c = cm.cost(q, np.full(4, 1e7), np.full(4, 0.02), np.full(4, 5e9))
    assert c[0] == 0.0
    assert np.all(np.diff(c) > 0)
    assert np.all(np.diff(c / np.maximum(q, 1))[1:] > 0)  # cost per dollar rises with size (impact)


def test_formula_and_spread_buckets():
    cm = CostModel(
        commission_bps=2,
        half_spread_large_bps=5,
        half_spread_mid_bps=10,
        half_spread_small_bps=25,
        impact_coefficient=0.5,
        impact_exponent=0.5,
    )
    q, adv, sig = 1e6, 1e8, 0.02
    expected_fixed = q * (2 + 5) / 1e4
    expected_impact = q * 0.5 * sig * (q / adv) ** 0.5
    got = cm.cost(np.array([q]), np.array([adv]), np.array([sig]), np.array([2e10]))[0]
    assert got == pytest.approx(expected_fixed + expected_impact)
    assert cm.half_spread_bps(np.array([2e10, 5e9, 1e9])).tolist() == [5, 10, 25]


def test_multiplier_scales_costs_and_missing_adv_is_penalised():
    base = CostModel()
    stressed = CostModel(multiplier=3.0)
    args = (np.array([1e6]), np.array([1e7]), np.array([0.02]), np.array([1e9]))
    assert stressed.cost(*args)[0] == pytest.approx(3 * base.cost(*args)[0])
    no_adv = base.cost(np.array([1e6]), np.array([np.nan]), np.array([0.02]), np.array([1e9]))[0]
    assert no_adv > base.cost(*args)[0]  # unknown liquidity is treated as 100% participation

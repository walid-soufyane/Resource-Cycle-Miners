import math

import numpy as np
import pandas as pd
import pytest

from rcq.analysis import newey_west_t
from rcq.metrics import (
    bootstrap_sharpe_difference,
    deflated_sharpe,
    expected_max_sharpe,
    max_drawdown,
    monthly_returns,
    perf_stats,
    probabilistic_sharpe,
    stationary_bootstrap_indices,
)


def _daily(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_monthly_compounding():
    d = _daily([0.01] * 40)
    m = monthly_returns(d)
    jan = (1.01) ** len(d.loc["2020-01"]) - 1
    assert m.iloc[0] == pytest.approx(jan)


def test_max_drawdown_known_path():
    d = _daily([0.10, -0.50, 0.20])
    assert max_drawdown(d) == pytest.approx(-0.5)


def test_perf_stats_sharpe_and_cagr():
    rng = np.random.default_rng(3)
    d = _daily(rng.normal(0.0004, 0.01, 252 * 5))
    rf = pd.Series(0.0, index=d.index)
    st = perf_stats(d, rf, d * 0.5)
    m = monthly_returns(d)
    assert st["sharpe"] == pytest.approx(m.mean() / m.std(ddof=1) * math.sqrt(12))
    assert st["cagr"] == pytest.approx((1 + m).prod() ** (12 / len(m)) - 1)
    assert st["beta"] == pytest.approx(2.0, rel=0.05)


def test_probabilistic_and_deflated_sharpe():
    assert probabilistic_sharpe(0.2, 0.2, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0
    rng = np.random.default_rng(5)
    x = rng.normal(0.01, 0.05, 240)
    trials = rng.normal(0.1, 0.05, 50)
    d = deflated_sharpe(x, trials)
    assert d["dsr"] < d["psr_vs_zero"]
    assert deflated_sharpe(x, np.array([0.1]))["dsr"] == pytest.approx(d["psr_vs_zero"])


def test_stationary_bootstrap_properties():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(100, 5.0, 200, rng)
    assert idx.shape == (200, 100) and idx.min() >= 0 and idx.max() < 100
    continued = (idx[:, 1:] == (idx[:, :-1] + 1) % 100).mean()
    assert continued == pytest.approx(1 - 1 / 5.0, abs=0.03)


def test_bootstrap_difference_is_reproducible_and_brackets_point():
    rng = np.random.default_rng(9)
    a = pd.Series(rng.normal(0.01, 0.04, 120))
    b = pd.Series(rng.normal(0.00, 0.04, 120))
    r1 = bootstrap_sharpe_difference(a, b, reps=500, seed=1)
    r2 = bootstrap_sharpe_difference(a, b, reps=500, seed=1)
    assert r1 == r2
    assert r1["ci_low"] < r1["diff"] < r1["ci_high"]


def test_newey_west_t_matches_simple_t_without_autocorrelation():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(0.1, 1.0, 5000))
    simple = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    assert newey_west_t(x, 0) == pytest.approx(simple)
    assert newey_west_t(x, 12) == pytest.approx(simple, rel=0.1)

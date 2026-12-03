"""Performance and inference statistics.

Headline statistics use *monthly* returns compounded from daily NAVs (the
strategy rebalances monthly); maximum drawdown uses the daily NAV. Inference:

* Probabilistic Sharpe ratio (Bailey and Lopez de Prado, 2012), allowing for skewness and kurtosis;
* Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014), which raises the bar for the number
  and dispersion of the variants tried in the sensitivity analysis;
* stationary block bootstrap (Politis and Romano, 1994) for the Sharpe difference versus a benchmark.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def monthly_returns(daily: pd.Series) -> pd.Series:
    d = daily.dropna()
    if d.empty:
        return d
    m = (1.0 + d).groupby(d.index.to_period("M")).prod() - 1.0
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def drawdown(daily_returns: pd.Series) -> pd.Series:
    nav = (1.0 + daily_returns.fillna(0.0)).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav.to_numpy()]))[1:]
    return pd.Series(nav.to_numpy() / peak - 1.0, index=nav.index)


def max_drawdown(daily_returns: pd.Series) -> float:
    dd = drawdown(daily_returns)
    return float(dd.min()) if len(dd) else 0.0


def sharpe(excess_monthly: pd.Series) -> float:
    x = excess_monthly.dropna()
    if len(x) < 3 or x.std(ddof=1) <= 1e-12:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR))


def perf_stats(daily: pd.Series, rf_daily: pd.Series, bench_daily: pd.Series | None = None) -> dict[str, float]:
    m = monthly_returns(daily)
    rfm = monthly_returns(rf_daily.reindex(daily.index).fillna(0.0)).reindex(m.index).fillna(0.0)
    ex = m - rfm
    n = len(m)
    growth = float((1.0 + m).prod())
    cagr = growth ** (PERIODS_PER_YEAR / n) - 1.0 if n and growth > 0 else float("nan")
    downside = np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2)) * math.sqrt(PERIODS_PER_YEAR) if n else np.nan
    mdd = max_drawdown(daily)
    out = {
        "months": n,
        "cagr": cagr,
        "ann_vol": float(m.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)) if n > 1 else float("nan"),
        "sharpe": sharpe(ex),
        "sortino": float(ex.mean() * PERIODS_PER_YEAR / downside) if downside and downside > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "hit_rate": float((m > 0).mean()) if n else float("nan"),
    }
    if bench_daily is not None:
        b = monthly_returns(bench_daily.reindex(daily.index).fillna(0.0)).reindex(m.index)
        active = (m - b).dropna()
        te = float(active.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)) if len(active) > 2 else float("nan")
        var_b = float(b.var(ddof=1))
        out.update(
            {
                "active_return": float(active.mean() * PERIODS_PER_YEAR),
                "tracking_error": te,
                "information_ratio": float(active.mean() * PERIODS_PER_YEAR / te) if te and te > 0 else float("nan"),
                "beta": float(np.cov(m.loc[b.index], b, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan"),
                "active_hit_rate": float((active > 0).mean()) if len(active) else float("nan"),
            }
        )
    return out


def turnover_stats(trades: pd.DataFrame, rebalances_per_year: int) -> dict[str, float]:
    """Annualised one-way turnover (first portfolio build excluded) and annual cost drag."""
    if trades is None or len(trades) < 2:
        return {"turnover": float("nan"), "cost_drag": float("nan"), "avg_holdings": float("nan")}
    t = trades.iloc[1:]
    years = max((trades["date"].iloc[-1] - trades["date"].iloc[0]).days / 365.25, 1e-9)
    return {
        "turnover": float(t["turnover"].mean() * rebalances_per_year),
        "cost_drag": float(trades["cost_frac"].sum() / years),
        "avg_holdings": float(trades["n_holdings"].mean()),
    }


# --------------------------------------------------------------------------- inference
def sharpe_moments(x: np.ndarray) -> tuple[float, float, float]:
    """Per-period Sharpe ratio, skewness and (non-excess) kurtosis."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    mu, sd = x.mean(), x.std(ddof=1)
    if sd <= 0:
        return 0.0, 0.0, 3.0
    z = (x - mu) / x.std(ddof=0)
    return float(mu / sd), float(np.mean(z**3)), float(np.mean(z**4))


def probabilistic_sharpe(sr: float, sr_star: float, n: int, skew: float, kurt: float) -> float:
    """P(true SR > sr_star) given an estimate ``sr`` from ``n`` observations (per-period units)."""
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if n < 2 or denom <= 0:
        return float("nan")
    return float(_N.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of ``n_trials`` per-period Sharpe ratios under zero skill."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))


def deflated_sharpe(excess: np.ndarray, trial_sharpes: np.ndarray) -> dict[str, float]:
    """Deflated Sharpe ratio of ``excess`` given per-period Sharpe ratios of all trials tried."""
    sr, skew, kurt = sharpe_moments(excess)
    trials = np.asarray(trial_sharpes, dtype=float)
    trials = trials[np.isfinite(trials)]
    sr0 = expected_max_sharpe(len(trials), float(np.var(trials, ddof=1)) if len(trials) > 1 else 0.0)
    n = int(np.isfinite(np.asarray(excess, dtype=float)).sum())
    return {
        "sr_per_period": sr,
        "sr0_per_period": sr0,
        "n_trials": len(trials),
        "psr_vs_zero": probabilistic_sharpe(sr, 0.0, n, skew, kurt),
        "dsr": probabilistic_sharpe(sr, sr0, n, skew, kurt),
        "skew": skew,
        "kurtosis": kurt,
    }


def stationary_bootstrap_indices(n: int, mean_block: float, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Index matrix (reps x n) for the Politis-Romano stationary bootstrap."""
    p = 1.0 / mean_block
    idx = np.empty((reps, n), dtype=int)
    idx[:, 0] = rng.integers(0, n, size=reps)
    restart = rng.random((reps, n)) < p
    fresh = rng.integers(0, n, size=(reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_sharpe_difference(
    a: pd.Series, b: pd.Series, reps: int = 2000, mean_block: float = 6.0, seed: int = 0
) -> dict[str, float]:
    """Paired stationary bootstrap of annualised Sharpe(a) - Sharpe(b) (monthly excess returns)."""
    df = pd.concat([a, b], axis=1).dropna()
    x = df.to_numpy()
    n = len(x)
    if n < 12:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_le_zero": float("nan")}
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, mean_block, reps, rng)
    sa, sb = x[idx, 0], x[idx, 1]

    def ann_sr(s: np.ndarray) -> np.ndarray:
        sd = s.std(axis=1, ddof=1)
        return np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1.0), 0.0) * math.sqrt(PERIODS_PER_YEAR)

    diffs = ann_sr(sa) - ann_sr(sb)
    point = sharpe(df.iloc[:, 0]) - sharpe(df.iloc[:, 1])
    return {
        "diff": float(point),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_le_zero": float(np.mean(diffs <= 0.0)),
    }


def regime_breakdown(monthly: dict[str, pd.Series], labels: pd.Series) -> pd.DataFrame:
    """Annualised mean monthly return of each series within each regime label."""
    rows = []
    for regime in labels.dropna().unique():
        months = labels.index[labels == regime]
        row = {"regime": regime, "months": len(months)}
        for name, series in monthly.items():
            r = series.reindex(months).dropna()
            row[name] = float(r.mean() * PERIODS_PER_YEAR) if len(r) else float("nan")
        rows.append(row)
    order = {"Tight": 0, "Neutral": 1, "Loose": 2}
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("regime", key=lambda s: s.map(order).fillna(9)).reset_index(drop=True)
    return out

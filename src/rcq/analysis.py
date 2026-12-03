"""Experiment runners: strategy suite, ablations, baselines, signal diagnostics,
sensitivity grid, placebo, cost stress, sub-period and regime analysis, and the
Monte Carlo positive/negative controls on synthetic worlds.

Every function takes a ``Prepared`` object so that the expensive point-in-time
panel is built once and shared by all variants.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestResult, run_backtest
from .config import config_hash, set_dotted, validate_config
from .costs import CostModel
from .data.loaders import DataBundle
from .metrics import (
    bootstrap_sharpe_difference,
    deflated_sharpe,
    monthly_returns,
    perf_stats,
    regime_breakdown,
    turnover_stats,
)
from .panel import Panel, build_panel
from .signals import aggregate_regime, composite
from .strategies import (
    Components,
    placebo_weight_fn,
    rcq_weight_fn,
    rebalance_dates,
    score_persistence,
    universe_weight_fn,
)

PRIMARY = "RCQ (primary)"
BENCHMARK = "Benchmark: cap-weighted universe"
IV_UNIVERSE = "Inverse-vol universe"
EW_UNIVERSE = "Equal-weight universe"

ONLY = {
    "cycle": {"cycle": 1.0, "quality": 0.0, "value": 0.0},
    "quality": {"cycle": 0.0, "quality": 1.0, "value": 0.0},
    "value": {"cycle": 0.0, "quality": 0.0, "value": 1.0},
}
NO_OVERLAY = {"portfolio.regime_overlay.enabled": False}

VARIANTS: dict[str, dict] = {
    PRIMARY: {},
    "RCQ without overlay": dict(NO_OVERLAY),
    "Cycle only": {"company_signal.pillar_weights": ONLY["cycle"], **NO_OVERLAY},
    "Tailwind only (no op. leverage)": {
        "company_signal.pillar_weights": ONLY["cycle"],
        "company_signal.cycle_use_operating_leverage": False,
        **NO_OVERLAY,
    },
    "Quality only": {"company_signal.pillar_weights": ONLY["quality"], **NO_OVERLAY},
    "Value only": {"company_signal.pillar_weights": ONLY["value"], **NO_OVERLAY},
}


@dataclass
class Prepared:
    bundle: DataBundle
    cfg: dict
    panel: Panel
    comps: Components
    benchmark: BacktestResult

    @property
    def rf(self) -> pd.Series:
        return self.panel.market.rf_daily


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    out = cfg
    for key, value in overrides.items():
        out = set_dotted(out, key, value)
    return validate_config(out)


def prepare(bundle: DataBundle, cfg: dict, extra_lookbacks: list[int] | None = None) -> Prepared:
    lookbacks = {int(cfg["commodity_signal"]["momentum_lookback_months"]), *(extra_lookbacks or [])}
    panel = build_panel(bundle, cfg, lookbacks=sorted(lookbacks))
    comps = Components(panel)
    bench_cfg = set_dotted(cfg, "portfolio.trade_band", 0.0)
    bench = run_backtest(
        panel.market,
        universe_weight_fn(comps, "cap"),
        rebalance_dates(panel, "monthly"),
        bundle.securities,
        bench_cfg,
        BENCHMARK,
        cost_model=None,
    )
    return Prepared(bundle=bundle, cfg=cfg, panel=panel, comps=comps, benchmark=bench)


def run_variant(prep: Prepared, cfg: dict, name: str, cost_multiplier: float | None = None) -> BacktestResult:
    dates = rebalance_dates(prep.panel, cfg["calendar"]["rebalance"])
    cm = CostModel.from_config(cfg, multiplier=cost_multiplier)
    res = run_backtest(prep.panel.market, rcq_weight_fn(prep.comps, cfg), dates, prep.bundle.securities, cfg, name, cm)
    res.meta["config_hash"] = config_hash(cfg)
    return res


def run_suite(prep: Prepared) -> dict[str, BacktestResult]:
    cfg = prep.cfg
    out: dict[str, BacktestResult] = {}
    for name, overrides in VARIANTS.items():
        out[name] = run_variant(prep, apply_overrides(cfg, overrides), name)
    dates = rebalance_dates(prep.panel, "monthly")
    cm = CostModel.from_config(cfg)
    for name, scheme in ((EW_UNIVERSE, "equal"), (IV_UNIVERSE, "inverse_vol")):
        out[name] = run_backtest(
            prep.panel.market,
            universe_weight_fn(prep.comps, scheme, cfg["portfolio"]["vol_floor"]),
            dates,
            prep.bundle.securities,
            cfg,
            name,
            cm,
        )
    out[BENCHMARK] = prep.benchmark
    return out


def rebalances_per_year(cfg: dict) -> int:
    return 12 if cfg["calendar"]["rebalance"] == "monthly" else 4


def summary_table(results: dict[str, BacktestResult], prep: Prepared) -> pd.DataFrame:
    rows = []
    bench = prep.benchmark.returns
    for name, res in results.items():
        st = perf_stats(res.returns, prep.rf, None if name == BENCHMARK else bench)
        tu = turnover_stats(res.trades, 12)
        rows.append({"strategy": name, **st, **tu})
    return pd.DataFrame(rows).set_index("strategy")


def excess_monthly(res: BacktestResult, rf: pd.Series) -> pd.Series:
    m = monthly_returns(res.returns)
    rfm = monthly_returns(rf.reindex(res.returns.index).fillna(0.0)).reindex(m.index).fillna(0.0)
    return m - rfm


def active_monthly(res: BacktestResult, benchmark: BacktestResult) -> pd.Series:
    m = monthly_returns(res.returns)
    b = monthly_returns(benchmark.returns).reindex(m.index)
    return (m - b).dropna()


def inference_table(
    results: dict[str, BacktestResult],
    prep: Prepared,
    trial_sharpes: np.ndarray,
    trial_irs: np.ndarray | None = None,
) -> pd.DataFrame:
    ev = prep.cfg["evaluation"]
    ex = {k: excess_monthly(v, prep.rf) for k, v in results.items()}
    rows = []
    for name in (PRIMARY, "RCQ without overlay", "Cycle only", "Quality only", "Value only"):
        if name not in ex:
            continue
        d = deflated_sharpe(ex[name].to_numpy(), trial_sharpes)
        da = deflated_sharpe(
            active_monthly(results[name], prep.benchmark).to_numpy(),
            trial_irs if trial_irs is not None else np.array([]),
        )
        vs_b = bootstrap_sharpe_difference(
            ex[name], ex[BENCHMARK], ev["bootstrap_reps"], ev["bootstrap_mean_block"], ev["seed"]
        )
        vs_iv = bootstrap_sharpe_difference(
            ex[name], ex[IV_UNIVERSE], ev["bootstrap_reps"], ev["bootstrap_mean_block"], ev["seed"] + 1
        )
        rows.append(
            {
                "strategy": name,
                "sharpe_annual": d["sr_per_period"] * math.sqrt(12),
                "psr_vs_zero": d["psr_vs_zero"],
                "dsr": d["dsr"],
                "ir_annual": da["sr_per_period"] * math.sqrt(12),
                "psr_active": da["psr_vs_zero"],
                "dsr_active": da["dsr"],
                "n_trials": d["n_trials"],
                "sr_diff_vs_benchmark": vs_b["diff"],
                "ci_low_vs_benchmark": vs_b["ci_low"],
                "ci_high_vs_benchmark": vs_b["ci_high"],
                "p_le_zero_vs_benchmark": vs_b["p_le_zero"],
                "sr_diff_vs_iv": vs_iv["diff"],
                "ci_low_vs_iv": vs_iv["ci_low"],
                "ci_high_vs_iv": vs_iv["ci_high"],
                "p_le_zero_vs_iv": vs_iv["p_le_zero"],
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def regime_labels(prep: Prepared) -> pd.Series:
    """Label each holding month by the aggregate commodity tailwind at the preceding signal date.

    Months are split ex post into terciles of the tailwind (attribution only: the labels are
    never used for trading, so the full-sample cut-offs do not leak into any decision).
    """
    agg = aggregate_regime(prep.comps.get(prep.cfg))
    lo, hi = agg.quantile([1.0 / 3.0, 2.0 / 3.0])
    label = pd.Series(
        np.where(agg > hi, "Tight", np.where(agg <= lo, "Loose", "Neutral")), index=agg.index, dtype=object
    )
    label[agg.isna()] = np.nan
    # signal at month-end m -> returns of month m+1
    nxt = (label.index + pd.offsets.MonthEnd(1)).normalize()
    return pd.Series(label.to_numpy(), index=nxt)


def regime_table(results: dict[str, BacktestResult], prep: Prepared, names: list[str]) -> pd.DataFrame:
    monthly = {n: monthly_returns(results[n].returns) for n in names if n in results}
    return regime_breakdown(monthly, regime_labels(prep))


def subperiod_table(results: dict[str, BacktestResult], prep: Prepared, names: list[str]) -> pd.DataFrame:
    frac = float(prep.cfg["evaluation"]["holdout_fraction"])
    idx = prep.benchmark.returns.index
    cut = idx[int(len(idx) * (1.0 - frac))]
    rows = []
    for label, sl in (("Development", slice(None, cut)), ("Hold-out", slice(cut, None))):
        bench = prep.benchmark.returns.loc[sl]
        for n in names:
            r = results[n].returns.loc[sl]
            st = perf_stats(r, prep.rf, None if n == BENCHMARK else bench)
            rows.append(
                {
                    "period": label,
                    "start": r.index[0].date(),
                    "end": r.index[-1].date(),
                    "strategy": n,
                    "cagr": st["cagr"],
                    "sharpe": st["sharpe"],
                    "max_drawdown": st["max_drawdown"],
                    "active_return": st.get("active_return", np.nan),
                    "information_ratio": st.get("information_ratio", np.nan),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- diagnostics
def newey_west_t(x: pd.Series, lags: int) -> float:
    v = x.dropna().to_numpy(dtype=float)
    n = len(v)
    if n < 3:
        return float("nan")
    e = v - v.mean()
    s = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * (e[lag:] @ e[:-lag]) / n
    return float(v.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


def forward_returns(prep: Prepared) -> pd.Series:
    """Return from each signal date's close to the next signal date's close (diagnostics only)."""
    adj = prep.panel.market.adj_close.ffill(limit=5)
    sd = prep.panel.signal_dates
    sampled = adj.loc[sd]
    fwd = sampled.shift(-1) / sampled - 1.0
    long = fwd.stack()
    long.index = long.index.set_names(["date", "ticker"])
    return long.rename("fwd")


def signal_diagnostics(prep: Prepared, lags: int = 12) -> pd.DataFrame:
    """Rank IC and top-minus-bottom quintile spread of each pillar (not an investable portfolio)."""
    c = prep.comps.get(prep.cfg).copy()
    c["composite"] = composite(c, prep.cfg["company_signal"]["pillar_weights"])
    df = c.join(forward_returns(prep), how="inner").dropna(subset=["fwd"])
    rows = []
    for col in ("cycle", "quality", "value", "composite"):
        ic = df.groupby(level="date").apply(lambda g, col=col: g[col].rank().corr(g["fwd"].rank()))

        def spread(g: pd.DataFrame, col: str = col) -> float:
            if len(g) < 10:
                return np.nan
            q = pd.qcut(g[col].rank(method="first"), 5, labels=False)
            return g["fwd"][q == 4].mean() - g["fwd"][q == 0].mean()

        sp = df.groupby(level="date").apply(spread)
        rows.append(
            {
                "signal": col,
                "mean_ic": float(ic.mean()),
                "ic_t_nw": newey_west_t(ic, lags),
                "ic_positive_share": float((ic > 0).mean()),
                "q5_q1_annual": float(sp.mean() * 12),
                "q5_q1_t_nw": newey_west_t(sp, lags),
                "dates": int(ic.notna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("signal")


# --------------------------------------------------------------------------- robustness
def run_sensitivity(prep: Prepared, grid: dict[str, list]) -> pd.DataFrame:
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        overrides = dict(zip(keys, values, strict=True))
        cfg = apply_overrides(prep.cfg, overrides)
        res = run_variant(prep, cfg, "trial")
        st = perf_stats(res.returns, prep.rf, prep.benchmark.returns)
        tu = turnover_stats(res.trades, rebalances_per_year(cfg))
        ex = excess_monthly(res, prep.rf)
        act = active_monthly(res, prep.benchmark)
        row = {k: (str(v) if isinstance(v, dict) else v) for k, v in overrides.items()}
        row.update(
            {
                "sharpe": st["sharpe"],
                "cagr": st["cagr"],
                "max_drawdown": st["max_drawdown"],
                "active_return": st["active_return"],
                "information_ratio": st["information_ratio"],
                "turnover": tu["turnover"],
                "cost_drag": tu["cost_drag"],
                "sr_per_period": float(ex.mean() / ex.std(ddof=1)) if ex.std(ddof=1) > 0 else 0.0,
                "ir_per_period": float(act.mean() / act.std(ddof=1)) if act.std(ddof=1) > 0 else 0.0,
                "is_primary": all(_same(v, _get(prep.cfg, k)) for k, v in overrides.items()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _get(cfg: dict, key: str):
    node = cfg
    for part in key.split("."):
        node = node[part]
    return node


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return all(abs(float(a[k]) - float(b.get(k, np.nan))) < 1e-9 for k in a)
    return a == b


def run_placebo(prep: Prepared, n_runs: int, seed: int) -> pd.DataFrame:
    """Random-score portfolios with the primary construction and a matched score persistence."""
    rows = []
    dates = rebalance_dates(prep.panel, prep.cfg["calendar"]["rebalance"])
    cm = CostModel.from_config(prep.cfg)
    rho = score_persistence(composite(prep.comps.get(prep.cfg), prep.cfg["company_signal"]["pillar_weights"]))
    for k in range(n_runs):
        res = run_backtest(
            prep.panel.market,
            placebo_weight_fn(prep.comps, prep.cfg, seed + k, persistence=rho),
            dates,
            prep.bundle.securities,
            prep.cfg,
            "placebo",
            cm,
        )
        st = perf_stats(res.returns, prep.rf, prep.benchmark.returns)
        tu = turnover_stats(res.trades, rebalances_per_year(prep.cfg))
        rows.append(
            {
                "run": k,
                "sharpe": st["sharpe"],
                "active_return": st["active_return"],
                "information_ratio": st["information_ratio"],
                "turnover": tu["turnover"],
                "persistence": rho,
            }
        )
    return pd.DataFrame(rows)


def cost_stress(prep: Prepared, multipliers: list[float]) -> pd.DataFrame:
    rows = []
    for mult in multipliers:
        res = run_variant(prep, prep.cfg, f"x{mult}", cost_multiplier=mult)
        st = perf_stats(res.returns, prep.rf, prep.benchmark.returns)
        tu = turnover_stats(res.trades, rebalances_per_year(prep.cfg))
        rows.append(
            {
                "cost_multiplier": mult,
                "cagr": st["cagr"],
                "sharpe": st["sharpe"],
                "active_return": st["active_return"],
                "information_ratio": st["information_ratio"],
                "cost_drag": tu["cost_drag"],
            }
        )
    return pd.DataFrame(rows)


def eligibility_funnel(prep: Prepared) -> pd.DataFrame:
    counts = prep.panel.exclusion_counts()
    mean = counts.mean().rename("avg_per_date")
    mean.index = mean.index.map(lambda x: "eligible" if x == "" else x)
    total = counts.sum(axis=1).mean()
    out = mean.to_frame()
    out["share"] = out["avg_per_date"] / total
    return out.sort_values("avg_per_date", ascending=False)


# --------------------------------------------------------------------------- Monte Carlo controls
def monte_carlo_controls(
    cfg: dict, seeds: list[int], worlds: tuple[str, ...] = ("planted", "null"), **spec_kwargs
) -> pd.DataFrame:
    """Repeat the core experiment on independent synthetic worlds (SYNTHETIC; pipeline validation only)."""
    from .data.synthetic import SyntheticSpec, generate

    rows = []
    for world in worlds:
        for seed in seeds:
            bundle = generate(SyntheticSpec(world=world, seed=seed, **spec_kwargs))
            prep = prepare(bundle, cfg)
            diag = signal_diagnostics(prep)
            rcq = run_variant(prep, cfg, PRIMARY)
            iv = run_backtest(
                prep.panel.market,
                universe_weight_fn(prep.comps, "inverse_vol", cfg["portfolio"]["vol_floor"]),
                rebalance_dates(prep.panel, "monthly"),
                bundle.securities,
                cfg,
                IV_UNIVERSE,
                CostModel.from_config(cfg),
            )
            st = perf_stats(rcq.returns, prep.rf, prep.benchmark.returns)
            st_iv = perf_stats(rcq.returns, prep.rf, iv.returns)
            row = {"world": world, "seed": seed}
            for sig in diag.index:
                row[f"ic_{sig}"] = diag.loc[sig, "mean_ic"]
                row[f"t_{sig}"] = diag.loc[sig, "ic_t_nw"]
            row.update(
                {
                    "rcq_sharpe": st["sharpe"],
                    "bench_sharpe": perf_stats(prep.benchmark.returns, prep.rf)["sharpe"],
                    "active_vs_benchmark": st["active_return"],
                    "ir_vs_benchmark": st["information_ratio"],
                    "active_vs_iv": st_iv["active_return"],
                    "ir_vs_iv": st_iv["information_ratio"],
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)

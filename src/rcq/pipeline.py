"""End-to-end research runs that write labelled tables, figures and LaTeX macros."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import analysis as A
from .config import config_hash, dump_config
from .data.loaders import DataBundle
from .data.validation import validate_bundle
from .reporting import (
    fig_distribution,
    fig_growth,
    fig_monte_carlo,
    fig_regime,
    fig_sensitivity,
    integer,
    macro_name,
    num,
    pct,
    save_figure,
    write_json,
    write_macros,
    write_table,
)
from .signals import aggregate_regime

SUMMARY_COLS = {
    "cagr": ("CAGR", pct),
    "ann_vol": ("Vol.", pct),
    "sharpe": ("Sharpe", num),
    "max_drawdown": ("Max DD", pct),
    "active_return": ("Active", pct),
    "tracking_error": ("TE", pct),
    "information_ratio": ("IR", num),
    "turnover": ("Turnover", pct),
    "cost_drag": ("Cost drag", pct),
    "avg_holdings": ("Names", integer),
}


def load_grid(path: str | Path | None) -> dict:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    return spec


def resolve_status(bundle: DataBundle, cfg: dict) -> str:
    """The more cautious of the manifest and config labels wins (SYNTHETIC > ILLUSTRATIVE > REAL)."""
    order = {"SYNTHETIC": 0, "ILLUSTRATIVE": 1, "REAL": 2}
    candidates = [cfg["meta"]["data_status"]]
    if bundle.data_status in order:
        candidates.append(bundle.data_status)
    return min(candidates, key=lambda s: order[s])


def research_run(
    bundle: DataBundle,
    cfg: dict,
    out_dir: str | Path,
    tag: str,
    grid: dict | None = None,
    placebo_runs: int | None = None,
    cost_multipliers: list[float] | None = None,
    log=print,
) -> dict:
    """Validate, backtest the suite, diagnose signals and run robustness checks for one dataset."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = resolve_status(bundle, cfg)
    t0 = time.time()
    report = validate_bundle(bundle, cfg)
    report.to_frame().to_csv(out / f"{tag}_validation.csv", index=False)
    report.raise_if_errors()
    grid = grid or {}
    sens_grid = grid.get("grid", {})
    lookbacks = sorted({int(v) for v in sens_grid.get("commodity_signal.momentum_lookback_months", [])})
    prep = A.prepare(bundle, cfg, extra_lookbacks=lookbacks)
    log(f"[{tag}] panel ready ({time.time() - t0:.0f}s)")
    results = A.run_suite(prep)
    summary = A.summary_table(results, prep)
    diag = A.signal_diagnostics(prep)
    log(f"[{tag}] suite + diagnostics ({time.time() - t0:.0f}s)")
    sens = A.run_sensitivity(prep, sens_grid) if sens_grid else pd.DataFrame()
    log(f"[{tag}] sensitivity: {len(sens)} trials ({time.time() - t0:.0f}s)")
    trial_sr = sens["sr_per_period"].to_numpy() if len(sens) else np.array([])
    trial_ir = sens["ir_per_period"].to_numpy() if len(sens) else np.array([])
    inference = A.inference_table(results, prep, trial_sr, trial_ir)
    names = [A.PRIMARY, A.IV_UNIVERSE, A.BENCHMARK]
    regimes = A.regime_table(results, prep, names)
    sub = A.subperiod_table(results, prep, names)
    n_placebo = int(placebo_runs if placebo_runs is not None else cfg["evaluation"]["placebo_runs"])
    placebo = A.run_placebo(prep, n_placebo, int(cfg["evaluation"]["seed"])) if n_placebo > 0 else pd.DataFrame()
    log(f"[{tag}] placebo: {len(placebo)} runs ({time.time() - t0:.0f}s)")
    stress = A.cost_stress(prep, cost_multipliers or grid.get("cost_stress", [1.0, 2.0, 3.0]))
    funnel = A.eligibility_funnel(prep)

    # ---------------- tables
    display = {A.BENCHMARK: "Benchmark (cap-weighted)"}
    rule_names = {
        "eligible": "Eligible",
        "stale_price": "Stale price",
        "short_history": "Short history",
        "low_price": "Low price",
        "small_cap": "Small capitalisation",
        "illiquid": "Illiquid",
        "zero_returns": "Too many zero returns",
        "no_fundamentals": "No published fundamentals",
        "old_fundamentals": "Stale fundamentals",
        "non_producer": "Not a producer",
        "negative_ebitda": "Negative EBITDA",
        "low_commodity_coverage": "Low commodity coverage",
        "jurisdiction_risk": "Jurisdiction risk",
    }
    caption_world = {
        "SYNTHETIC": "synthetic data",
        "ILLUSTRATIVE": "illustrative data",
        "REAL": "supplied historical data",
    }[status]
    tbl = summary[list(SUMMARY_COLS)].rename(index=display)
    write_table(
        tbl,
        out,
        f"{tag}_summary",
        caption=f"Performance summary ({tag}, {caption_world}). Net of modelled transaction costs except the benchmark.",
        label=f"tab:{tag}-summary",
        formats={k: v[1] for k, v in SUMMARY_COLS.items()},
        headers={k: v[0] for k, v in SUMMARY_COLS.items()},
        status=status,
        notes="Monthly statistics; maximum drawdown from daily NAV. Active return, TE and IR versus the cap-weighted universe. Turnover is annualised one-way.",
        index_header="Strategy",
    )
    write_table(
        diag.rename(index=str.capitalize),
        out,
        f"{tag}_diagnostics",
        caption=f"Signal diagnostics ({tag}): rank information coefficients and quintile spreads.",
        label=f"tab:{tag}-diagnostics",
        formats={
            "mean_ic": lambda x: num(x, 3),
            "ic_t_nw": num,
            "ic_positive_share": pct,
            "q5_q1_annual": pct,
            "q5_q1_t_nw": num,
            "dates": integer,
        },
        headers={
            "mean_ic": "Mean IC",
            "ic_t_nw": "$t_{NW}$",
            "ic_positive_share": "IC$>0$",
            "q5_q1_annual": "Q5$-$Q1 p.a.",
            "q5_q1_t_nw": "$t_{NW}$",
            "dates": "Dates",
        },
        status=status,
        notes="Spearman correlation of each score with the next month's return across eligible stocks; Newey-West t-statistics with 12 lags. Quintile spreads are equal-weighted, gross and not investable.",
        index_header="Signal",
    )
    inf = inference.copy()
    inf["vs_bench"] = [
        f"{num(r.sr_diff_vs_benchmark)} [{num(r.ci_low_vs_benchmark)}, {num(r.ci_high_vs_benchmark)}]"
        for r in inf.itertuples()
    ]
    inf["vs_iv"] = [f"{num(r.sr_diff_vs_iv)} [{num(r.ci_low_vs_iv)}, {num(r.ci_high_vs_iv)}]" for r in inf.itertuples()]
    inf_cols = {
        "sharpe_annual": ("Sharpe", num),
        "psr_vs_zero": ("PSR(0)", num),
        "dsr": ("DSR", num),
        "ir_annual": ("IR", num),
        "dsr_active": ("DSR active", num),
        "vs_bench": ("$\\Delta$SR vs bench. [95\\% CI]", None),
        "vs_iv": ("$\\Delta$SR vs IV [95\\% CI]", None),
    }
    write_table(
        inf[list(inf_cols)],
        out,
        f"{tag}_inference",
        caption=f"Statistical inference ({tag}): probabilistic and deflated Sharpe ratios and bootstrap confidence intervals.",
        label=f"tab:{tag}-inference",
        formats={k: v[1] for k, v in inf_cols.items() if v[1] is not None},
        headers={k: v[0] for k, v in inf_cols.items()},
        status=status,
        notes=f"PSR and DSR test the absolute Sharpe ratio; 'DSR active' tests the information ratio against the benchmark, the relevant test of skill. Both deflate for {len(trial_sr)} sensitivity trials. $\\Delta$SR: difference in annualised Sharpe ratios with a 95\\% interval from a paired stationary bootstrap of monthly excess returns ({cfg['evaluation']['bootstrap_reps']} draws, mean block {cfg['evaluation']['bootstrap_mean_block']} months). IV: inverse-volatility universe.",
        index_header="Strategy",
        resize=True,
    )
    reg = regimes.set_index("regime")
    reg.index.name = None
    write_table(
        reg,
        out,
        f"{tag}_regimes",
        caption=f"Annualised mean monthly return by commodity regime ({tag}).",
        label=f"tab:{tag}-regimes",
        formats={"months": integer, **{n: pct for n in names}},
        headers={"months": "Months", A.PRIMARY: "RCQ", A.IV_UNIVERSE: "IV universe", A.BENCHMARK: "Benchmark"},
        status=status,
        notes="Months are split ex post into terciles of the market-cap-weighted commodity tailwind of the eligible universe at the preceding signal date; the labels are used for attribution only, never for trading.",
        index_header="Regime",
    )
    sub_t = sub.copy()
    sub_t["label"] = (
        sub_t["period"]
        + ": "
        + sub_t["strategy"].replace({A.PRIMARY: "RCQ", A.IV_UNIVERSE: "IV universe", A.BENCHMARK: "Benchmark"})
    )
    sub_t = sub_t.set_index("label")[
        ["start", "end", "cagr", "sharpe", "max_drawdown", "active_return", "information_ratio"]
    ]
    write_table(
        sub_t,
        out,
        f"{tag}_subperiods",
        caption=f"Development versus hold-out sub-periods ({tag}).",
        label=f"tab:{tag}-subperiods",
        formats={"cagr": pct, "sharpe": num, "max_drawdown": pct, "active_return": pct, "information_ratio": num},
        headers={
            "start": "Start",
            "end": "End",
            "cagr": "CAGR",
            "sharpe": "Sharpe",
            "max_drawdown": "Max DD",
            "active_return": "Active",
            "information_ratio": "IR",
        },
        status=status,
        notes="Parameters were fixed before either period was examined; the split checks stability, not out-of-sample tuning.",
        index_header="Period and strategy",
    )
    write_table(
        stress.set_index("cost_multiplier"),
        out,
        f"{tag}_cost_stress",
        caption=f"Transaction-cost stress test for the primary specification ({tag}).",
        label=f"tab:{tag}-costs",
        formats={"cagr": pct, "sharpe": num, "active_return": pct, "information_ratio": num, "cost_drag": pct},
        headers={
            "cagr": "CAGR",
            "sharpe": "Sharpe",
            "active_return": "Active",
            "information_ratio": "IR",
            "cost_drag": "Cost drag",
        },
        status=status,
        index_header="Cost multiplier",
    )
    write_table(
        funnel.rename(index=lambda r: rule_names.get(r, r)),
        out,
        f"{tag}_funnel",
        caption=f"Universe eligibility funnel ({tag}): average securities per signal date by first failed rule.",
        label=f"tab:{tag}-funnel",
        formats={"avg_per_date": lambda x: num(x, 1), "share": pct},
        headers={"avg_per_date": "Avg. per date", "share": "Share"},
        status=status,
        index_header="Rule",
    )
    if len(sens):
        sens.to_csv(out / "tables" / f"{tag}_sensitivity.csv", index=False)
        q = sens[["sharpe", "information_ratio", "active_return", "turnover"]].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
        prim = sens[sens["is_primary"]]
        q["primary"] = (
            prim[["sharpe", "information_ratio", "active_return", "turnover"]].iloc[0] if len(prim) else np.nan
        )
        q["primary_rank"] = [
            float((sens[c] <= prim[c].iloc[0]).mean()) if len(prim) else np.nan
            for c in ["sharpe", "information_ratio", "active_return", "turnover"]
        ]
        q.index = ["Sharpe", "IR vs benchmark", "Active return", "Turnover"]
        fmt_by_row = {"Sharpe": num, "IR vs benchmark": num, "Active return": pct, "Turnover": pct}
        qt = q.copy().astype(object)
        for r in qt.index:
            for c in qt.columns:
                qt.loc[r, c] = pct(q.loc[r, c]) if c == "primary_rank" else fmt_by_row[r](q.loc[r, c])
        qt.columns = ["P5", "P25", "Median", "P75", "P95", "Primary", "Primary pct."]
        write_table(
            qt,
            out,
            f"{tag}_sensitivity_summary",
            caption=f"Distribution of results across {len(sens)} pre-specified sensitivity trials ({tag}).",
            label=f"tab:{tag}-sensitivity",
            status=status,
            notes="Grid: pillar weights x entry quantile x momentum look-back x overlay on/off x rebalance frequency x weighting scheme. 'Primary pct.' is the share of trials at or below the primary specification.",
            index_header="Statistic",
            escape=False,
        )

    # ---------------- figures
    show = {k: results[k].returns for k in (A.PRIMARY, A.IV_UNIVERSE, A.EW_UNIVERSE, A.BENCHMARK)}
    save_figure(fig_growth(show, f"Cumulative growth and drawdowns ({tag})", status), out, f"{tag}_growth")
    abl = {
        k: results[k].returns
        for k in ("Cycle only", "Tailwind only (no op. leverage)", "Quality only", "Value only", A.BENCHMARK)
    }
    save_figure(fig_growth(abl, f"Single-pillar ablations ({tag})", status), out, f"{tag}_ablations")
    agg = aggregate_regime(prep.comps.get(cfg))
    save_figure(
        fig_regime(
            agg,
            abs(cfg["portfolio"]["regime_overlay"]["threshold"]),
            status,
            f"Aggregate commodity regime of the eligible universe ({tag})",
        ),
        out,
        f"{tag}_regime",
    )
    if len(sens):
        save_figure(
            fig_sensitivity(sens, status, f"Sharpe ratios across {len(sens)} sensitivity trials ({tag})"),
            out,
            f"{tag}_sensitivity",
        )
    if len(placebo):
        prim_sr = summary.loc[A.PRIMARY, "sharpe"]
        save_figure(
            fig_distribution(
                placebo["sharpe"],
                prim_sr,
                "RCQ primary",
                "Sharpe ratio of random-score portfolios",
                f"Placebo test ({len(placebo)} runs, {tag})",
                status,
            ),
            out,
            f"{tag}_placebo",
        )

    # ---------------- macros + json
    prefix = macro_name("rcq", tag)
    m: dict[str, str] = {}
    for strat, key in ((A.PRIMARY, "Rcq"), (A.IV_UNIVERSE, "Iv"), (A.EW_UNIVERSE, "Ew"), (A.BENCHMARK, "Bench")):
        row = summary.loc[strat]
        m[f"{prefix}{key}Cagr"] = pct(row["cagr"])
        m[f"{prefix}{key}Sharpe"] = num(row["sharpe"])
        m[f"{prefix}{key}MaxDD"] = pct(row["max_drawdown"])
        m[f"{prefix}{key}Vol"] = pct(row["ann_vol"])
        if strat != A.BENCHMARK:
            m[f"{prefix}{key}Active"] = pct(row["active_return"])
            m[f"{prefix}{key}IR"] = num(row["information_ratio"])
            m[f"{prefix}{key}Turnover"] = pct(row["turnover"])
            m[f"{prefix}{key}CostDrag"] = pct(row["cost_drag"], 2)
    for sig in diag.index:
        m[f"{prefix}{macro_name(sig)}IC"] = num(diag.loc[sig, "mean_ic"], 3)
        m[f"{prefix}{macro_name(sig)}ICt"] = num(diag.loc[sig, "ic_t_nw"])
    if A.PRIMARY in inference.index:
        m[f"{prefix}Dsr"] = num(inference.loc[A.PRIMARY, "dsr"])
        m[f"{prefix}DsrActive"] = num(inference.loc[A.PRIMARY, "dsr_active"])
        m[f"{prefix}PsrActive"] = num(inference.loc[A.PRIMARY, "psr_active"])
        m[f"{prefix}DiffIv"] = num(inference.loc[A.PRIMARY, "sr_diff_vs_iv"])
        m[f"{prefix}DiffBench"] = num(inference.loc[A.PRIMARY, "sr_diff_vs_benchmark"])
        m[f"{prefix}CycleDiffIv"] = num(inference.loc["Cycle only", "sr_diff_vs_iv"])
        m[f"{prefix}CycleDiffIvLow"] = num(inference.loc["Cycle only", "ci_low_vs_iv"])
        m[f"{prefix}CycleDiffIvHigh"] = num(inference.loc["Cycle only", "ci_high_vs_iv"])
        m[f"{prefix}Psr"] = num(inference.loc[A.PRIMARY, "psr_vs_zero"])
        m[f"{prefix}DiffBenchLow"] = num(inference.loc[A.PRIMARY, "ci_low_vs_benchmark"])
        m[f"{prefix}DiffBenchHigh"] = num(inference.loc[A.PRIMARY, "ci_high_vs_benchmark"])
        m[f"{prefix}DiffIvLow"] = num(inference.loc[A.PRIMARY, "ci_low_vs_iv"])
        m[f"{prefix}DiffIvHigh"] = num(inference.loc[A.PRIMARY, "ci_high_vs_iv"])
    if len(sens):
        m[f"{prefix}Trials"] = str(len(sens))
        m[f"{prefix}SensMedianSharpe"] = num(sens["sharpe"].median())
        prim = sens[sens["is_primary"]]
        if len(prim):
            m[f"{prefix}PrimaryPctile"] = pct(float((sens["sharpe"] <= prim["sharpe"].iloc[0]).mean()), 0)
    if len(placebo):
        prim_sr = summary.loc[A.PRIMARY, "sharpe"]
        m[f"{prefix}PlaceboRuns"] = str(len(placebo))
        m[f"{prefix}PlaceboPctile"] = pct(float((placebo["sharpe"] <= prim_sr).mean()), 0)
        m[f"{prefix}PlaceboMedian"] = num(placebo["sharpe"].median())
        m[f"{prefix}PlaceboRho"] = num(placebo["persistence"].iloc[0])
        m[f"{prefix}PlaceboTurnover"] = pct(placebo["turnover"].median())
    m[f"{prefix}Months"] = str(int(summary.loc[A.PRIMARY, "months"]))
    m[f"{prefix}Start"] = str(prep.benchmark.returns.index[0].strftime("%B %Y"))
    m[f"{prefix}End"] = str(prep.benchmark.returns.index[-1].strftime("%B %Y"))
    m[f"{prefix}AvgEligible"] = num(prep.panel.eligible().groupby(level="date").size().mean(), 1)
    m[f"{prefix}Securities"] = str(len(bundle.securities))
    m[f"{prefix}Delisted"] = str(int(bundle.securities["delisting_date"].notna().sum()))
    write_macros(m, out / f"{tag}_macros.tex")
    dump_config(cfg, out / f"{tag}_config_used.yaml")
    write_json(
        {
            "tag": tag,
            "data_status": status,
            "config_hash": config_hash(cfg),
            "manifest": {k: v for k, v in bundle.manifest.items() if k != "truth"},
            "summary": summary.to_dict(orient="index"),
            "diagnostics": diag.to_dict(orient="index"),
            "inference": inference.to_dict(orient="index"),
            "runtime_seconds": round(time.time() - t0, 1),
        },
        out / f"{tag}_results.json",
    )
    log(f"[{tag}] done ({time.time() - t0:.0f}s)")
    return {
        "summary": summary,
        "diagnostics": diag,
        "inference": inference,
        "sensitivity": sens,
        "placebo": placebo,
        "macros": m,
    }


def monte_carlo_run(cfg: dict, out_dir: str | Path, seeds: list[int], log=print) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mc = A.monte_carlo_controls(cfg, seeds)
    log(f"[monte-carlo] {len(mc)} worlds ({time.time() - t0:.0f}s)")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    # "null" is read as missing by pandas' CSV reader, so the file uses explicit labels
    mc.assign(world=mc["world"] + "_world").to_csv(out / "tables" / "monte_carlo.csv", index=False)
    agg = mc.groupby("world")[
        ["ic_cycle", "ic_quality", "ic_value", "ic_composite", "active_vs_benchmark", "active_vs_iv", "ir_vs_iv"]
    ]
    mean, sd = agg.mean(), agg.std(ddof=1)
    share_pos = mc.groupby("world")[["active_vs_iv"]].apply(lambda g: (g["active_vs_iv"] > 0).mean())
    reject = {
        sig: mc.groupby("world")[[f"t_{sig}"]].apply(lambda g, s=sig: (g[f"t_{s}"] > 1.96).mean())
        for sig in ("cycle", "quality", "value", "composite")
    }
    tbl = pd.DataFrame(index=["planted", "null"])
    labels = {
        "ic_cycle": "Cycle IC",
        "ic_quality": "Quality IC",
        "ic_value": "Value IC",
        "ic_composite": "Composite IC",
        "active_vs_benchmark": "Active vs benchmark",
        "active_vs_iv": "Active vs IV universe",
        "ir_vs_iv": "IR vs IV universe",
    }
    for col, lab in labels.items():
        f = pct if col.startswith("active") else (lambda x: num(x, 3)) if col.startswith("ic") else num
        tbl[lab] = [f"{f(mean.loc[w, col])} ({f(sd.loc[w, col])})" for w in tbl.index]
    tbl["Share active vs IV $>0$"] = [pct(share_pos.loc[w]) for w in tbl.index]
    for sig in ("cycle", "quality", "value", "composite"):
        tbl[f"Share with {sig} $t_{{NW}}>1.96$"] = [pct(reject[sig].loc[w]) for w in tbl.index]
    tbl = tbl.T
    tbl.columns = ["Planted world", "Null world"]
    write_table(
        tbl,
        out,
        "monte_carlo_summary",
        caption=f"Monte Carlo controls: mean (standard deviation) across {len(seeds)} independent synthetic worlds per control.",
        label="tab:monte-carlo",
        status="SYNTHETIC",
        notes="Planted world: commodity drift and a capital-discipline premium are built into the generator. Null world: identical random draws with both links switched off. Every statistic is computed by the same pipeline used for real data. The last rows give the share of worlds whose Newey-West $t$-statistic for the mean IC exceeds 1.96; in the null world this is the empirical false-positive rate.",
        index_header="Statistic",
        resize=False,
        escape=False,
    )
    save_figure(fig_monte_carlo(mc, "SYNTHETIC"), out, "monte_carlo")
    m = {}
    for w in ("planted", "null"):
        key = macro_name("rcq mc", w)
        m[f"{key}CycleIC"] = num(mean.loc[w, "ic_cycle"], 3)
        m[f"{key}QualityIC"] = num(mean.loc[w, "ic_quality"], 3)
        m[f"{key}ValueIC"] = num(mean.loc[w, "ic_value"], 3)
        m[f"{key}CompositeIC"] = num(mean.loc[w, "ic_composite"], 3)
        m[f"{key}ActiveIv"] = pct(mean.loc[w, "active_vs_iv"])
        m[f"{key}ActiveBench"] = pct(mean.loc[w, "active_vs_benchmark"])
        m[f"{key}SharePos"] = pct(share_pos.loc[w], 0)
        for sig in ("cycle", "quality", "value", "composite"):
            m[f"{key}{sig.capitalize()}Reject"] = pct(reject[sig].loc[w], 0)
    m["rcqMcSeeds"] = str(len(seeds))
    m["RcqMcActiveIvGap"] = pct(mean.loc["planted", "active_vs_iv"] - mean.loc["null", "active_vs_iv"])
    write_macros(m, out / "monte_carlo_macros.tex")
    return mc

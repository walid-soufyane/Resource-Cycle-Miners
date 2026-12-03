# Resource-Cycle Miners (RCQ)

[![tests](https://github.com/walid-soufyane/resource-cycle-miners/actions/workflows/tests.yml/badge.svg)](https://github.com/walid-soufyane/resource-cycle-miners/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

**A point-in-time research framework and backtester for a systematic mining-equity strategy. It combines commodity-market conditions with each producer's cost position, capital discipline and valuation.**

The project has two parts: a tested Python package (`rcq`) and a research thesis ([`thesis/thesis.pdf`](thesis/thesis.pdf)) that explains the strategy, the evidence behind each design choice and the validation results.

> **Read this first: data status.**
> **No result in this repository comes from real market data.** All numbers in the thesis come from **synthetic** markets made by the included generator. They show that the pipeline detects planted effects and does not invent absent ones. They are **not investment evidence**. Results on real data are **not yet available**: they need licensed, point-in-time data (see [`data/README.md`](data/README.md)).
>
> **Not investment advice.** This is research software. It makes no forecast, recommends no security and promises no return. Past or simulated performance does not guarantee future results.

---

## Research question

Can commodity-market conditions predict mining-equity returns after costs, without look-ahead or survivorship bias? The conditions are time-series momentum and futures-curve carry, passed through to each miner via its revenue mix and operating leverage. The test combines them with company quality and valuation, and asks whether the result beats a cap-weighted mining universe on a risk-adjusted basis.

## The strategy in one paragraph

Each month-end, RCQ scores every eligible producer on three equally weighted pillars:

- **Cycle.** A commodity *tailwind* (momentum and carry of the miner's commodities, weighted by revenue) multiplied by its operating leverage `1/margin`. In tight markets this favours high-cost producers of the strongest commodities. In loose markets the sign flips and it favours low-cost producers.
- **Quality.** Cost margin, low asset growth, low net share issuance and low net debt/EBITDA.
- **Value.** Book-to-market and EBITDA/EV.

The strategy buys the top 40% of names and keeps them while they stay in the top 50%. It weights them by inverse volatility and caps each name, commodity, country, high-risk jurisdiction and liquidity bucket. A commodity-regime overlay trims equity exposure to as low as 50% when the universe's commodity tailwind is very negative. Trades happen one day after the signal, net of spread and market-impact costs.

| Signal | Status | Why |
|---|---|---|
| Commodity time-series momentum | Retained | Public monthly prices, well documented |
| Futures carry (term structure) | Retained if data | Needs dated futures curves (usually licensed) |
| Exchange inventories | Optional (weight 0) | Histories often licensed and partial |
| Operating leverage (EBITDA or AISC margin) | Retained | Standard statements; AISC used where reported |
| Asset growth, net issuance, net debt/EBITDA | Retained | Standard statements, strong prior evidence |
| Book-to-market, EBITDA/EV | Retained | Standard statements plus market cap |
| Reserve life / replacement | Optional (weight 0) | Annual, hand-collected, depends on price assumptions |
| Country risk | Risk control only | Public indices exist but are revised; risk may be priced |
| Cost-curve percentile, analyst NAV, permitting timelines | Excluded | Proprietary or not dated |

## What the synthetic validation shows (illustrative only)

The thesis runs the full pipeline on two synthetic worlds that share every random draw:

- In a **planted** world, commodity tightness and capital discipline really do predict returns.
- In a **null** world they do not.

| SYNTHETIC result (seed 7) | Planted world | Null world |
|---|---|---|
| Composite rank IC (Newey-West *t*) | 0.049 (4.42) | 0.010 (1.04) |
| Sharpe: RCQ / inverse-vol universe / cap-weighted benchmark | 0.31 / 0.26 / 0.47 | 0.63 / 0.67 / 0.62 |
| Sharpe difference RCQ − inverse-vol universe [95% bootstrap CI] | 0.04 [−0.08, 0.16] | −0.04 [−0.15, 0.07] |
| Mean composite IC across 10 worlds per control | 0.030 | 0.004 |
| RCQ net return vs inverse-vol universe, mean of 10 worlds | −0.1% a year | −1.7% a year |

In short, the scores carry information when it exists and none when it does not. But a genuine, weak signal can be largely absorbed by trading costs, long-only constraints and the choice of benchmark. In the planted world the cap-weighted benchmark beats every risk-weighted portfolio. Section 10 of the thesis has every table and caveat. These numbers describe the software, not real markets.

## Quick start

Requires Python 3.10 or newer. On macOS and Linux:

```bash
git clone https://github.com/walid-soufyane/resource-cycle-miners.git
cd resource-cycle-miners
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
rcq synth --world planted --out data/synthetic/planted
rcq validate --data data/synthetic/planted
rcq research --data data/synthetic/planted --tag planted --out results/planted
```

On Windows, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\activate`. The `pip`, `pytest` and `rcq` commands exist only while the virtual environment is active, so run `source .venv/bin/activate` again in every new terminal. The code blocks contain no inline comments, because zsh (the default macOS shell) does not treat a pasted `#` as a comment.

`pytest` runs 64 tests in about 20 seconds. `rcq synth` writes SYNTHETIC data. `rcq research` takes about five minutes because it runs the full sensitivity grid and the placebo test. It writes CSV and LaTeX tables, PDF/PNG figures, LaTeX macros and a JSON summary to `results/planted/`. Every output is stamped with its data status.

To regenerate everything used by the thesis (two synthetic worlds, a 192-trial sensitivity grid, 100 placebo runs per world and 20 Monte Carlo worlds; roughly 15-25 minutes on a laptop), run:

```bash
python scripts/generate_results.py
```

## Using your own data

1. Export licensed, point-in-time data into the CSV schema in [`data/README.md`](data/README.md). The data must include delisted securities, report dates and as-first-reported fundamentals.
2. Validate it: `rcq validate --data data/real`.
3. Run the research pipeline and label the results honestly:

```bash
python scripts/generate_results.py --data data/real --status REAL --tag real --out thesis/generated_real
```

Use `REAL` only for complete point-in-time data. Use `ILLUSTRATIVE` for anything weaker, such as survivor-only samples or revised country indices. A synthetic manifest always wins over a config that claims `REAL`. Keep licensed data out of git: `data/` is ignored except for its README.

## Building the thesis PDF

```bash
cd thesis
latexmk -pdf thesis.tex
```

The thesis reads every number from `thesis/generated/macros.tex`, every table from `thesis/generated/tables/` and every figure from `thesis/generated/figures/`. Text and code therefore cannot drift apart. The PDF has metadata, bookmarks, a table of contents and selectable text. It is not a fully tagged PDF/UA document.

## Project structure

```
resource-cycle-miners/
├── configs/
│   ├── default.yaml           # primary specification (fixed before any backtest)
│   └── sensitivity.yaml       # 192-trial robustness grid + cost stress
├── data/README.md             # schema, point-in-time rules, sources, licensing
├── scripts/generate_results.py
├── src/rcq/
│   ├── config.py              # defaults, YAML loading, validation, hashing
│   ├── data/                  # schema, loaders, validation, synthetic generator
│   ├── pit.py                 # availability dates, as-of snapshots, truncation
│   ├── features/              # commodity, fundamentals, market statistics
│   ├── panel.py               # point-in-time panel + eligibility funnel
│   ├── signals.py             # Cycle / Quality / Value pillars, composite
│   ├── portfolio.py           # selection buffer, weights, caps, overlay
│   ├── costs.py               # spread + power-law impact cost model
│   ├── backtest.py            # daily engine: execution lag, delistings, costs
│   ├── strategies.py          # RCQ, ablations, baselines, placebo
│   ├── metrics.py             # performance, PSR/DSR, bootstrap, regimes
│   ├── analysis.py            # experiments: suite, diagnostics, robustness, controls
│   ├── reporting.py           # labelled tables, figures, macros
│   ├── pipeline.py            # end-to-end research runs
│   └── cli.py                 # `rcq` command
├── tests/                     # unit, look-ahead and end-to-end tests
└── thesis/                    # LaTeX source, bibliography, generated outputs, PDF
```

## Research-integrity safeguards

- **Point-in-time data.** A record is used only once its report or publication date has passed. Conservative default lags apply when dates are missing. Year-on-year changes wait for both reports.
- **Look-ahead tests.** If the data are truncated or perturbed after a date, every earlier feature and score must stay identical (`tests/test_lookahead.py`).
- **Survivorship and delistings.** Delisted firms stay in the universe history. Their positions close at the actual delisting return, or at a conservative default by reason (−55% for performance-related delistings).
- **Execution realism.** Trades fill one day after the signal. The model includes spread and impact costs, liquidity caps tied to an assumed fund size, a no-trade band and cost stress tests.
- **Multiple testing.** Every sensitivity trial is reported. The deflated Sharpe ratio accounts for all 192 trials, and an active-return version tests skill against the benchmark.
- **Controls.** A placebo with matched persistence, planted and null synthetic worlds, and ten more worlds per control give an empirical false-positive rate.
- **Honest labels.** Every table, figure and JSON file is stamped with `SYNTHETIC`, `ILLUSTRATIVE` or `REAL`.

## Limitations

- No real-data results yet. Real tests need licensed, point-in-time data that include delisted miners.
- Short samples relative to commodity super-cycles, plus persistent signals, make statistical inference fragile.
- EBITDA margin is only a rough proxy for unit-cost position. Hedging, streaming and by-products are not modelled.
- Cost and capacity assumptions are rough for small mining stocks.
- Country-risk indices are revised and lag events. Environmental and social risks are not modelled.

## Responsible use

Use this project to study and test ideas, not to make investment decisions. Do not present synthetic or illustrative results as evidence of performance. Respect data licences, and do not commit or redistribute licensed data.

## License and citation

MIT License (see [LICENSE](LICENSE)). If you use the framework, please cite the thesis:

> Soufyane, W. (2026). *Cycle, Cost and Capital Discipline: A Point-in-Time Resource-Cycle Quality Framework for Mining Equities.* Research thesis with reproducible software. https://github.com/walid-soufyane/resource-cycle-miners

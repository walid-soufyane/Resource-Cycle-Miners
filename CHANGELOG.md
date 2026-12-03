# Changelog

## 0.1.0 - 2026-12-03

First public version.

- Point-in-time data layer: vendor-neutral CSV schema, validation report, reporting-lag handling and truncation helpers.
- Synthetic generator with planted (positive control) and null (negative control) worlds sharing all random draws.
- Commodity regime signals (time-series momentum, futures carry, optional inventories) and company pillars (Cycle x operating leverage, Quality, Value).
- Universe eligibility funnel, selection with entry/exit buffer, inverse-volatility weights, name/commodity/country/high-risk/liquidity caps, regime exposure overlay and a no-trade band.
- Daily backtest engine with execution lag, delisting returns, risk-free cash and a spread-plus-power-law impact cost model.
- Evaluation: performance statistics, rank-IC diagnostics, probabilistic and deflated Sharpe ratios, stationary-bootstrap intervals, regime and sub-period tables, 192-trial sensitivity grid, placebo test, cost stress and Monte Carlo controls.
- Thesis (LaTeX source and PDF) built from generated tables, figures and macros.

### Changes made after the first synthetic runs (evaluation only; the primary strategy specification was not changed)

- Market-capitalisation weighting added to the sensitivity grid (now 192 trials), because the weighting scheme drove results against the cap-weighted benchmark.
- Placebo scores made persistent (AR(1) matched to the real score). Independent random scores traded so much that costs alone made any strategy look good.
- Deflated Sharpe ratio added for active returns. The absolute version is "significant" whenever the market rises, so it says nothing about skill.
- Regime attribution switched from fixed thresholds to ex-post terciles. The thresholds left too few months in some regimes.
- Monte Carlo controls now report the share of worlds with Newey-West t > 1.96 (an empirical false-positive rate).

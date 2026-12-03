"""Configuration: explicit defaults, YAML overrides and validation.

Every number that changes a result lives here (or in a YAML file that overrides
these defaults), so that a reader can see each assumption in one place. Configs
are plain nested dictionaries; dotted keys such as ``"portfolio.entry_quantile"``
address nested values in sensitivity grids.
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import yaml

DATA_STATUSES = ("REAL", "SYNTHETIC", "ILLUSTRATIVE")

DEFAULTS: dict[str, Any] = {
    "meta": {
        "name": "rcq-primary",
        # Stamped on every table, figure and JSON output. Use REAL only for
        # licensed, point-in-time market data you are entitled to use.
        "data_status": "SYNTHETIC",
        "description": "Primary specification, fixed before any backtest was run.",
    },
    "data": {"dir": "data/synthetic/planted", "base_currency": "USD"},
    "calendar": {
        "start": "2007-01-31",  # first signal date considered
        "end": None,  # None = last date in the data
        "rebalance": "monthly",  # monthly | quarterly
        "execution_lag_days": 1,  # trade at the close N trading days after the signal date
    },
    "lags": {
        # Applied only when a record has no explicit report/publication date.
        "quarterly_report_days": 60,
        "annual_report_days": 120,
        "revenue_mix_days": 120,
        "country_exposure_days": 120,
        "country_risk_days": 365,  # counted from 31 December of the reference year
        "max_fundamental_age_days": 550,
    },
    "universe": {
        "commodities": ["copper", "gold", "silver", "zinc", "nickel", "aluminium"],
        "min_commodity_coverage": 0.5,
        "min_price": 1.0,
        "min_market_cap": 3.0e8,
        "min_adv": 2.0e6,
        "adv_window": 63,
        "min_history_days": 252,
        "max_stale_days": 5,
        "zero_return_window": 63,
        "max_zero_return_frac": 0.5,
        "require_positive_ebitda": True,
        "exclude_jurisdiction_risk_above": 1.5,
        "missing_jurisdiction_risk": "high",  # high | ignore
    },
    "commodity_signal": {
        "momentum_lookback_months": 12,
        "momentum_skip_months": 0,
        "vol_window_months": 36,
        "min_vol_months": 24,
        "clip": 2.0,
        "weights": {"momentum": 0.5, "carry": 0.5, "inventory": 0.0},
        "inventory_window_months": 60,
        "max_sample_gap_days": 10,
    },
    "company_signal": {
        "margin_floor": 0.05,
        "max_operating_leverage": 20.0,
        "winsor_pct": 0.05,
        "pillar_weights": {"cycle": 1.0 / 3.0, "quality": 1.0 / 3.0, "value": 1.0 / 3.0},
        "cycle_use_operating_leverage": True,
        "quality_components": {
            "cost_margin": 1.0,
            "asset_growth": 1.0,
            "net_issuance": 1.0,
            "net_debt_to_ebitda": 1.0,
            "reserve_life": 0.0,  # optional: needs point-in-time reserve statements
        },
        "value_components": {"book_to_market": 1.0, "ebitda_to_ev": 1.0},
    },
    "portfolio": {
        "entry_quantile": 0.40,
        "exit_quantile": 0.50,
        "min_holdings": 10,
        "max_holdings": 25,
        "weighting": "inverse_vol",  # inverse_vol | equal | score | market_cap
        "vol_window": 126,
        "vol_floor": 0.10,
        "max_name_weight": 0.10,
        "trade_band": 0.005,  # skip re-weighting trades smaller than this (names already held)
        "group_caps": {"primary_commodity": 0.40, "country": 0.40},
        "high_risk_threshold": 0.5,
        "max_high_risk_weight": 0.20,
        "liquidity": {"aum": 5.0e7, "max_participation": 0.10, "max_days_to_trade": 5},
        "regime_overlay": {"enabled": True, "threshold": -0.25, "min_exposure": 0.5},
    },
    "costs": {
        "commission_bps": 2.0,
        "half_spread_bps": {"large": 5.0, "mid": 10.0, "small": 25.0},
        "size_breakpoints": {"large": 1.0e10, "mid": 2.0e9},
        "impact_coefficient": 0.5,
        "impact_exponent": 0.5,
        "multiplier": 1.0,
    },
    "delisting": {
        "performance_return_if_missing": -0.55,
        "merger_return_if_missing": 0.0,
        "other_return_if_missing": -0.30,
    },
    "evaluation": {
        "holdout_fraction": 0.5,
        "bootstrap_reps": 2000,
        "bootstrap_mean_block": 6,
        "placebo_runs": 100,
        "seed": 20261203,
        "initial_capital": 1.0e8,
    },
}


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` recursively updated with ``override``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get_dotted(cfg: dict[str, Any], key: str) -> Any:
    node: Any = cfg
    for part in key.split("."):
        node = node[part]
    return node


def set_dotted(cfg: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    """Return a copy of ``cfg`` with the dotted ``key`` set to ``value``."""
    out = copy.deepcopy(cfg)
    node = out
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load defaults, then a YAML file, then explicit overrides; validate the result."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown top-level config sections: {sorted(unknown)}")
        cfg = deep_update(cfg, user)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return validate_config(cfg)


def _coerce_numbers(cfg: dict[str, Any], defaults: dict[str, Any], path: str = "") -> None:
    """Convert numeric strings (e.g. YAML 1.1 reads ``5.0e7`` as text) to floats; reject other text."""
    for key, default in defaults.items():
        if key not in cfg:
            continue
        value = cfg[key]
        if isinstance(default, dict) and isinstance(value, dict):
            _coerce_numbers(value, default, f"{path}{key}.")
        elif isinstance(default, (int, float)) and not isinstance(default, bool) and isinstance(value, str):
            try:
                cfg[key] = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}{key} must be numeric, got {value!r}") from exc


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check internal consistency. Returns the (possibly normalised) config."""
    _coerce_numbers(cfg, DEFAULTS)
    status = cfg["meta"]["data_status"]
    if status not in DATA_STATUSES:
        raise ValueError(f"meta.data_status must be one of {DATA_STATUSES}, got {status!r}")
    if cfg["calendar"]["rebalance"] not in ("monthly", "quarterly"):
        raise ValueError("calendar.rebalance must be 'monthly' or 'quarterly'")
    lag = int(cfg["calendar"]["execution_lag_days"])
    if lag < 0:
        raise ValueError("calendar.execution_lag_days must be >= 0")
    if lag == 0:
        warnings.warn(
            "execution_lag_days=0 assumes trading at the same close used to compute signals.",
            stacklevel=2,
        )
    pw = cfg["company_signal"]["pillar_weights"]
    if any(v < 0 for v in pw.values()) or sum(pw.values()) <= 0:
        raise ValueError("company_signal.pillar_weights must be non-negative with a positive sum")
    cw = cfg["commodity_signal"]["weights"]
    if any(v < 0 for v in cw.values()) or sum(cw.values()) <= 0:
        raise ValueError("commodity_signal.weights must be non-negative with a positive sum")
    p = cfg["portfolio"]
    if not 0 < p["entry_quantile"] <= 1 or not 0 < p["exit_quantile"] <= 1:
        raise ValueError("portfolio entry/exit quantiles must lie in (0, 1]")
    if p["exit_quantile"] < p["entry_quantile"]:
        # A holding must not be sold while it would still qualify for purchase.
        p["exit_quantile"] = p["entry_quantile"]
    if p["min_holdings"] > p["max_holdings"]:
        raise ValueError("portfolio.min_holdings cannot exceed max_holdings")
    if p["weighting"] not in ("inverse_vol", "equal", "score", "market_cap"):
        raise ValueError("portfolio.weighting must be inverse_vol, equal, score or market_cap")
    if not 0 < p["max_name_weight"] <= 1:
        raise ValueError("portfolio.max_name_weight must lie in (0, 1]")
    ov = p["regime_overlay"]
    if not 0 <= ov["min_exposure"] <= 1:
        raise ValueError("regime_overlay.min_exposure must lie in [0, 1]")
    if not -1 < ov["threshold"] < 1:
        raise ValueError("regime_overlay.threshold must lie in (-1, 1)")
    if cfg["universe"]["missing_jurisdiction_risk"] not in ("high", "ignore"):
        raise ValueError("universe.missing_jurisdiction_risk must be 'high' or 'ignore'")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Short, stable fingerprint of a config (for provenance in outputs)."""
    payload = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def dump_config(cfg: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)

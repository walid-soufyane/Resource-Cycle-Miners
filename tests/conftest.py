from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcq.config import load_config, set_dotted  # noqa: E402
from rcq.data.synthetic import SyntheticSpec, generate  # noqa: E402


def small_cfg(**overrides):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg = set_dotted(cfg, "calendar.start", "2006-06-30")
    for k, v in overrides.items():
        cfg = set_dotted(cfg, k, v)
    return cfg


@pytest.fixture(scope="session")
def cfg():
    return small_cfg()


@pytest.fixture(scope="session")
def small_bundle():
    return generate(SyntheticSpec(world="planted", seed=11, n_firms=24, start="2004-01-01", end="2010-12-31"))


@pytest.fixture(scope="session")
def small_panel(small_bundle, cfg):
    from rcq.panel import build_panel

    return build_panel(small_bundle, cfg, lookbacks=[6, 12])


def make_prices(returns: dict[str, list[float]], start="2020-01-01", price0=10.0, mcap=1e9, volume=1e6) -> pd.DataFrame:
    """Daily price rows from per-ticker simple-return paths (first return ignored)."""
    days = pd.bdate_range(start, periods=len(next(iter(returns.values()))))
    rows = []
    for t, rets in returns.items():
        px = price0 * np.cumprod(np.r_[1.0, 1.0 + np.asarray(rets[1:], dtype=float)])
        for d, p in zip(days, px, strict=True):
            if np.isfinite(p):
                rows.append(
                    {
                        "date": d,
                        "ticker": t,
                        "close": p,
                        "adj_close": p,
                        "volume": volume,
                        "market_cap": mcap * p / price0,
                    }
                )
    df = pd.DataFrame(rows)
    df["date"] = df["date"].astype("datetime64[ns]")
    return df


def make_securities(tickers, delist: dict | None = None) -> pd.DataFrame:
    delist = delist or {}
    rows = []
    for t in tickers:
        d = delist.get(t, {})
        rows.append(
            {
                "ticker": t,
                "name": t,
                "primary_commodity": "copper",
                "country": "J01",
                "listing_date": pd.Timestamp("2000-01-01"),
                "delisting_date": pd.Timestamp(d["date"]) if "date" in d else pd.NaT,
                "delisting_reason": d.get("reason", pd.NA),
                "delisting_return": d.get("return", np.nan),
                "exchange": "X",
            }
        )
    df = pd.DataFrame(rows)
    for c in ("listing_date", "delisting_date"):
        df[c] = df[c].astype("datetime64[ns]")
    return df

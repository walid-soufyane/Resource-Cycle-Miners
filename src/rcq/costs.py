"""Transaction-cost model.

cost_i = |Q_i| * (commission + half-spread(size bucket)) / 1e4
       + |Q_i| * k * sigma_daily_i * (|Q_i| / ADV_i) ** beta

The impact term is a power law in participation (beta = 0.5 is the common
square-root law; Almgren et al. (2005) estimate an exponent near 0.6). All
parameters are configuration assumptions; ``multiplier`` is used for cost stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CostModel:
    commission_bps: float = 2.0
    half_spread_large_bps: float = 5.0
    half_spread_mid_bps: float = 10.0
    half_spread_small_bps: float = 25.0
    large_cap: float = 1.0e10
    mid_cap: float = 2.0e9
    impact_coefficient: float = 0.5
    impact_exponent: float = 0.5
    multiplier: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict, multiplier: float | None = None) -> CostModel:
        c = cfg["costs"]
        return cls(
            commission_bps=c["commission_bps"],
            half_spread_large_bps=c["half_spread_bps"]["large"],
            half_spread_mid_bps=c["half_spread_bps"]["mid"],
            half_spread_small_bps=c["half_spread_bps"]["small"],
            large_cap=c["size_breakpoints"]["large"],
            mid_cap=c["size_breakpoints"]["mid"],
            impact_coefficient=c["impact_coefficient"],
            impact_exponent=c["impact_exponent"],
            multiplier=c["multiplier"] if multiplier is None else multiplier,
        )

    def half_spread_bps(self, market_cap: np.ndarray) -> np.ndarray:
        mc = np.nan_to_num(np.asarray(market_cap, dtype=float), nan=0.0)
        return np.where(
            mc >= self.large_cap,
            self.half_spread_large_bps,
            np.where(mc >= self.mid_cap, self.half_spread_mid_bps, self.half_spread_small_bps),
        )

    def cost(self, trade_value, adv, daily_vol, market_cap) -> np.ndarray:
        """Cost in currency units for each trade (always >= 0)."""
        q = np.abs(np.asarray(trade_value, dtype=float))
        adv = np.asarray(adv, dtype=float)
        sigma = np.nan_to_num(np.asarray(daily_vol, dtype=float), nan=0.03)
        participation = np.where(np.isfinite(adv) & (adv > 0), q / np.where(adv > 0, adv, 1.0), 1.0)
        fixed = q * (self.commission_bps + self.half_spread_bps(market_cap)) / 1e4
        impact = q * self.impact_coefficient * sigma * participation**self.impact_exponent
        return self.multiplier * (fixed + impact)

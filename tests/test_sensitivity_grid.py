"""The sensitivity grid defines N in the deflated Sharpe ratio, so its size must not change silently."""

import itertools
import math

from rcq.analysis import apply_overrides
from rcq.config import load_config
from rcq.pipeline import load_grid

from .conftest import ROOT


def test_grid_has_192_valid_trials():
    grid = load_grid(ROOT / "configs" / "sensitivity.yaml")["grid"]
    assert math.prod(len(v) for v in grid.values()) == 192
    base = load_config(ROOT / "configs" / "default.yaml")
    for values in itertools.product(*grid.values()):
        apply_overrides(base, dict(zip(grid, values, strict=True)))  # every trial is a valid config


def test_primary_specification_is_one_of_the_trials():
    grid = load_grid(ROOT / "configs" / "sensitivity.yaml")["grid"]
    base = load_config(ROOT / "configs" / "default.yaml")
    for key, options in grid.items():
        node = base
        for part in key.split("."):
            node = node[part]
        assert any(
            o == node or (isinstance(o, dict) and all(abs(o[k] - node[k]) < 1e-9 for k in o)) for o in options
        ), key

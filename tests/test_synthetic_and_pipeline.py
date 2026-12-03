import json

import pandas as pd

from rcq.cli import main
from rcq.data.loaders import load_bundle
from rcq.data.synthetic import SyntheticSpec, generate
from rcq.data.validation import validate_bundle
from rcq.pipeline import research_run

from .conftest import small_cfg

SPEC = {"n_firms": 18, "start": "2004-01-01", "end": "2009-12-31"}


def test_generator_is_deterministic_and_labelled():
    a = generate(SyntheticSpec(seed=3, **SPEC))
    b = generate(SyntheticSpec(seed=3, **SPEC))
    pd.testing.assert_frame_equal(a.prices, b.prices)
    assert a.manifest["data_status"] == "SYNTHETIC"
    assert "Not real market data" in a.manifest["warning"]


def test_null_world_shares_draws_but_drops_planted_links():
    planted = generate(SyntheticSpec(world="planted", seed=3, **SPEC))
    null = generate(SyntheticSpec(world="null", seed=3, **SPEC))
    assert planted.securities["listing_date"].equals(null.securities["listing_date"])
    assert null.manifest["spec"]["world"] == "null"
    assert not planted.commodities["price"].equals(null.commodities["price"])


def test_cli_synth_then_validate(tmp_path):
    out = tmp_path / "syn"
    assert (
        main(["synth", "--world", "null", "--seed", "2", "--firms", "12", "--end", "2008-12-31", "--out", str(out)])
        == 0
    )
    assert (out / "MANIFEST.json").exists()
    bundle = load_bundle(out)
    assert bundle.data_status == "SYNTHETIC"
    assert validate_bundle(bundle).ok
    assert main(["validate", "--data", str(out)]) == 0


def test_research_run_writes_labelled_outputs(tmp_path):
    cfg = small_cfg()
    bundle = generate(SyntheticSpec(seed=4, n_firms=20, start="2004-01-01", end="2010-12-31"))
    grid = {"grid": {"portfolio.entry_quantile": [0.4, 0.5]}, "cost_stress": [1.0, 2.0]}
    res = research_run(bundle, cfg, tmp_path, "toy", grid=grid, placebo_runs=2, log=lambda *_: None)
    assert "RCQ (primary)" in res["summary"].index
    tex = (tmp_path / "tables" / "toy_summary.tex").read_text()
    assert "Data status: SYNTHETIC" in tex
    meta = json.loads((tmp_path / "toy_results.json").read_text())
    assert meta["data_status"] == "SYNTHETIC"
    macros = (tmp_path / "toy_macros.tex").read_text()
    assert "\\newcommand{\\RcqToyRcqSharpe}" in macros
    for fig in ("toy_growth.pdf", "toy_regime.pdf", "toy_placebo.pdf", "toy_sensitivity.pdf"):
        assert (tmp_path / "figures" / fig).exists()


def test_status_cannot_be_upgraded_by_config(tmp_path):
    """A SYNTHETIC manifest wins over a config that claims REAL."""
    from rcq.pipeline import resolve_status

    cfg = small_cfg(**{"meta.data_status": "REAL"})
    bundle = generate(SyntheticSpec(seed=4, **SPEC))
    assert resolve_status(bundle, cfg) == "SYNTHETIC"


def test_placebo_scores_are_persistent_and_deterministic(small_panel, cfg):
    from rcq.strategies import Components, placebo_weight_fn, score_persistence

    comps = Components(small_panel)
    dates = small_panel.signal_dates[:12]
    runs = []
    for _ in range(2):
        fn = placebo_weight_fn(comps, cfg, seed=5, persistence=0.9)
        prev = pd.Series(dtype=float)
        out = []
        for d in dates:
            prev = fn(d, prev)
            out.append(prev)
        runs.append(out)
    for a, b in zip(*runs, strict=True):
        pd.testing.assert_series_equal(a, b)
    idx = pd.MultiIndex.from_product([dates[:3], list("ABCD")], names=["date", "ticker"])
    constant = pd.Series([1.0, 2.0, 3.0, 4.0] * 3, index=idx)
    assert score_persistence(constant) == 1.0


def test_cli_reports_version(capsys):
    import pytest

    from rcq import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

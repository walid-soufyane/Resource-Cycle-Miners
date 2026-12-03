import pytest

from rcq.config import DEFAULTS, config_hash, load_config, set_dotted, validate_config

from .conftest import ROOT


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_yaml_matches_in_code_defaults():
    cfg = _flatten(load_config(ROOT / "configs" / "default.yaml"))
    ref = _flatten(DEFAULTS)
    assert cfg.keys() == ref.keys()
    for k, v in ref.items():
        if isinstance(v, float):
            assert cfg[k] == pytest.approx(v), k
        else:
            assert cfg[k] == v, k


def test_rejects_unknown_status():
    with pytest.raises(ValueError):
        load_config(overrides={"meta": {"data_status": "PROBABLY_REAL"}})


def test_exit_quantile_never_below_entry():
    cfg = load_config(overrides={"portfolio": {"entry_quantile": 0.5, "exit_quantile": 0.3}})
    assert cfg["portfolio"]["exit_quantile"] == 0.5


def test_numeric_strings_are_coerced_and_text_rejected():
    cfg = load_config(overrides={"universe": {"min_adv": "2.0e6"}})
    assert cfg["universe"]["min_adv"] == 2.0e6
    with pytest.raises(ValueError):
        load_config(overrides={"universe": {"min_adv": "two million"}})


def test_set_dotted_does_not_mutate_and_hash_changes():
    base = load_config()
    changed = set_dotted(base, "portfolio.entry_quantile", 0.3)
    assert base["portfolio"]["entry_quantile"] == 0.4
    assert changed["portfolio"]["entry_quantile"] == 0.3
    assert config_hash(base) != config_hash(changed)


def test_negative_execution_lag_rejected():
    cfg = load_config()
    cfg["calendar"]["execution_lag_days"] = -1
    with pytest.raises(ValueError):
        validate_config(cfg)

"""Command-line interface: ``rcq <command> --help``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .data.loaders import load_bundle, save_bundle
from .data.synthetic import SyntheticSpec, generate
from .data.validation import validate_bundle


def _cfg(args) -> dict:
    overrides = {}
    if getattr(args, "status", None):
        overrides["meta"] = {"data_status": args.status}
    return load_config(args.config, overrides or None)


def cmd_synth(args) -> int:
    bundle = generate(
        SyntheticSpec(world=args.world, seed=args.seed, n_firms=args.firms, start=args.start, end=args.end)
    )
    out = save_bundle(bundle, args.out)
    print(f"Wrote SYNTHETIC {args.world} world (seed {args.seed}) to {out}")
    print(bundle.manifest["warning"])
    return 0


def cmd_validate(args) -> int:
    cfg = _cfg(args)
    report = validate_bundle(load_bundle(args.data), cfg)
    print(report.summary())
    return 0 if report.ok else 1


def cmd_research(args) -> int:
    from .pipeline import load_grid, research_run

    cfg = _cfg(args)
    bundle = load_bundle(args.data)
    grid = load_grid(args.grid) if args.grid else {}
    research_run(
        bundle,
        cfg,
        args.out,
        args.tag,
        grid=grid,
        placebo_runs=args.placebo,
        cost_multipliers=grid.get("cost_stress") if grid else [1.0, 2.0, 3.0],
    )
    print(f"Outputs written to {Path(args.out).resolve()}")
    return 0


def cmd_controls(args) -> int:
    from .pipeline import monte_carlo_run

    cfg = _cfg(args)
    monte_carlo_run(cfg, args.out, list(range(1, args.seeds + 1)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcq", description="Resource-Cycle Quality research toolkit for mining equities.")
    p.add_argument("--version", action="version", version=f"rcq {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="generate a SYNTHETIC dataset (planted or null world)")
    s.add_argument("--world", choices=["planted", "null"], default="planted")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--firms", type=int, default=60)
    s.add_argument("--start", default="2004-01-01")
    s.add_argument("--end", default="2024-12-31")
    s.add_argument("--out", default="data/synthetic/planted")
    s.set_defaults(func=cmd_synth)

    v = sub.add_parser("validate", help="validate a dataset directory against the schema")
    v.add_argument("--data", required=True)
    v.add_argument("--config", default=None)
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("research", help="full research run: suite, diagnostics, robustness, tables and figures")
    r.add_argument("--data", required=True)
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--grid", default="configs/sensitivity.yaml", help="sensitivity grid YAML ('' to skip)")
    r.add_argument("--placebo", type=int, default=None, help="number of placebo runs (default from config)")
    r.add_argument("--status", choices=["REAL", "SYNTHETIC", "ILLUSTRATIVE"], default=None)
    r.add_argument("--tag", default="run")
    r.add_argument("--out", default="results")
    r.set_defaults(func=cmd_research)

    c = sub.add_parser("controls", help="Monte Carlo positive/negative controls on synthetic worlds")
    c.add_argument("--config", default="configs/default.yaml")
    c.add_argument("--seeds", type=int, default=10)
    c.add_argument("--out", default="results/controls")
    c.set_defaults(func=cmd_controls)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate every table, figure and LaTeX macro used by the thesis.

Two modes:

1. Synthetic controls (default; no data needed):
       python scripts/generate_results.py
   Generates the planted and null SYNTHETIC worlds, runs the full research pipeline on
   each, runs the Monte Carlo controls and writes outputs to thesis/generated/.

2. Your own data (exported to the schema in data/README.md):
       python scripts/generate_results.py --data data/real --status REAL --tag real \
           --out thesis/generated_real
   Results are labelled with the status you pass (REAL only for licensed, point-in-time data).

Synthetic outputs are pipeline checks, not evidence about real markets.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcq.config import load_config  # noqa: E402
from rcq.data.loaders import load_bundle, save_bundle  # noqa: E402
from rcq.data.synthetic import SyntheticSpec, generate  # noqa: E402
from rcq.pipeline import load_grid, monte_carlo_run, research_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--grid", default=str(ROOT / "configs" / "sensitivity.yaml"))
    ap.add_argument("--out", default=str(ROOT / "thesis" / "generated"))
    ap.add_argument("--data", default=None, help="directory with your own dataset (skips synthetic controls)")
    ap.add_argument("--status", choices=["REAL", "SYNTHETIC", "ILLUSTRATIVE"], default=None)
    ap.add_argument("--tag", default="real")
    ap.add_argument("--seed", type=int, default=7, help="seed of the headline synthetic worlds")
    ap.add_argument("--mc-seeds", type=int, default=10, help="Monte Carlo worlds per control (0 to skip)")
    ap.add_argument("--placebo", type=int, default=None)
    ap.add_argument("--only", choices=["planted", "null", "controls"], default=None, help="run one synthetic part")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = load_grid(args.grid) if args.grid else {}
    t0 = time.time()

    if args.data:
        overrides = {"meta": {"data_status": args.status}} if args.status else None
        cfg = load_config(args.config, overrides)
        research_run(load_bundle(args.data), cfg, out, args.tag, grid=grid, placebo_runs=args.placebo)
        print(f"Done in {time.time() - t0:.0f}s -> {out}")
        return 0

    cfg = load_config(args.config, {"meta": {"data_status": "SYNTHETIC"}})
    for world in ("planted", "null"):
        if args.only not in (None, world):
            continue
        bundle = generate(SyntheticSpec(world=world, seed=args.seed))
        save_bundle(bundle, ROOT / "data" / "synthetic" / world)
        research_run(bundle, cfg, out, world, grid=grid, placebo_runs=args.placebo)
    if args.mc_seeds > 0 and args.only in (None, "controls"):
        monte_carlo_run(cfg, out, list(range(1, args.mc_seeds + 1)))
    inputs = [
        f"\\input{{generated/{name}}}"
        for name in ("planted_macros", "null_macros", "monte_carlo_macros")
        if (out / f"{name}.tex").exists()
    ]
    (out / "macros.tex").write_text("% Auto-generated: collects all result macros.\n" + "\n".join(inputs) + "\n")
    print(f"Done in {time.time() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

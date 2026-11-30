#!/usr/bin/env python
"""Figures for every model attributed on one modality (see eval/attribution/README.md).

Reads outputs/attribution/<modality>/<task>/<target>/*/records.jsonl (one folder per model, as
written by scripts/20_attribution_run.py) and writes, next to them in figures/:

    <modality>_<task>_<target>_heatmap.png   where each model looks, averaged per class (+ .csv)
    <modality>_<task>_<target>_examples.png  signed per-object maps, models stacked per object
    <modality>_<task>_<target>_mean_maps.png images only: average map + radial profile (+ .csv)
    <modality>_<task>_<target>_summary.png   accuracy and where-the-importance-goes metrics (+ .csv)

Usage:
    python scripts/21_attribution_plot.py --modality spectra
    python scripts/21_attribution_plot.py --modality lightcurve --models astrobridge,qwen35_9b_plot
"""
from __future__ import annotations

import argparse
from pathlib import Path

from captioner.utils.config import load_config, remaining_argv
from eval.attribution.aggregate import load_runs
from eval.attribution.observations import MODALITIES
from eval.attribution.report import make_figures
from eval.attribution.views import modality_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", required=True, choices=MODALITIES)
    parser.add_argument("--task", default=None, help="spectra only (default: attribution.spectra.task)")
    parser.add_argument("--target", default="label", choices=("label", "caption"))
    parser.add_argument("--models", default=None, help="comma-separated subset (default: every model with records)")
    parser.add_argument("--root", default=None, help="default: attribution.output_dir")
    parser.add_argument("--out", default=None, help="default: <root>/<modality>/<task>/<target>/figures")
    parser.add_argument("--examples-per-class", type=int, default=2)
    args = parser.parse_args(remaining_argv())

    acfg = load_config("attribution").attribution
    task, _mcfg, _tcfg = modality_settings(acfg, args.modality, args.task)
    root = Path(args.root or acfg.output_dir)
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    runs = load_runs(root, args.modality, task, args.target, models)
    if not runs:
        raise SystemExit(f"no records under {root / args.modality / task / args.target}; run scripts/20_attribution_run.py first")
    out = Path(args.out) if args.out else root / args.modality / task / args.target / "figures"
    written = make_figures(runs, acfg, modality=args.modality, task=task, target=args.target, out_dir=out,
                           examples_per_class=args.examples_per_class)
    print(f"{len(runs)} model(s): {', '.join(runs)}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()

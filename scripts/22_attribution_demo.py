#!/usr/bin/env python
"""CPU-only demo of the attribution figures on toy data with planted-signal "models".

No model weights or downloads: every "model" here reads one known part of its input (e.g. only
the flux around rest-frame Mg II), so the figures show what a correct attribution looks like and
let you check the layout before spending GPU time. Every figure title says SYNTHETIC.

Usage:
    python scripts/22_attribution_demo.py            # -> outputs/attribution_demo/<modality>/demo/label/figures/
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from omegaconf import OmegaConf

from captioner.utils.config import load_config
from eval.attribution.aggregate import load_runs
from eval.attribution.occlusion import perturber_for, windows_for
from eval.attribution.report import make_figures
from eval.attribution.runner import RecordLedger, ScoringSpec, attribute, run_dir
from eval.attribution.synthetic import (
    PlantedImageScorer,
    PlantedLightCurveScorer,
    PlantedSpectrumScorer,
    toy_image,
    toy_lightcurve,
    toy_spectrum,
)

PLANTED = {
    "spectra": {
        "reads_mg2": ("Planted: reads Mg II 2799 Å", 1, PlantedSpectrumScorer(2798.8, favour=-1)),
        "reads_halpha": ("Planted: reads Hα 6565 Å", 2, PlantedSpectrumScorer(6564.6, favour=0)),
    },
    "lightcurve": {
        "reads_r_peak": ("Planted: r band around peak", 1, PlantedLightCurveScorer(band=2, phase_range=(-5, 25))),
        "reads_g_decline": ("Planted: g band on the decline", 2, PlantedLightCurveScorer(band=1, phase_range=(30, 90))),
    },
    "image": {
        "reads_core": ("Planted: reads the core", 1, PlantedImageScorer(centre=(0.5, 0.5))),
        "reads_corner": ("Planted: reads the upper left", 2, PlantedImageScorer(centre=(0.22, 0.22), bias=1.0)),
    },
}


def observations(modality: str):
    if modality == "spectra":
        galaxies = [toy_spectrum(f"gal{i}", "GALAXY", z, seed=i) for i, z in enumerate([0.03, 0.06, 0.1, 0.14, 0.2, 0.25])]
        quasars = [toy_spectrum(f"qso{i}", "QUASAR", z, seed=100 + i) for i, z in enumerate([0.5, 0.8, 1.0, 1.3, 1.6, 2.0])]
        return galaxies + quasars
    if modality == "lightcurve":
        return [toy_lightcurve(f"{lab.replace(' ', '')}_{i}", lab, seed=10 * k + i)
                for k, lab in enumerate(["SN Ia", "SN II", "SN Ibc"]) for i in range(4)]
    return [toy_image(f"gal{i}", lab, seed=i) for i, lab in enumerate(["Round Smooth", "Barred Spiral", "Edge-on"] * 2)]


def spec_for(modality: str, obs) -> ScoringSpec:
    labels = tuple(dict.fromkeys(o.label for o in obs))
    return ScoringSpec(system="(synthetic)", instruction="(synthetic)", assistant_prefix="Answer:",
                       candidates=tuple(f" {lab}" for lab in labels), labels=labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="outputs/attribution_demo")
    args = parser.parse_args()
    acfg = load_config("attribution", argv=[]).attribution
    root = Path(args.out_dir)
    for modality, models in PLANTED.items():
        obs = observations(modality)
        spec = spec_for(modality, obs)
        mcfg = acfg[modality]
        for name, (_label, _slot, scorer) in models.items():
            out = run_dir(root, modality, "demo", "label", name)
            if out.exists():
                shutil.rmtree(out)  # demo output is disposable; always regenerate
            attribute(
                obs, modality=modality, task="demo", target="label", model=name, spec=spec,
                windows_fn=lambda o, m=modality, c=mcfg: windows_for(m, o, c),
                perturb=perturber_for(modality, mcfg, seed=0),
                score_fn=scorer.score, ledger=RecordLedger(out / "records.jsonl"), batch_size=16,
                payload_fn=(lambda o: o.plot_payload()),
            )
        demo_cfg = OmegaConf.merge(acfg, {"models": {
            name: {"display_name": label, "color_slot": slot, "family": "synthetic"} for name, (label, slot, _s) in models.items()
        }})
        runs = load_runs(root, modality, "demo", "label")
        written = make_figures(runs, demo_cfg, modality=modality, task="demo", target="label",
                               out_dir=root / modality / "demo" / "label" / "figures", title_prefix="SYNTHETIC DEMO · ")
        for path in written:
            print(path)


if __name__ == "__main__":
    main()

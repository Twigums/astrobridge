#!/usr/bin/env python
"""Occlusion attribution for one model (or every paper model) on one modality.

Method and outputs: eval/attribution/README.md. Hides one window of each sampled benchmark
object at a time, scores every occluded copy with the model, and appends one JSON record per
object to

    outputs/attribution/<modality>/<task>/<target>/<model>/records.jsonl

Reruns resume (objects already recorded are skipped), and a larger --n-per-class extends an
existing run with the same objects first. Settings are frozen in run.json next to the records; a
rerun with different settings refuses to mix them.

Usage:
    python scripts/20_attribution_run.py --modality spectra --model astrobridge
    python scripts/20_attribution_run.py --modality spectra --model paper        # every Table 1a/4 model, in turn
    python scripts/20_attribution_run.py --modality spectra --model qwen35_9b_plot --task subclass
    python scripts/20_attribution_run.py --modality lightcurve --model gemma4_12b_table --n-per-class 5
    python scripts/20_attribution_run.py --modality image --model astrobridge --target caption
    # any config value can be overridden with a dotted key:
    python scripts/20_attribution_run.py --modality spectra --model astrobridge attribution.spectra.window_angstrom=50
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

from omegaconf import OmegaConf
from tqdm.auto import tqdm

from captioner.utils.config import load_config, remaining_argv
from captioner.utils.logging import get_logger
from eval.attribution.observations import (
    MODALITIES,
    class_counts,
    load_images,
    load_lightcurves,
    load_spectra,
    sample_per_class,
)
from eval.attribution.occlusion import perturber_for, windows_for
from eval.attribution.runner import RecordLedger, attribute, run_dir
from eval.attribution.views import build_spec, image_target_for, modality_settings

logger = get_logger(__name__)

CONFIG_NAMES = ("base", "data", "modalities", "model", "stage2", "attribution")


def load_observations(acfg, modality: str, task: str):
    _task, _mcfg, tcfg = modality_settings(acfg, modality, task)
    if modality == "spectra":
        aliases = OmegaConf.to_container(tcfg.get("label_aliases") or {}, resolve=True)
        return load_spectra(str(tcfg.benchmark), str(tcfg.label_key), aliases)
    if modality == "lightcurve":
        return load_lightcurves()
    return load_images()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _freeze_settings(path: Path, settings: dict) -> None:
    """Write run.json, or check an existing one matches (records from two protocols never mix)."""
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint:
            raise SystemExit(
                f"{path} was written with different settings. Use another --out-dir, or delete that run "
                "directory to start over. (Changing only --n-per-class / --max-objects is fine.)"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": fingerprint, "settings": settings, "git_commit": _git_commit(),
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_model(cfg, args, model_name: str, observations, task: str) -> None:
    acfg = cfg.attribution
    model_cfg = acfg.models[model_name]
    if args.modality == "image" and model_cfg.family == "native" and str(model_cfg.view) != "plot":
        logger.info(f"Skipping {model_name}: images can only be shown to native models as a picture")
        return
    _task, spec, _candidates = build_spec(acfg, args.modality, task)
    _task, mcfg, tcfg = modality_settings(acfg, args.modality, task)
    seed = int(acfg.seed) if args.seed is None else args.seed
    n_per_class = args.n_per_class or int(mcfg.n_per_class)
    image_target = image_target_for(model_cfg, acfg) if args.modality == "image" else "bands"

    out = run_dir(args.out_dir or acfg.output_dir, args.modality, task, args.target, model_name)
    _freeze_settings(out / "run.json", {
        "modality": args.modality,
        "task": task,
        "target": args.target,
        "model": model_name,
        "model_config": OmegaConf.to_container(model_cfg, resolve=True),
        "modality_config": {k: v for k, v in OmegaConf.to_container(mcfg, resolve=True).items()
                            if k not in ("n_per_class", "tasks", "task", "paper_models")},
        "task_config": OmegaConf.to_container(tcfg, resolve=True) if args.modality == "spectra" else None,
        "spec": spec.to_dict(),
        "seed": seed,
        "explain": str(acfg.explain),
        "image_target": image_target,
    })
    ledger = RecordLedger(out / "records.jsonl")
    sample = sample_per_class(observations, spec.labels, n_per_class, seed)
    if args.max_objects:
        sample = sample[: args.max_objects]
    todo = [o for o in sample if not ledger.done(o.object_id)]
    logger.info(f"{model_name} · {args.modality}/{task}: {len(sample)} objects {class_counts(sample)}, "
                f"{len(todo)} still to do -> {out}")
    if not todo:
        return

    from eval.attribution.scorers import build_scorer

    scorer = build_scorer(cfg, model_name, args.modality, device=args.device)
    batch_size = args.batch_size or int(model_cfg.get("batch_size", acfg.batch_size))
    view_source = "image_rgb" if image_target == "rgb" else "bands"

    def payload(obs):
        return obs.plot_payload(view_source=view_source) if args.modality == "image" else obs.plot_payload()

    caption_fn = None
    if args.target == "caption":
        def caption_fn(obs):
            return scorer.caption(obs, spec, int(acfg.caption_max_new_tokens))

    try:
        added = attribute(
            todo,
            modality=args.modality,
            task=task,
            target=args.target,
            model=model_name,
            spec=spec,
            windows_fn=lambda obs: windows_for(args.modality, obs, mcfg),
            perturb=perturber_for(args.modality, mcfg, seed=seed, image_target=image_target),
            score_fn=scorer.score,
            ledger=ledger,
            batch_size=batch_size,
            explain=str(acfg.explain),
            caption_fn=caption_fn,
            payload_fn=payload,
            progress=lambda xs: tqdm(xs, desc=f"{model_name} [{args.modality}]"),
        )
        logger.info(f"Added {added} records to {ledger.path}")
    finally:
        del scorer  # release the weights before the next model loads
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", required=True, choices=MODALITIES)
    parser.add_argument("--model", required=True,
                        help="a key under attribution.models in configs/attribution.yaml, a comma-separated list, "
                             "or 'paper' for every model the paper evaluated on this modality")
    parser.add_argument("--task", default=None, help="spectra only: a key under attribution.spectra.tasks (default: attribution.spectra.task)")
    parser.add_argument("--target", default="label", choices=("label", "caption"),
                        help="label: the forced choice between class names (default); caption: the model's own caption")
    parser.add_argument("--n-per-class", type=int, default=None)
    parser.add_argument("--max-objects", type=int, default=None, help="stop after this many objects (smoke runs)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=None, help="default: attribution.output_dir")
    args = parser.parse_args(remaining_argv())

    cfg = load_config(*CONFIG_NAMES)
    acfg = cfg.attribution
    task, _mcfg, _tcfg = modality_settings(acfg, args.modality, args.task)
    if args.model == "paper":
        models = [str(m) for m in acfg[args.modality].paper_models]
    else:
        models = [m.strip() for m in args.model.split(",") if m.strip()]
    unknown = [m for m in models if m not in acfg.models]
    if unknown:
        parser.error(f"unknown model(s) {unknown}; configured: {', '.join(acfg.models)}")

    observations = load_observations(acfg, args.modality, task)
    for name in models:
        run_model(cfg, args, name, observations, task)


if __name__ == "__main__":
    main()

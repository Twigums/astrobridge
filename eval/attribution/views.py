"""What each model actually consumes, built from a (possibly occluded) observation.

Native models get the paper's own renderers, so an occlusion study sees the same plots and tables
the benchmarks scored:

- spectra:      evals.responders.utils.render_spectrum_plot / subsample_spectrum (+ format)
- light curves: eval.datasets.lightcurve_yse.render_lightcurve_plot / eval.benchmark_protocol.numerical_table
- images:       captioner.utils.image.grz_to_rgb of the grz cutout (or the pre-rendered picture)

AstroBridge gets raw arrays batched for its frozen encoders (`astrobridge_raw_inputs`, torch).
The scoring spec (system prompt, instruction, answer prefix, candidates) is built here too,
from configs/attribution.yaml, so every model is asked the same question.
"""
from __future__ import annotations

import io

import numpy as np

from eval.attribution.observations import ImageObs, LightCurveObs, SpectrumObs, lupton_rgb
from eval.attribution.runner import ScoringSpec

LC_CHART_X_LABEL = "TIME_DAYS since first retained observation"  # as in benchmark_artifacts


# --- scoring spec ----------------------------------------------------------------------------


def _defaults(modality: str) -> dict:
    """Prompt pieces the config leaves null, taken from the benchmark code itself."""
    if modality == "lightcurve":
        from eval.benchmark_protocol import CHART_CONTEXT, TABLE_CONTEXT, V8_USER_PROMPT

        return {"instruction": V8_USER_PROMPT, "plot_context": CHART_CONTEXT, "table_context": TABLE_CONTEXT}
    if modality == "image":
        from eval.datasets.image_galaxy10 import GALAXY10_LABELS, REASONING_PROMPT

        return {"instruction": REASONING_PROMPT, "candidates": {label: f" {label}" for label in GALAXY10_LABELS}}
    return {}


def modality_settings(acfg, modality: str, task: str | None = None):
    """(task name, per-modality config, task config) for `modality`."""
    mcfg = acfg[modality]
    if modality == "spectra":
        task = task or str(mcfg.task)
        if task not in mcfg.tasks:
            raise ValueError(f"unknown spectra task {task!r}; configured: {list(mcfg.tasks)}")
        return task, mcfg, mcfg.tasks[task]
    return (task or "default"), mcfg, mcfg


def build_spec(acfg, modality: str, task: str | None = None) -> tuple[str, ScoringSpec, dict]:
    """The shared question for a modality, and the label -> candidate map it implies."""
    task, _mcfg, tcfg = modality_settings(acfg, modality, task)
    defaults = _defaults(modality)
    instruction = tcfg.get("instruction") or defaults.get("instruction")
    candidates = tcfg.get("candidates") or defaults.get("candidates")
    if not instruction or not candidates:
        raise ValueError(f"{modality}/{task}: instruction and candidates must be configured")
    candidates = {str(k): str(v) for k, v in dict(candidates).items()}
    spec = ScoringSpec(
        system=str(acfg.system_prompt),
        instruction=str(instruction),
        assistant_prefix=str(tcfg.assistant_prefix),
        candidates=tuple(candidates.values()),
        labels=tuple(candidates.keys()),
    )
    return task, spec, candidates


def view_context(acfg, modality: str, view: str) -> str:
    mcfg = acfg[modality]
    defaults = _defaults(modality)
    key = "plot_context" if view == "plot" else ("text_context" if modality == "spectra" else "table_context")
    value = mcfg.get(key)
    if value is None:
        value = defaults.get(key, "")
    return str(value)


# --- native views ----------------------------------------------------------------------------


def spectrum_arrays(obs: SpectrumObs, untrimmed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if untrimmed and obs.dropped_wavelength.size:
        return (
            np.concatenate([obs.wavelength, obs.dropped_wavelength]),
            np.concatenate([obs.flux, obs.dropped_flux]),
            np.concatenate([obs.mask, obs.dropped_mask]),
        )
    return obs.wavelength, obs.flux, np.asarray(obs.mask, dtype=bool)


def spectrum_plot(obs: SpectrumObs, untrimmed: bool = False):
    from PIL import Image

    from evals.responders.utils import render_spectrum_plot

    lam, flux, mask = spectrum_arrays(obs, untrimmed)
    png = render_spectrum_plot(np.asarray(lam, dtype=float), np.asarray(flux, dtype=float), mask=np.asarray(mask, dtype=bool))
    return Image.open(io.BytesIO(png)).convert("RGB")


def spectrum_text(obs: SpectrumObs, n_points: int = 100, untrimmed: bool = False) -> str:
    from evals.responders.utils import format_spectrum_text, subsample_spectrum

    lam, flux, _mask = spectrum_arrays(obs, untrimmed)
    w_str, f_str = subsample_spectrum(lam, flux, num_points=n_points)
    return format_spectrum_text(w_str, f_str, n_points)


def lightcurve_plot(obs: LightCurveObs):
    from eval.datasets.lightcurve_yse import render_lightcurve_plot

    return render_lightcurve_plot(obs.row(), x_axis_label=LC_CHART_X_LABEL)


def lightcurve_table(obs: LightCurveObs) -> str:
    from eval.benchmark_protocol import numerical_table

    return numerical_table(obs.row())


def image_picture(obs: ImageObs, source: str = "bands", size: int = 256):
    from PIL import Image

    if source == "image_rgb":
        if obs.rgb is None:
            raise ValueError(f"object {obs.object_id} has no pre-rendered image")
        return Image.fromarray(np.asarray(obs.rgb, dtype=np.uint8))
    return lupton_rgb(obs.bands).resize((size, size), Image.BICUBIC)


def native_input(modality: str, view: str, obs, *, acfg, instruction: str):
    """(image or None, user text) for a native model."""
    mcfg = acfg[modality]
    context = view_context(acfg, modality, view)
    if modality == "spectra":
        untrimmed = bool(mcfg.untrimmed_baseline_views)
        if view == "plot":
            return spectrum_plot(obs, untrimmed), _join(context, instruction)
        if view == "table":
            return None, _join(context, spectrum_text(obs, int(mcfg.text_points), untrimmed), instruction)
    elif modality == "lightcurve":
        if view == "plot":
            return lightcurve_plot(obs), _join(context, instruction)
        if view == "table":
            # Same layout as the v8 table routes: context, the table in tags, then the request.
            return None, _join(context, f"<light_curve>\n{lightcurve_table(obs)}\n</light_curve>", instruction)
    elif modality == "image":
        if view == "plot":
            return image_picture(obs, str(mcfg.base_view), int(mcfg.render_size)), _join(context, instruction)
        raise ValueError("images have no table view")
    raise ValueError(f"unsupported modality/view {modality}/{view}")


def _join(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)


def image_target_for(model_cfg, acfg) -> str:
    """Which image array a model consumes, i.e. which one occlusion must edit."""
    if model_cfg.family == "native" and str(acfg.image.base_view) == "image_rgb":
        return "rgb"
    return "bands"


# --- AstroBridge inputs (torch) --------------------------------------------------------------


def astrobridge_raw_inputs(modality: str, observations, cfg) -> dict:
    """Batch observations of ONE object into the dict its frozen encoder's `encode()` takes.

    Copies of one object share a wavelength grid / image size / survey, so they stack directly.
    """
    import torch

    if modality == "spectra":
        surveys = {o.survey for o in observations}
        lengths = {o.wavelength.size for o in observations}
        if len(surveys) != 1 or len(lengths) != 1:
            raise ValueError("a spectra batch must hold copies of one object")
        return {
            "flux": torch.from_numpy(np.stack([o.flux for o in observations]).astype(np.float32)),
            "wavelength": torch.from_numpy(np.stack([o.wavelength for o in observations]).astype(np.float32)),
            "ivar": torch.from_numpy(np.stack([o.ivar for o in observations]).astype(np.float32)),
            "mask": torch.from_numpy(np.stack([o.mask for o in observations]).astype(bool)),
            "survey": [observations[0].survey] * len(observations),
        }
    if modality == "lightcurve":
        from captioner.data.transients_dataset import prepare_lightcurve_arrays

        lc = cfg.modalities.lightcurve
        kwargs = lc.encoder.get("kwargs", {})
        prepared = [
            prepare_lightcurve_arrays(
                o.mjd, o.flux, o.flux_err, o.band_id, o.use,
                object_id=o.object_id,
                seq_len=int(lc.max_tokens),
                detection_window_days=float(kwargs.get("detection_window_days", 30.0)),
                detection_snr=float(kwargs.get("detection_snr", 5.0)),
                seed=int(kwargs.get("subsample_seed", 0)),
            )[0]
            for o in observations
        ]
        return {k: torch.from_numpy(np.stack([p[k] for p in prepared])) for k in prepared[0]}
    if modality == "image":
        pixels = np.stack([np.asarray(o.bands, dtype=np.float32) for o in observations])
        return {"pixel_values": torch.from_numpy(pixels)}
    raise ValueError(f"unknown modality {modality!r}")

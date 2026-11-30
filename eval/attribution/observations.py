"""Observations for the occlusion study, loaded from the paper's held-out benchmarks.

One frozen dataclass per modality. They hold plain numpy arrays only, so perturbing an observation
is `dataclasses.replace(obs, flux=...)` and nothing here needs torch. The loaders reuse the
benchmark readers the paper's evaluations use, so the study runs on exactly the same objects:

- spectra: `evals.data.BenchmarkDataManager` (evals/spectra/benchmarks/*.parquet)
- light curves: `eval.datasets.lightcurve_yse.load_lightcurve_table` (the 266-object YSE set)
- images: `eval.datasets.image_galaxy10` (the Galaxy10-AION test split)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

MODALITIES = ("spectra", "lightcurve", "image")
BAND_NAMES = {1: "g", 2: "r"}  # ATCAT band ids (0 is the excluded-i sentinel, never retained)


def _empty() -> np.ndarray:
    return np.zeros(0)


@dataclass(frozen=True, eq=False)
class SpectrumObs:
    """One spectrum on a strictly increasing wavelength grid (Å, observed frame).

    `dropped_*` hold the points `trimmed_spectrum_arrays` removed (the -1 Å padding on most SDSS
    rows), kept only so the paper's untrimmed baseline plots can be reproduced on request.
    """

    object_id: str
    label: str
    survey: str
    z: float
    wavelength: np.ndarray
    flux: np.ndarray
    ivar: np.ndarray
    mask: np.ndarray
    dropped_wavelength: np.ndarray = field(default_factory=_empty)
    dropped_flux: np.ndarray = field(default_factory=_empty)
    dropped_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def meta(self) -> dict:
        return {"z": float(self.z), "survey": self.survey}

    def plot_payload(self) -> dict:
        """What the figures need to redraw this object (kept small: float32, two arrays)."""
        return {
            "wavelength": np.asarray(self.wavelength, dtype=np.float32).tolist(),
            "flux": np.asarray(self.flux, dtype=np.float32).tolist(),
        }


@dataclass(frozen=True, eq=False)
class LightCurveObs:
    """One transient's photometry in the benchmark's own `atcat_*` convention.

    `use` is the accepted-point mask every representation is built from: AstroBridge's ATCAT input
    (`prepare_lightcurve_arrays`), the numerical table and the chart all start from it, so hiding
    observations means switching their `use` flag off.
    """

    object_id: str
    label: str
    mjd: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    band_id: np.ndarray
    use: np.ndarray

    def row(self) -> dict:
        """The benchmark-row view the repo's renderers and ATCAT preparation read."""
        return {
            "object_id": self.object_id,
            "lc_mjd": self.mjd,
            "atcat_flux": self.flux,
            "atcat_flux_error": self.flux_err,
            "atcat_band_id": self.band_id,
            "atcat_use": self.use,
        }

    def peak_mjd(self, min_snr: float = 3.0) -> float:
        """Epoch of the brightest retained point (preferring points above `min_snr`)."""
        keep = np.asarray(self.use, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(self.flux_err > 0, self.flux / self.flux_err, 0.0)
        good = keep & np.isfinite(snr) & (snr > min_snr)
        pool = good if good.any() else keep
        idx = np.flatnonzero(pool)
        return float(self.mjd[idx[np.argmax(self.flux[idx])]])

    def meta(self) -> dict:
        return {"peak_mjd": self.peak_mjd(), "n_retained": int(np.count_nonzero(self.use))}

    def plot_payload(self) -> dict:
        keep = np.asarray(self.use, dtype=bool)
        return {
            "mjd": self.mjd[keep].astype(float).tolist(),
            "flux": self.flux[keep].astype(float).tolist(),
            "flux_err": self.flux_err[keep].astype(float).tolist(),
            "band_id": self.band_id[keep].astype(int).tolist(),
        }


@dataclass(frozen=True, eq=False)
class ImageObs:
    """One galaxy cutout.

    `bands` is the (3, H, W) g/r/z flux array AstroBridge's AION encoder receives. `rgb` is the
    paper's pre-rendered (H', W', 3) picture for native models; it covers a wider field than
    `bands`, which is why native models default to a rendering of `bands` instead.
    """

    object_id: str
    label: str
    bands: np.ndarray
    rgb: np.ndarray | None = None

    def meta(self) -> dict:
        return {"bands_shape": list(self.bands.shape), "rgb_shape": None if self.rgb is None else list(self.rgb.shape)}

    def plot_payload(self, view_source: str = "bands", size: int = 128) -> dict:
        """A small RGB thumbnail of what the model saw, for drawing maps on."""
        from PIL import Image

        if view_source == "image_rgb" and self.rgb is not None:
            img = Image.fromarray(np.asarray(self.rgb, dtype=np.uint8))
        else:
            img = lupton_rgb(self.bands)
        img = img.resize((size, size), Image.BICUBIC)
        return {"thumbnail": np.asarray(img, dtype=np.uint8).tolist(), "view_source": view_source}


def lupton_rgb(bands: np.ndarray):
    """grz -> PIL RGB, the repo's own composite (`captioner.utils.image.grz_to_rgb`)."""
    from captioner.utils.image import grz_to_rgb

    return grz_to_rgb(np.asarray(bands, dtype=np.float32))


# --- loaders -------------------------------------------------------------------------------


def _normalise_label(value, aliases: dict | None) -> str:
    text = "" if value is None else str(value)
    if aliases and text in aliases:
        return str(aliases[text])
    return text


def spectrum_from_row(row, label_key: str, aliases: dict | None = None) -> SpectrumObs:
    """One benchmark row -> SpectrumObs, trimmed exactly as AstroBridge's evaluation trims it."""
    from captioner.data.spectra_dataset import trimmed_spectrum_arrays

    spec = row["spectrum"]
    flux = np.asarray(spec["flux"], dtype=np.float32)
    lam = np.asarray(spec["lambda"], dtype=np.float32)
    ivar = np.asarray(spec["ivar"], dtype=np.float32) if spec.get("ivar") is not None else np.ones_like(flux)
    mask = np.asarray(spec["mask"], dtype=bool) if spec.get("mask") is not None else np.zeros_like(flux, dtype=bool)
    keep = np.isfinite(lam) & (lam > 0)
    t_flux, t_lam, t_ivar, t_mask = trimmed_spectrum_arrays({"flux": flux, "lambda": lam, "ivar": ivar, "mask": mask})
    gt = row["ground_truth"]
    label = _normalise_label(gt.get(label_key) if isinstance(gt, dict) else gt, aliases)
    object_id = str(row.get("sample_id", row.get("object_id", "")))
    return SpectrumObs(
        object_id=object_id,
        label=label,
        survey=str(row["survey"]).lower(),
        z=float(row["z"]) if row.get("z") is not None else float("nan"),
        wavelength=t_lam,
        flux=t_flux,
        ivar=t_ivar,
        mask=t_mask,
        dropped_wavelength=lam[~keep],
        dropped_flux=flux[~keep],
        dropped_mask=mask[~keep],
    )


def lightcurve_from_row(row) -> LightCurveObs:
    return LightCurveObs(
        object_id=str(row["object_id"]),
        label=str(row["class_label"]),
        mjd=np.asarray(row["lc_mjd"], dtype=np.float64),
        flux=np.asarray(row["atcat_flux"], dtype=np.float64),
        flux_err=np.asarray(row["atcat_flux_error"], dtype=np.float64),
        band_id=np.asarray(row["atcat_band_id"], dtype=np.int64),
        use=np.asarray(row["atcat_use"], dtype=bool),
    )


def _stack_nested_bands(image_bands) -> np.ndarray:
    """`image_bands` deserialises as nested object arrays; see image_galaxy10.build_raw_inputs."""
    return np.stack([np.stack([np.asarray(px, dtype=np.float32) for px in band]) for band in image_bands])


def image_from_rows(bands_row, rgb_row=None) -> ImageObs:
    from eval.datasets.image_galaxy10 import _KEEP_BAND_INDICES, decode_rgb_image

    bands = _stack_nested_bands(bands_row["image_bands"])
    if bands.shape[0] != 4:
        raise ValueError(f"expected 4 bands in image_bands, got {bands.shape[0]}")
    rgb = None
    if rgb_row is not None:
        rgb = np.asarray(decode_rgb_image(rgb_row["image_rgb"]).convert("RGB"), dtype=np.uint8)
    return ImageObs(
        object_id=str(bands_row["Galaxy10_DECals_index"]),
        label=str(bands_row["label_name"]),
        bands=bands[_KEEP_BAND_INDICES],
        rgb=rgb,
    )


def load_spectra(benchmark: str, label_key: str, aliases: dict | None = None, cache_dir=None) -> list[SpectrumObs]:
    from evals.data import BenchmarkDataManager

    df = BenchmarkDataManager(cache_dir=cache_dir).load_benchmark(benchmark)
    return [spectrum_from_row(row, label_key, aliases) for _, row in df.iterrows()]


def load_lightcurves() -> list[LightCurveObs]:
    from eval.datasets.lightcurve_yse import load_lightcurve_table

    table = load_lightcurve_table()
    return [lightcurve_from_row(row) for _, row in table.iterrows()]


def load_images() -> list[ImageObs]:
    from eval.datasets.image_galaxy10 import load_galaxy10_aion_bands, load_galaxy10_rgb_only

    bands = load_galaxy10_aion_bands()
    rgb = load_galaxy10_rgb_only().set_index("Galaxy10_DECals_index")
    out = []
    for _, row in bands.iterrows():
        key = row["Galaxy10_DECals_index"]
        out.append(image_from_rows(row, rgb.loc[key] if key in rgb.index else None))
    return out


def sample_per_class(
    observations: Sequence, labels: Iterable[str], n_per_class: int, seed: int,
) -> list:
    """Up to `n_per_class` objects of each label, drawn with one seeded generator in label order.

    Deterministic for a given seed and input order, and identical for every model, so all models
    are attributed on the same objects. Each class is a prefix of one seeded permutation, so a
    larger `n_per_class` extends an earlier sample instead of replacing it (a run can be grown
    and resumed). Objects whose label is not in `labels` are skipped.
    """
    rng = np.random.default_rng(seed)
    out = []
    for label in labels:
        group = [o for o in observations if o.label == label]
        order = rng.permutation(len(group))
        out.extend(group[int(i)] for i in order[: min(int(n_per_class), len(group))])
    return out


def class_counts(observations: Sequence) -> dict[str, int]:
    return pd.Series([o.label for o in observations]).value_counts().to_dict()

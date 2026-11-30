"""Occlusion windows and the perturbations that hide them (numpy only).

A window is a plain dict of coordinates so it can be written to JSON as is:

- spectra:      {"lo", "hi"}                 observed-frame wavelength range [lo, hi) in Å
- light curves: {"band", "mjd_lo", "mjd_hi"} the observations of one band in [mjd_lo, mjd_hi)
- images:       {"y0", "y1", "x0", "x1"}     a square, as fractions of the image height/width

Each `occlude_*` returns a new observation with the window hidden, or None when the window holds
nothing to hide (the runner then records NaN for it instead of a fake zero).

How each modality hides a window:

- spectra: the flux in the window is replaced by a straight line between the median flux of the
  pixels just outside it, plus noise matched to those pixels. Lines and narrow features vanish;
  the continuum level survives, so the model is not shown an artificial gap or step.
- light curves: the observations are dropped (their `use` flag is switched off), exactly as if
  they had never been taken. Every representation is rebuilt from what remains.
- images: the square is replaced by the sky level measured on the image border, plus sky noise.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from typing import Callable

import numpy as np

from eval.attribution.observations import ImageObs, LightCurveObs, SpectrumObs

MAD_TO_SIGMA = 1.4826


def window_rng(seed: int, object_id: str, index: int) -> np.random.Generator:
    """Per-window generator, stable across processes, so a rerun fills windows identically."""
    digest = hashlib.sha256(f"{seed}:{object_id}:{index}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    return float(MAD_TO_SIGMA * np.median(np.abs(values - np.median(values))))


# --- spectra ---------------------------------------------------------------------------------


def spectral_windows(wavelength: np.ndarray, width: float, stride: float, min_pixels: int = 3) -> list[dict]:
    """Windows of `width` Å every `stride` Å across the whole grid, keeping those with pixels."""
    if width <= 0 or stride <= 0:
        raise ValueError("window width and stride must be positive")
    lam = np.asarray(wavelength, dtype=float)
    if lam.size == 0:
        return []
    start, end = float(lam[0]), float(lam[-1])
    n_starts = max(1, int(np.ceil((end - start) / stride)))
    windows = []
    for k in range(n_starts):
        lo = start + k * stride
        hi = lo + width
        if k == n_starts - 1:
            hi = max(hi, end + 1e-3)  # the last window always reaches the last pixel
        if np.count_nonzero((lam >= lo) & (lam < hi)) >= min_pixels:
            windows.append({"lo": round(lo, 3), "hi": round(hi, 3)})
    return windows


def occlude_spectrum(
    obs: SpectrumObs,
    window: dict,
    *,
    flank_pixels: int = 15,
    noise: bool = True,
    rng: np.random.Generator | None = None,
) -> SpectrumObs | None:
    lam, flux = obs.wavelength, obs.flux
    idx = np.flatnonzero((lam >= window["lo"]) & (lam < window["hi"]))
    if idx.size == 0:
        return None
    i0, i1 = int(idx[0]), int(idx[-1])
    good = np.isfinite(flux) & ~np.asarray(obs.mask, dtype=bool)
    left = np.arange(max(0, i0 - flank_pixels), i0)
    right = np.arange(i1 + 1, min(lam.size, i1 + 1 + flank_pixels))
    left, right = left[good[left]], right[good[right]]

    xs, ys = [], []
    for side in (left, right):
        if side.size:
            xs.append(float(np.median(lam[side])))
            ys.append(float(np.median(flux[side])))
    if not xs:
        level = float(np.median(flux[good])) if good.any() else 0.0
        xs, ys = [float(lam[i0])], [level]

    def baseline(x: np.ndarray) -> np.ndarray:
        if len(xs) == 1:
            return np.full(x.shape, ys[0], dtype=float)
        return np.interp(x, xs, ys)

    fill = baseline(lam[idx])
    if noise and rng is not None:
        flank = np.concatenate([left, right])
        if flank.size >= 4:
            sigma = _robust_sigma(flux[flank] - baseline(lam[flank]))
            if sigma > 0:
                fill = fill + rng.normal(0.0, sigma, size=idx.size)
    new_flux = np.array(flux, copy=True)
    new_flux[idx] = fill.astype(new_flux.dtype)
    return replace(obs, flux=new_flux)


# --- light curves ----------------------------------------------------------------------------


def temporal_windows(obs: LightCurveObs, width_days: float, bands=(1, 2)) -> list[dict]:
    """Consecutive `width_days` stretches of each band, from its first to its last retained point.

    Bands are occluded separately, so a map shows which nights *and* which filter mattered.
    Stretches with no retained observation are skipped: hiding them would change nothing.
    """
    if width_days <= 0:
        raise ValueError("width_days must be positive")
    keep = np.asarray(obs.use, dtype=bool)
    out = []
    for band in bands:
        sel = keep & (obs.band_id == int(band))
        if not sel.any():
            continue
        t = obs.mjd[sel]
        t0, t1 = float(t.min()), float(t.max())
        for k in range(int(np.floor((t1 - t0) / width_days)) + 1):
            lo = t0 + k * width_days
            hi = lo + width_days
            n = int(np.count_nonzero((t >= lo) & (t < hi)))
            if n:
                out.append({"band": int(band), "mjd_lo": round(lo, 5), "mjd_hi": round(hi, 5), "n_points": n})
    return out


def occlude_lightcurve(obs: LightCurveObs, window: dict, **_ignored) -> LightCurveObs | None:
    keep = np.asarray(obs.use, dtype=bool)
    hide = keep & (obs.band_id == int(window["band"])) & (obs.mjd >= window["mjd_lo"]) & (obs.mjd < window["mjd_hi"])
    if not hide.any():
        return None
    remaining = keep & ~hide
    if not remaining.any():
        return None  # nothing left to encode; ATCAT and the renderers all refuse an empty curve
    return replace(obs, use=remaining)


# --- images ----------------------------------------------------------------------------------


def patch_windows(patch_frac: float, stride_frac: float) -> list[dict]:
    """A grid of square patches (fractions of the side) that covers the whole image."""
    if not (0 < patch_frac <= 1) or stride_frac <= 0:
        raise ValueError("need 0 < patch_frac <= 1 and stride_frac > 0")
    last = 1.0 - patch_frac
    # Evenly spaced starts from 0 to `last` inclusive, at (close to) the requested stride, so the
    # grid always ends flush with the image edge without a near-duplicate final row/column.
    n_starts = int(round(last / stride_frac)) + 1 if last > 0 else 1
    starts = [round(float(s), 6) for s in np.linspace(0.0, last, n_starts)]
    return [
        {"y0": y, "y1": round(y + patch_frac, 6), "x0": x, "x1": round(x + patch_frac, 6)}
        for y in starts
        for x in starts
    ]


def pixel_bounds(window: dict, height: int, width: int) -> tuple[int, int, int, int]:
    r0 = int(round(window["y0"] * height))
    r1 = max(r0 + 1, int(round(window["y1"] * height)))
    c0 = int(round(window["x0"] * width))
    c1 = max(c0 + 1, int(round(window["x1"] * width)))
    return r0, min(r1, height), c0, min(c1, width)


def _border_values(channel: np.ndarray, frac: float = 0.08) -> np.ndarray:
    h, w = channel.shape
    k = max(1, int(round(frac * min(h, w))))
    ring = np.ones((h, w), dtype=bool)
    ring[k:h - k, k:w - k] = False
    return channel[ring]


def occlude_image(
    obs: ImageObs,
    window: dict,
    *,
    target: str = "bands",
    noise: bool = True,
    rng: np.random.Generator | None = None,
) -> ImageObs:
    """Fill the square with sky: the border median of each channel plus border-matched noise.

    `target` picks the array the model actually consumes: "bands" (grz flux, channel-first; what
    AstroBridge encodes and what native models see rendered) or "rgb" (the paper's pre-rendered
    picture, channel-last uint8).
    """
    if target == "bands":
        arr = np.array(obs.bands, dtype=np.float32, copy=True)
        channels = [arr[c] for c in range(arr.shape[0])]
        height, width = arr.shape[1:]
    elif target == "rgb":
        if obs.rgb is None:
            raise ValueError(f"object {obs.object_id} has no pre-rendered rgb image")
        arr = np.array(obs.rgb, dtype=np.float32, copy=True)
        channels = [arr[..., c] for c in range(arr.shape[-1])]
        height, width = arr.shape[:2]
    else:
        raise ValueError(f"unknown image target {target!r}")

    r0, r1, c0, c1 = pixel_bounds(window, height, width)
    for channel in channels:
        border = _border_values(channel)
        level = float(np.median(border))
        patch = np.full((r1 - r0, c1 - c0), level, dtype=np.float32)
        if noise and rng is not None:
            sigma = _robust_sigma(border)
            if sigma > 0:
                patch = patch + rng.normal(0.0, sigma, size=patch.shape).astype(np.float32)
        channel[r0:r1, c0:c1] = patch  # views into `arr`, so this writes through

    if target == "bands":
        return replace(obs, bands=arr)
    return replace(obs, rgb=np.clip(np.rint(arr), 0, 255).astype(np.uint8))


# --- modality dispatch -----------------------------------------------------------------------


def windows_for(modality: str, obs, mcfg) -> list[dict]:
    if modality == "spectra":
        return spectral_windows(obs.wavelength, float(mcfg.window_angstrom), float(mcfg.stride_angstrom))
    if modality == "lightcurve":
        return temporal_windows(obs, float(mcfg.window_days), tuple(int(b) for b in mcfg.bands))
    if modality == "image":
        return patch_windows(float(mcfg.patch_frac), float(mcfg.stride_frac))
    raise ValueError(f"unknown modality {modality!r}")


def perturber_for(modality: str, mcfg, *, seed: int, image_target: str = "bands") -> Callable:
    """`perturb(obs, window, index) -> obs | None`, with this modality's settings bound in."""
    if modality == "spectra":
        def perturb(obs, window, index):
            return occlude_spectrum(
                obs, window, flank_pixels=int(mcfg.flank_pixels), noise=bool(mcfg.fill_noise),
                rng=window_rng(seed, obs.object_id, index),
            )
    elif modality == "lightcurve":
        def perturb(obs, window, index):
            return occlude_lightcurve(obs, window)
    elif modality == "image":
        def perturb(obs, window, index):
            return occlude_image(
                obs, window, target=image_target, noise=bool(mcfg.fill_noise),
                rng=window_rng(seed, obs.object_id, index),
            )
    else:
        raise ValueError(f"unknown modality {modality!r}")
    return perturb

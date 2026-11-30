"""Toy observations and planted-signal scorers: a known answer for the attribution pipeline.

Each planted scorer reads only one part of its input (e.g. "the flux within 40 Å of rest-frame
Mg II"), so a correct pipeline must put that model's importance there and nowhere else. The tests
use them to check the whole chain (windows -> perturbation -> scoring -> aggregation), and
scripts/22_attribution_demo.py uses them to draw the figures on a CPU without any real model.
"""
from __future__ import annotations

import numpy as np

from eval.attribution.observations import ImageObs, LightCurveObs, SpectrumObs

# (rest wavelength Å, amplitude, rest-frame sigma Å)
QUASAR_LINES = [(1549.0, 20.0, 30.0), (1908.7, 10.0, 25.0), (2798.8, 15.0, 25.0), (4861.3, 8.0, 30.0), (6564.6, 15.0, 30.0)]
GALAXY_LINES = [(3727.4, 6.0, 3.0), (4861.3, 3.0, 3.0), (5006.8, 6.0, 3.0), (6564.6, 12.0, 3.0), (6583.4, 4.0, 3.0)]


def toy_spectrum(object_id: str, label: str, z: float, *, seed: int, survey: str = "sdss",
                 lam_range=(3800.0, 9200.0), n_pixels: int = 3000) -> SpectrumObs:
    rng = np.random.default_rng(seed)
    lam = np.geomspace(*lam_range, n_pixels)
    quasar = label.upper() in {"QUASAR", "QSO"}
    flux = 10.0 * (lam / 5000.0) ** (-0.5 if quasar else 1.0)
    for rest, amp, sigma in QUASAR_LINES if quasar else GALAXY_LINES:
        centre, width = rest * (1 + z), sigma * (1 + z)
        flux = flux + amp * np.exp(-0.5 * ((lam - centre) / width) ** 2)
    flux = flux + rng.normal(0.0, 0.3, lam.size)
    return SpectrumObs(
        object_id=object_id, label=label, survey=survey, z=float(z),
        wavelength=lam.astype(np.float32), flux=flux.astype(np.float32),
        ivar=np.full(lam.size, 1 / 0.09, dtype=np.float32), mask=np.zeros(lam.size, dtype=bool),
    )


def toy_lightcurve(object_id: str, label: str, *, seed: int, n_per_band: int = 20) -> LightCurveObs:
    rng = np.random.default_rng(seed)
    decline = {"SN Ia": 25.0, "SN II": 80.0, "SN Ibc": 15.0}.get(label, 30.0)
    mjd, flux, err, band = [], [], [], []
    for b, scale in ((1, 1.0), (2, 1.2)):
        t = np.sort(rng.uniform(58000.0, 58130.0, n_per_band))
        phase = t - 58030.0
        shape = np.where(phase < 0, np.exp(phase / 8.0), np.exp(-phase / decline))
        mjd.append(t)
        flux.append(1000.0 * scale * shape + rng.normal(0.0, 20.0, t.size))
        err.append(np.full(t.size, 20.0))
        band.append(np.full(t.size, b))
    order = np.argsort(np.concatenate(mjd))
    cat = lambda xs: np.concatenate(xs)[order]  # noqa: E731
    return LightCurveObs(
        object_id=object_id, label=label, mjd=cat(mjd), flux=cat(flux), flux_err=cat(err),
        band_id=cat(band).astype(np.int64), use=np.ones(order.size, dtype=bool),
    )


def toy_image(object_id: str, label: str, *, seed: int, size: int = 96, with_rgb: bool = True) -> ImageObs:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2
    galaxy = np.exp(-(((yy - c) / 6.0) ** 2 + ((xx - c) / 10.0) ** 2) / 2)
    stars = np.zeros((size, size))
    for _ in range(3):
        sy, sx = rng.uniform(8, size - 8, 2)
        stars += np.exp(-(((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.5 ** 2)))
    bands = np.stack([amp * galaxy + 0.5 * stars for amp in (0.2, 0.35, 0.5)])
    bands = (bands + rng.normal(0.0, 0.004, bands.shape)).astype(np.float32)
    rgb = None
    if with_rgb:
        scaled = np.clip(bands[::-1].transpose(1, 2, 0) / 0.5, 0, 1)
        rgb = (255 * scaled).astype(np.uint8)
    return ImageObs(object_id=object_id, label=label, bands=bands, rgb=rgb)


class PlantedSpectrumScorer:
    """Favours candidate `favour` in proportion to the line flux near one rest wavelength."""

    def __init__(self, line_rest: float, half_width: float = 40.0, gain: float = 0.5, favour: int = -1,
                 bias: float = 0.0) -> None:
        self.line, self.half_width, self.gain = float(line_rest), float(half_width), float(gain)
        self.favour, self.bias = int(favour), float(bias)

    def score(self, observations, spec) -> np.ndarray:
        # Level of the clean copy (always first in a batch), so only the line region matters.
        reference = float(np.median(observations[0].flux))
        out = np.zeros((len(observations), len(spec.candidates)))
        for i, o in enumerate(observations):
            rest = o.wavelength / (1.0 + o.z)
            near = np.abs(rest - self.line) < self.half_width
            excess = float(np.mean(o.flux[near]) - reference) if near.any() else 0.0
            out[i, self.favour] = self.bias + self.gain * excess
        return out


class PlantedLightCurveScorer:
    """Favours candidate `favour` in proportion to the summed flux of one band near the peak."""

    def __init__(self, band: int = 2, phase_range=(-5.0, 25.0), gain: float = 2e-4, favour: int = 0,
                 bias: float = 0.0) -> None:
        self.band, self.phase_range, self.gain = int(band), tuple(phase_range), float(gain)
        self.favour, self.bias = int(favour), float(bias)

    def score(self, observations, spec) -> np.ndarray:
        peak = observations[0].peak_mjd()  # the batch's first element is always the clean copy
        out = np.zeros((len(observations), len(spec.candidates)))
        for i, o in enumerate(observations):
            phase = o.mjd - peak
            sel = o.use & (o.band_id == self.band) & (phase >= self.phase_range[0]) & (phase < self.phase_range[1])
            out[i, self.favour] = self.bias + self.gain * float(o.flux[sel].sum())
        return out


class PlantedImageScorer:
    """Favours candidate `favour` in proportion to the brightness of one region of the image."""

    def __init__(self, centre=(0.5, 0.5), radius: float = 0.12, gain: float = 40.0, target: str = "bands",
                 favour: int = 0, bias: float = 0.0) -> None:
        self.centre, self.radius, self.gain, self.target = tuple(centre), float(radius), float(gain), target
        self.favour, self.bias = int(favour), float(bias)

    def _plane(self, o) -> np.ndarray:
        return o.bands.mean(axis=0) if self.target == "bands" else o.rgb.astype(float).mean(axis=-1) / 255.0

    def score(self, observations, spec) -> np.ndarray:
        reference = float(np.median(self._plane(observations[0])))  # the clean copy's sky level
        out = np.zeros((len(observations), len(spec.candidates)))
        for i, o in enumerate(observations):
            arr = self._plane(o)
            h, w = arr.shape
            yy, xx = np.mgrid[0:h, 0:w]
            inside = np.hypot((yy + 0.5) / h - self.centre[0], (xx + 0.5) / w - self.centre[1]) < self.radius
            out[i, self.favour] = self.bias + self.gain * float(arr[inside].mean() - reference)
        return out

"""Put per-object attributions on a common axis so objects (and models) can be compared.

Each object's per-window importance is first normalised to sum to 1 ("which share of what moved
this model's answer came from each part of the input"), then spread onto a shared grid:

- spectra: rest-frame wavelength, log-spaced bins (a window covers lo/(1+z) .. hi/(1+z));
- light curves: days from the brightest sampled point, one profile per band;
- images: a G x G grid over the cutout (overlapping patches are averaged).

Averages only use objects that actually cover a bin, and the number of covering objects is
returned alongside so sparsely covered bins can be greyed out. How *much* a model reacts at all is
kept separately (`total_importance`): a model that ignores its input still yields a normalised
profile, but one made of noise, and the totals make that visible.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from eval.attribution.runner import array

# Rest-frame wavelengths (Å) of the features the spectra captions and evaluation talk about —
# the same set the captioning prompt overlays on its plots.
SPECTRAL_FEATURES = [
    ("Lyα", 1215.7),
    ("C IV", 1549.0),
    ("C III]", 1908.7),
    ("Mg II", 2798.8),
    ("[O II]", 3727.4),
    ("Ca H&K", 3950.0),
    ("Hδ", 4101.7),
    ("Hγ", 4340.5),
    ("Hβ", 4861.3),
    ("[O III]", 4983.0),
    ("Mg I b", 5175.0),
    ("Na I D", 5893.0),
    ("[O I]", 6300.3),
    ("Hα+[N II]", 6564.6),
    ("[S II]", 6723.5),
]
BAND_LABELS = {1: "g", 2: "r"}


def load_runs(root, modality: str, task: str, target: str, models: Iterable[str] | None = None) -> dict[str, list[dict]]:
    """model name -> its records, for every run under root/modality/task/target/."""
    base = Path(root) / modality / task / target
    wanted = set(models) if models else None
    runs: dict[str, list[dict]] = {}
    if not base.exists():
        return runs
    for path in sorted(base.glob("*/records.jsonl")):
        name = path.parent.name
        if wanted is not None and name not in wanted:
            continue
        with path.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if records:
            runs[name] = records
    return runs


def importance_of(record: dict) -> np.ndarray:
    return array(record["importance"])


def shares(record: dict) -> np.ndarray:
    """Per-window share of this object's total importance (NaN where a window was skipped)."""
    imp = importance_of(record)
    total = np.nansum(imp)
    if not np.isfinite(total) or total <= 0:
        return np.full(imp.shape, np.nan)
    return imp / total


def total_importance(record: dict) -> float:
    return float(np.nansum(importance_of(record)))


def _interval_overlap(lo: np.ndarray, hi: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(n_windows, n_bins) fraction of each window [lo, hi) that falls in each bin."""
    left = np.maximum(lo[:, None], edges[None, :-1])
    right = np.minimum(hi[:, None], edges[None, 1:])
    width = np.maximum(hi - lo, 1e-12)[:, None]
    return np.clip(right - left, 0.0, None) / width


def _profile(rows: list[tuple[np.ndarray, np.ndarray]], n_bins: int) -> dict:
    if not rows:
        return {"mean": np.full(n_bins, np.nan), "n_cover": np.zeros(n_bins, dtype=int)}
    values = np.stack([r[0] for r in rows])
    covered = np.stack([r[1] for r in rows])
    n_cover = covered.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_cover > 0, np.where(covered, values, 0.0).sum(axis=0) / n_cover, np.nan)
    return {"mean": mean, "n_cover": n_cover}


# --- spectra ---------------------------------------------------------------------------------


def rest_edges(lo: float, hi: float, n_bins: int) -> np.ndarray:
    return np.geomspace(lo, hi, n_bins + 1)


def spectrum_windows_rest(record: dict) -> tuple[np.ndarray, np.ndarray]:
    z = float(record["meta"]["z"])
    lo = np.array([w["lo"] for w in record["windows"]], dtype=float) / (1.0 + z)
    hi = np.array([w["hi"] for w in record["windows"]], dtype=float) / (1.0 + z)
    return lo, hi


def spectra_object_profile(record: dict, edges: np.ndarray, *, frame: str = "rest", signed: bool = False):
    if frame == "rest":
        lo, hi = spectrum_windows_rest(record)
    else:
        lo = np.array([w["lo"] for w in record["windows"]], dtype=float)
        hi = np.array([w["hi"] for w in record["windows"]], dtype=float)
    values = array(record["delta"]) if signed else shares(record)
    finite = np.isfinite(values)
    overlap = _interval_overlap(np.log(lo[finite]), np.log(hi[finite]), np.log(edges))
    density = (overlap * values[finite][:, None]).sum(axis=0)
    covered = overlap.sum(axis=0) > 0
    return density, covered


def spectra_profile(records: list[dict], edges: np.ndarray, *, frame: str = "rest") -> dict:
    rows = [spectra_object_profile(r, edges, frame=frame) for r in records if np.isfinite(shares(r)).any()]
    return _profile(rows, len(edges) - 1)


def line_window_flags(record: dict, half_width: float = 30.0) -> np.ndarray:
    """True for windows that contain (rest frame, ±half_width Å) any SPECTRAL_FEATURES line."""
    lo, hi = spectrum_windows_rest(record)
    flags = np.zeros(lo.shape, dtype=bool)
    for _name, wav in SPECTRAL_FEATURES:
        flags |= (lo <= wav + half_width) & (hi >= wav - half_width)
    return flags


def line_enrichment(record: dict, half_width: float = 30.0) -> float:
    """Share of importance in line windows divided by the share of windows that are line windows.

    1 = no preference; 3 = line windows carry three times their fair share.
    """
    s = shares(record)
    finite = np.isfinite(s)
    flags = line_window_flags(record, half_width)[finite]
    if not flags.any() or flags.all():
        return float("nan")
    return float(s[finite][flags].sum() / flags.mean())


# --- light curves ----------------------------------------------------------------------------


def phase_edges(lo: float, hi: float, width: float) -> np.ndarray:
    return np.arange(lo, hi + 0.5 * width, width)


def lightcurve_object_profile(record: dict, edges: np.ndarray, band: int, *, signed: bool = False):
    peak = float(record["meta"]["peak_mjd"])
    windows = record["windows"]
    sel = np.array([int(w["band"]) == int(band) for w in windows], dtype=bool)
    values = array(record["delta"]) if signed else shares(record)
    lo = np.array([w["mjd_lo"] for w in windows], dtype=float) - peak
    hi = np.array([w["mjd_hi"] for w in windows], dtype=float) - peak
    keep = sel & np.isfinite(values)
    overlap = _interval_overlap(lo[keep], hi[keep], edges)
    return (overlap * values[keep][:, None]).sum(axis=0), overlap.sum(axis=0) > 0


def lightcurve_profiles(records: list[dict], edges: np.ndarray, bands=(1, 2)) -> dict[int, dict]:
    usable = [r for r in records if np.isfinite(shares(r)).any()]
    return {
        int(b): _profile([lightcurve_object_profile(r, edges, b) for r in usable], len(edges) - 1)
        for b in bands
    }


def lightcurve_split(record: dict) -> dict:
    """Share of importance before the peak and in the g band."""
    s = shares(record)
    finite = np.isfinite(s)
    peak = float(record["meta"]["peak_mjd"])
    centre = np.array([(w["mjd_lo"] + w["mjd_hi"]) / 2 for w in record["windows"]], dtype=float) - peak
    band = np.array([int(w["band"]) for w in record["windows"]])
    if not finite.any():
        return {"share_pre_peak": float("nan"), "share_g": float("nan")}
    return {
        "share_pre_peak": float(s[finite & (centre < 0)].sum()),
        "share_g": float(s[finite & (band == 1)].sum()),
    }


# --- images ----------------------------------------------------------------------------------


def image_object_map(record: dict, grid: int, *, signed: bool = False) -> np.ndarray:
    """(grid, grid) map: each cell averages the windows covering it; unsigned maps sum to 1."""
    values = array(record["delta"]) if signed else importance_of(record)
    centres = (np.arange(grid) + 0.5) / grid
    acc = np.zeros((grid, grid))
    cnt = np.zeros((grid, grid))
    for w, v in zip(record["windows"], values):
        if not np.isfinite(v):
            continue
        rows = (centres >= w["y0"]) & (centres < w["y1"])
        cols = (centres >= w["x0"]) & (centres < w["x1"])
        acc[np.ix_(rows, cols)] += v
        cnt[np.ix_(rows, cols)] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, acc / cnt, np.nan)
    if signed:
        return out
    total = np.nansum(out)
    return out / total if total > 0 else out


def image_mean_map(records: list[dict], grid: int) -> np.ndarray:
    maps = [image_object_map(r, grid) for r in records]
    maps = [m for m in maps if np.isfinite(m).any() and np.nansum(m) > 0]
    if not maps:
        return np.full((grid, grid), np.nan)
    return np.nanmean(np.stack(maps), axis=0)


def _radii(grid: int) -> np.ndarray:
    centres = (np.arange(grid) + 0.5) / grid - 0.5
    return np.hypot(centres[:, None], centres[None, :])


def radial_profile(mean_map: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Importance vs distance from the image centre, relative to a uniform map (= 1)."""
    grid = mean_map.shape[0]
    r = _radii(grid)
    edges = np.linspace(0.0, 0.5, n_bins + 1)  # stop at the inscribed circle: corners are partial rings
    uniform = 1.0 / (grid * grid)
    values = np.full(n_bins, np.nan)
    for i in range(n_bins):
        ring = (r >= edges[i]) & (r < edges[i + 1]) & np.isfinite(mean_map)
        if ring.any():
            values[i] = float(mean_map[ring].mean() / uniform)
    return 0.5 * (edges[:-1] + edges[1:]), values


def central_enrichment(record: dict, grid: int, radius: float = 0.2) -> float:
    """Share of importance within `radius` (fraction of the side) of the centre / that area's share."""
    m = image_object_map(record, grid)
    if not np.isfinite(m).any() or np.nansum(m) <= 0:
        return float("nan")
    inside = _radii(grid) < radius
    return float(np.nansum(m[inside]) / inside.mean())


# --- summary ---------------------------------------------------------------------------------


def summary_rows(runs: dict[str, list[dict]], modality: str, *, grid: int = 48) -> list[dict]:
    rows = []
    for model, records in runs.items():
        by_label = defaultdict(list)
        for r in records:
            by_label[r["label"]].append(r)
        order = [lab for lab in records[0]["spec"]["labels"] if lab in by_label]
        order += sorted(set(by_label) - set(order))
        groups = {"all": records, **{lab: by_label[lab] for lab in order}}
        for group, recs in groups.items():
            row = {"model": model, "group": group, "n_objects": len(recs)}
            labelled = [r for r in recs if r.get("predicted_label") is not None]
            if labelled:
                row["accuracy"] = float(np.mean([r["predicted_label"] == r["label"] for r in labelled]))
                p_true = []
                for r in labelled:
                    labels = r["spec"]["labels"]
                    if r["label"] in labels:
                        p_true.append(r["clean_probs"][labels.index(r["label"])])
                row["mean_p_true"] = float(np.mean(p_true)) if p_true else float("nan")
            row["median_total_importance"] = _nanmedian(total_importance(r) for r in recs)
            row["median_clean_spread"] = _nanmedian(r["clean_spread"] for r in recs)
            if modality == "spectra":
                row["line_enrichment"] = _nanmedian(line_enrichment(r) for r in recs)
            elif modality == "lightcurve":
                splits = [lightcurve_split(r) for r in recs]
                row["share_pre_peak"] = _nanmedian(s["share_pre_peak"] for s in splits)
                row["share_g"] = _nanmedian(s["share_g"] for s in splits)
            elif modality == "image":
                row["central_enrichment"] = _nanmedian(central_enrichment(r, grid) for r in recs)
            rows.append(row)
    return rows


def _nanmedian(values) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")

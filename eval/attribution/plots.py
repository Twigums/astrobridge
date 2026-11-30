"""Figures for the occlusion study.

Colour rules (fixed across every figure):
- unsigned importance ("where does the model look") uses one sequential blue ramp, light = little;
- signed effects (evidence for / against the explained class) use a blue <-> red diverging ramp
  with a neutral grey midpoint: red = hiding this part lowered the model's belief in the class it
  chose (evidence for), blue = hiding it raised that belief (evidence against);
- a model keeps the same colour wherever it appears as a line (its configured `color_slot`); table
  views share their plot sibling's hue and are drawn dashed;
- cells with too little coverage are a flat light grey.

Per-object examples scale every model to its own largest effect on that object (the value is
printed beside it), so each model's pattern is visible even when models differ a lot in how much
they react; the heatmaps' "total sensitivity" panel carries the magnitudes. Every figure with
numbers behind it is written next to a CSV of those numbers.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
import numpy as np  # noqa: E402

from eval.attribution import aggregate as agg  # noqa: E402
from eval.attribution.runner import array  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MISSING = "#e2e2e2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
DIV_STEPS = ["#0f4a96", "#2370cd", "#6aabf1", "#b6d5f8", "#efefef", "#f7c6c5", "#f28b8b", "#e04546", "#a32426"]
SEQ_CMAP = LinearSegmentedColormap.from_list("attribution_seq", SEQ_STEPS)
DIV_CMAP = LinearSegmentedColormap.from_list("attribution_div", DIV_STEPS)
UNIT = Normalize(vmin=-1.0, vmax=1.0)
BAND_STYLE = {1: {"color": SLOTS[0], "marker": "o", "name": "g"}, 2: {"color": SLOTS[1], "marker": "s", "name": "r"}}
# Labels drawn above the spectra heatmaps; close pairs are merged so they never overlap.
TOP_FEATURES = [("Lyα", 1215.7), ("C IV", 1549.0), ("C III]", 1908.7), ("Mg II", 2798.8), ("[O II]", 3727.4),
                ("Ca H&K", 3950.0), ("Hβ+[O III]", 4934.0), ("Na I D", 5893.0), ("Hα+[N II]", 6564.6)]
# Where the hairlines go in per-object spectra: every line behind the labels above.
FEATURE_HAIRLINES = [1215.7, 1549.0, 1908.7, 2798.8, 3727.4, 3950.0, 4861.3, 5006.8, 5893.0, 6564.6]
SIGNED_NOTE = ("Red: hiding this part lowers the model's belief in the class it chose (evidence for it). "
               "Blue: raises it. Each row is scaled to its own largest |Δ log p|, printed beside it.")

RC = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "text.color": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


@dataclass(frozen=True)
class ModelStyle:
    name: str
    label: str
    color: str
    dashed: bool


def model_styles(acfg, names) -> dict[str, ModelStyle]:
    """Styles for `names`, in config order (so colours and row order never depend on the subset)."""
    configured = list(acfg.models.keys()) if acfg is not None else []
    ordered = [n for n in configured if n in names] + sorted(n for n in names if n not in configured)
    styles = {}
    for i, name in enumerate(ordered):
        mc = acfg.models[name] if acfg is not None and name in acfg.models else None
        slot = int(mc.get("color_slot", i + 1)) if mc is not None else i + 1
        styles[name] = ModelStyle(
            name=name,
            label=str(mc.get("display_name", name)) if mc is not None else name,
            color=SLOTS[(slot - 1) % len(SLOTS)],
            dashed=mc is not None and str(mc.get("view", "")) == "table",
        )
    return styles


def _wrap(text: str, width_in: float, fontsize: float, bold: bool = False) -> str:
    """Wrap figure-level text to the figure width (approximate character widths for the UI sans)."""
    chars = int(width_in * 72 / (fontsize * (0.62 if bold else 0.55)))
    return "\n".join(textwrap.fill(part, max(chars, 20)) for part in text.split("\n"))


def _title(fig, text: str) -> None:
    width = fig.get_figwidth()
    fig.suptitle(_wrap(text, width, 12, bold=True), x=0.01, ha="left", fontsize=12, fontweight="bold")


def _note(fig, text: str) -> None:
    fig.supxlabel(_wrap(text, fig.get_figwidth(), 8), fontsize=8, color=INK_2)


def _figure(width: float, height: float):
    fig = plt.figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.04, wspace=0.03)
    return fig


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _bad(cmap, colour: str):
    return cmap.with_extremes(bad=colour)


def _row_normalise(mat: np.ndarray) -> np.ndarray:
    peak = np.max(np.where(np.isfinite(mat), mat, -np.inf), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(peak) & (peak > 0), mat / peak, np.nan)


def _abs_max(values) -> float:
    values = np.abs(np.asarray(values, dtype=float))
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else 0.0


def _models_in(styles, runs) -> list[str]:
    return [m for m in styles if m in runs]


def _label_order(runs, models) -> list[str]:
    """Classes in the order the scoring spec lists them (e.g. SN Ia, SN II, SN Ibc)."""
    present = {r["label"] for m in models for r in runs[m]}
    order: list[str] = []
    for m in models:
        for label in runs[m][0]["spec"]["labels"]:
            if label in present and label not in order:
                order.append(label)
    return order + sorted(present - set(order))


def _pred_text(record: dict) -> str:
    if record.get("predicted_label") is None:
        return ""
    labels = record["spec"]["labels"]
    p = record["clean_probs"][labels.index(record["predicted_label"])]
    return f"says {record['predicted_label']} ({p:.2f})"


def _fmt(value: float) -> str:
    return f"{value:.2g}" if value else "0"


def _decade(value: float, _pos=None) -> str:
    exponent = int(round(np.log10(value)))
    return f"$10^{{{exponent}}}$" if exponent not in (0, 1) else f"{value:g}"


def pick_examples(runs: dict[str, list[dict]], per_class: int = 2) -> list[str]:
    """Object ids present for every model, `per_class` of each label, in record order."""
    if not runs:
        return []
    common = set.intersection(*[{r["object_id"] for r in recs} for recs in runs.values()])
    first = next(iter(runs.values()))
    chosen, counts = [], {}
    for r in first:
        if r["object_id"] in common and counts.get(r["label"], 0) < per_class:
            chosen.append(r["object_id"])
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    return chosen


def _sensitivity_axis(ax, values, ypos, *, title: str | None) -> None:
    """Dot per model: median total importance (log axis; 'none' when a model never reacted)."""
    values = np.asarray(values, dtype=float)
    ypos = np.asarray(ypos, dtype=float)
    ok = np.isfinite(values) & (values > 0)
    ax.scatter(values[ok], ypos[ok], s=36, color=INK, zorder=3, linewidths=0, clip_on=False)
    if ok.any():
        ax.set_xscale("log")
        lo = 10 ** np.floor(np.log10(values[ok].min()))
        hi = 10 ** np.ceil(np.log10(values[ok].max()))
        ax.set_xlim(lo, hi if hi > lo else lo * 10)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(_decade))
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for y in ypos[~ok]:
        ax.text(0.02, y, "none", transform=trans, va="center", fontsize=7, color=INK_2)
    ax.grid(axis="x")
    ax.tick_params(labelleft=False, left=False)
    ax.spines["left"].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=8, fontweight="normal", color=INK_2)


def _segments(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Cell edges for windows given in order: midpoints between neighbouring window centres."""
    centres = 0.5 * (lo + hi)
    if centres.size == 1:
        return np.array([lo[0], hi[0]])
    mids = 0.5 * (centres[1:] + centres[:-1])
    return np.concatenate([[lo[0]], mids, [hi[-1]]])


def _strip(ax, edges, values) -> float:
    """One row of signed effects, scaled to its own largest |Δ|; returns that scale."""
    values = np.asarray(values, dtype=float)
    scale = _abs_max(values)
    scaled = values / scale if scale > 0 else values
    ax.pcolormesh(edges, [0, 1], np.ma.masked_invalid(scaled[None, :]), cmap=_bad(DIV_CMAP, "white"), norm=UNIT,
                  shading="flat", rasterized=True)
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.text(1.004, 0.5, f"{_fmt(scale)}", transform=ax.transAxes, fontsize=7, va="center", color=INK_2)
    return scale


def _signed_colorbar(fig, cax) -> None:
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=UNIT, cmap=DIV_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([-1, 0, 1], labels=["against (−max)", "0", "for (+max)"])
    cb.ax.tick_params(labelsize=7)


# --- spectra ---------------------------------------------------------------------------------


def spectra_heatmap(runs, styles, *, edges, min_coverage: int, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    labels = _label_order(runs, models)
    n_m, n_b = len(models), len(edges) - 1
    heights = [0.34 * n_m + 0.5 for _ in labels]
    table = []
    with plt.rc_context(RC):
        fig = _figure(11.5, sum(heights) + 1.25 * len(labels) + 0.9)
        gs = fig.add_gridspec(len(labels) + 1, 2, height_ratios=heights + [0.1], width_ratios=[5.4, 1.3])
        mesh = None
        for p, label in enumerate(labels):
            ax = fig.add_subplot(gs[p, 0])
            axs = fig.add_subplot(gs[p, 1], sharey=ax)
            mat = np.full((n_m, n_b), np.nan)
            cover = np.zeros((n_m, n_b), dtype=int)
            sens, n_obj, silent = [], [], []
            for i, m in enumerate(models):
                recs = [r for r in runs[m] if r["label"] == label]
                prof = agg.spectra_profile(recs, edges)
                mat[i], cover[i] = prof["mean"], prof["n_cover"]
                totals = [agg.total_importance(r) for r in recs]
                sens.append(float(np.median(totals)) if recs else np.nan)
                n_obj.append(len(recs))
                silent.append(bool(recs) and max(totals) <= 0)
                for b in range(n_b):
                    table.append({"class": label, "model": m, "rest_lo_A": round(float(edges[b]), 2),
                                  "rest_hi_A": round(float(edges[b + 1]), 2), "mean_share": mat[i, b],
                                  "n_objects_covering": int(cover[i, b])})
            shown = _row_normalise(np.where(cover >= min_coverage, mat, np.nan))
            mesh = ax.pcolormesh(edges, np.arange(n_m + 1), np.ma.masked_invalid(shown), cmap=_bad(SEQ_CMAP, MISSING),
                                 vmin=0, vmax=1, shading="flat", rasterized=True)
            for i, flag in enumerate(silent):
                if flag:
                    ax.text(np.sqrt(edges[0] * edges[-1]), i + 0.5, "no response on these objects", ha="center",
                            va="center", fontsize=7, color=INK_2)
            ax.set_xscale("log")
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(n_m, 0)
            ax.set_yticks(np.arange(n_m) + 0.5, [styles[m].label for m in models])
            ax.tick_params(axis="y", length=0)
            ticks = [t for t in (1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000) if edges[0] <= t <= edges[-1]]
            ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            top = ax.secondary_xaxis("top")
            feats = [(n, w) for n, w in TOP_FEATURES if edges[0] <= w <= edges[-1]]
            top.set_xticks([w for _, w in feats], [n for n, _ in feats], rotation=90, fontsize=7)
            top.xaxis.set_minor_locator(NullLocator())
            top.tick_params(length=3, color=AXIS)
            top.spines["top"].set_visible(False)
            n_text = ", ".join(sorted({str(n) for n in n_obj}))
            ax.set_title(f"{label}   (n = {n_text} per model)", loc="left")
            if p == len(labels) - 1:
                ax.set_xlabel("Rest-frame wavelength (Å)")
            _sensitivity_axis(axs, sens, np.arange(n_m) + 0.5, title="Total sensitivity (median Σ KL)" if p == 0 else None)
        cax = fig.add_subplot(gs[-1, 0])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
        cb.set_label(f"Importance, scaled to each row's maximum   (grey: fewer than {min_coverage} objects cover that wavelength)")
        cb.outline.set_visible(False)
        _title(fig, title)
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


def spectra_examples(runs, styles, *, object_ids, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    by_model = {m: {r["object_id"]: r for r in runs[m]} for m in models}
    blocks = []
    for oid in object_ids:
        rows = [m for m in models if oid in by_model[m]]
        if rows:
            blocks.append((oid, by_model[rows[0]][oid], rows))
    if not blocks:
        return []
    table = []
    with plt.rc_context(RC):
        heights = [1.45 + 0.34 * len(rows) for _, _, rows in blocks]
        fig = _figure(11.5, sum(heights) + 0.75 * len(blocks) + 0.8)
        outer = fig.add_gridspec(len(blocks) + 1, 1, height_ratios=heights + [0.08])
        for b, (oid, ref, rows) in enumerate(blocks):
            inner = outer[b].subgridspec(1 + len(rows), 1, height_ratios=[1.45] + [0.34] * len(rows))
            ax0 = fig.add_subplot(inner[0])
            lam = np.asarray(ref["plot"].get("wavelength", []), dtype=float)
            flux = np.asarray(ref["plot"].get("flux", []), dtype=float)
            ax0.plot(lam, flux, color=INK_2, lw=0.6)
            if flux.size:
                lo, hi = np.nanpercentile(flux, [0.5, 99.5])
                pad = 0.08 * (hi - lo if hi > lo else 1.0)
                ax0.set_ylim(lo - pad, hi + pad)
            z = float(ref["meta"].get("z", 0.0))
            x_lo = min(w["lo"] for w in ref["windows"])
            x_hi = max(w["hi"] for w in ref["windows"])
            ax0.set_xlim(x_lo, x_hi)
            feats = [(n, w * (1 + z)) for n, w in TOP_FEATURES if x_lo <= w * (1 + z) <= x_hi]
            for rest in FEATURE_HAIRLINES:
                if x_lo <= rest * (1 + z) <= x_hi:
                    ax0.axvline(rest * (1 + z), color=AXIS, lw=0.6, zorder=0)
            top = ax0.secondary_xaxis("top")
            top.set_xticks([w for _, w in feats], [n for n, _ in feats], rotation=90, fontsize=7)
            top.xaxis.set_minor_locator(NullLocator())
            top.tick_params(length=0)
            top.spines["top"].set_visible(False)
            ax0.set_ylabel("Flux")
            ax0.tick_params(labelbottom=False)
            ax0.set_title(f"{ref['label']}  ·  z = {z:.3f}  ·  object {oid}", loc="left")
            for j, m in enumerate(rows):
                rec = by_model[m][oid]
                ax = fig.add_subplot(inner[1 + j], sharex=ax0)
                lo_w = np.array([w["lo"] for w in rec["windows"]], dtype=float)
                hi_w = np.array([w["hi"] for w in rec["windows"]], dtype=float)
                scale = _strip(ax, _segments(lo_w, hi_w), array(rec["delta"]))
                ax.set_ylabel(f"{styles[m].label}\n{_pred_text(rec)}", rotation=0, ha="right", va="center", fontsize=7.5,
                              color=INK)
                last = j == len(rows) - 1
                ax.tick_params(labelbottom=last, length=3 if last else 0)
                table.append({"object_id": oid, "model": m, "max_abs_delta": scale, "clean_spread": rec["clean_spread"]})
            ax.set_xlabel("Observed wavelength (Å)")
        cax = fig.add_subplot(outer[-1])
        _signed_colorbar(fig, cax)
        _title(fig, title)
        _note(fig, SIGNED_NOTE)
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


# --- light curves ----------------------------------------------------------------------------


def lightcurve_heatmap(runs, styles, *, edges, bands, min_coverage: int, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    labels = _label_order(runs, models)
    rows = [(m, b) for m in models for b in bands]
    n_r, n_b = len(rows), len(edges) - 1
    heights = [0.26 * n_r + 0.45 for _ in labels]
    table = []
    with plt.rc_context(RC):
        fig = _figure(11.5, sum(heights) + 0.75 * len(labels) + 1.0)
        gs = fig.add_gridspec(len(labels) + 1, 2, height_ratios=heights + [0.08], width_ratios=[5.4, 1.3])
        mesh = None
        for p, label in enumerate(labels):
            ax = fig.add_subplot(gs[p, 0])
            axs = fig.add_subplot(gs[p, 1], sharey=ax)
            mat = np.full((n_r, n_b), np.nan)
            cover = np.zeros((n_r, n_b), dtype=int)
            sens, n_obj = [], []
            for i, m in enumerate(models):
                recs = [r for r in runs[m] if r["label"] == label]
                profs = agg.lightcurve_profiles(recs, edges, bands)
                for k, band in enumerate(bands):
                    row = i * len(bands) + k
                    mat[row], cover[row] = profs[int(band)]["mean"], profs[int(band)]["n_cover"]
                    for j in range(n_b):
                        table.append({"class": label, "model": m, "band": agg.BAND_LABELS.get(int(band), band),
                                      "phase_lo_d": float(edges[j]), "phase_hi_d": float(edges[j + 1]),
                                      "mean_share": mat[row, j], "n_objects_covering": int(cover[row, j])})
                sens.append(float(np.median([agg.total_importance(r) for r in recs])) if recs else np.nan)
                n_obj.append(len(recs))
            # One normalisation per model (both bands together) so g and r stay comparable.
            shown = np.where(cover >= min_coverage, mat, np.nan)
            for i in range(len(models)):
                block = shown[i * len(bands):(i + 1) * len(bands)]
                peak = np.max(np.where(np.isfinite(block), block, -np.inf))
                shown[i * len(bands):(i + 1) * len(bands)] = block / peak if np.isfinite(peak) and peak > 0 else np.nan
            mesh = ax.pcolormesh(edges, np.arange(n_r + 1), np.ma.masked_invalid(shown), cmap=_bad(SEQ_CMAP, MISSING),
                                 vmin=0, vmax=1, shading="flat", rasterized=True)
            ax.axvline(0.0, color=INK, lw=0.8)
            ax.set_ylim(n_r, 0)
            ax.set_yticks(np.arange(n_r) + 0.5, [f"{styles[m].label} · {agg.BAND_LABELS.get(int(b), b)}" for m, b in rows])
            for i in range(1, len(models)):
                ax.axhline(i * len(bands), color="white", lw=2)
            ax.tick_params(axis="y", length=0)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            n_text = ", ".join(sorted({str(n) for n in n_obj}))
            ax.set_title(f"{label}   (n = {n_text} per model)", loc="left")
            if p == len(labels) - 1:
                ax.set_xlabel("Days from the brightest sampled point (peak = black line)")
            ypos = [i * len(bands) + len(bands) / 2 for i in range(len(models))]
            _sensitivity_axis(axs, sens, ypos, title="Total sensitivity (median Σ KL)" if p == 0 else None)
        cax = fig.add_subplot(gs[-1, 0])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
        cb.set_label(f"Importance, scaled to each model's maximum over both bands   (grey: fewer than {min_coverage} objects observed then)")
        cb.outline.set_visible(False)
        _title(fig, title)
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


def lightcurve_examples(runs, styles, *, object_ids, bands, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    by_model = {m: {r["object_id"]: r for r in runs[m]} for m in models}
    blocks = []
    for oid in object_ids:
        rows = [m for m in models if oid in by_model[m]]
        if rows:
            blocks.append((oid, by_model[rows[0]][oid], rows))
    if not blocks:
        return []
    table = []
    with plt.rc_context(RC):
        n_strips = [len(rows) * len(bands) for _, _, rows in blocks]
        heights = [1.5 + 0.3 * n for n in n_strips]
        fig = _figure(11.5, sum(heights) + 0.7 * len(blocks) + 0.8)
        outer = fig.add_gridspec(len(blocks) + 1, 1, height_ratios=heights + [0.08])
        for b, (oid, ref, rows) in enumerate(blocks):
            n = len(rows) * len(bands)
            inner = outer[b].subgridspec(1 + n, 1, height_ratios=[1.5] + [0.3] * n)
            ax0 = fig.add_subplot(inner[0])
            peak = float(ref["meta"]["peak_mjd"])
            pl = ref["plot"]
            mjd = np.asarray(pl.get("mjd", []), dtype=float)
            band_ids = np.asarray(pl.get("band_id", []), dtype=int)
            for band in bands:
                sel = band_ids == int(band)
                style = BAND_STYLE.get(int(band), {"color": INK, "marker": "o", "name": str(band)})
                ax0.errorbar(mjd[sel] - peak, np.asarray(pl["flux"], dtype=float)[sel],
                             yerr=np.asarray(pl["flux_err"], dtype=float)[sel], fmt=style["marker"], ms=4,
                             color=style["color"], ecolor=GRID, elinewidth=0.8, capsize=0, label=f"{style['name']} band")
            ax0.axvline(0.0, color=INK, lw=0.8)
            ax0.legend(loc="upper right", fontsize=8, handletextpad=0.2)
            ax0.set_ylabel("Flux")
            ax0.tick_params(labelbottom=False)
            ax0.set_title(f"{ref['label']}  ·  object {oid}", loc="left")
            k = 0
            for m in rows:
                rec = by_model[m][oid]
                values = array(rec["delta"])
                for band in bands:
                    ax = fig.add_subplot(inner[1 + k], sharex=ax0)
                    sel = np.array([int(w["band"]) == int(band) for w in rec["windows"]], dtype=bool)
                    scale = 0.0
                    if sel.any():
                        lo = np.array([w["mjd_lo"] for w in rec["windows"]], dtype=float)[sel] - peak
                        hi = np.array([w["mjd_hi"] for w in rec["windows"]], dtype=float)[sel] - peak
                        order = np.argsort(lo)
                        scale = _strip(ax, _segments(lo[order], hi[order]), values[sel][order])
                    else:
                        ax.set_yticks([])
                    ax.axvline(0.0, color=INK, lw=0.6)
                    band_name = agg.BAND_LABELS.get(int(band), band)
                    label = f"{styles[m].label} · {band_name}"
                    if band == bands[0] and _pred_text(rec):
                        label += f"\n{_pred_text(rec)}"
                    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5, color=INK)
                    last = k == n - 1
                    ax.tick_params(labelbottom=last, length=3 if last else 0)
                    table.append({"object_id": oid, "model": m, "band": band_name, "max_abs_delta": scale,
                                  "clean_spread": rec["clean_spread"]})
                    k += 1
            ax.set_xlabel("Days from the brightest sampled point")
        cax = fig.add_subplot(outer[-1])
        _signed_colorbar(fig, cax)
        _title(fig, title)
        _note(fig, "Each strip hides one band's observations, a few nights at a time. " + SIGNED_NOTE)
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


# --- images ----------------------------------------------------------------------------------


def _thumbnail(record: dict) -> np.ndarray | None:
    thumb = record.get("plot", {}).get("thumbnail")
    return None if thumb is None else np.asarray(thumb, dtype=np.uint8)


def _grey(img: np.ndarray) -> np.ndarray:
    return img[..., :3].astype(float).mean(axis=-1) / 255.0


def _overlay(ax, thumb, signed_map) -> float:
    """Signed map over the model's own (greyed) input; opacity grows with |effect|."""
    if thumb is not None:
        ax.imshow(_grey(thumb), cmap="gray", vmin=0, vmax=1, extent=[0, 1, 1, 0])
    scale = _abs_max(signed_map)
    scaled = signed_map / scale if scale > 0 else np.zeros_like(signed_map)
    rgba = DIV_CMAP(UNIT(np.nan_to_num(scaled)))
    rgba[..., 3] = np.where(np.isfinite(scaled), 0.9 * np.clip(np.abs(scaled), 0, 1) ** 0.7, 0.0)
    ax.imshow(rgba, extent=[0, 1, 1, 0], interpolation="nearest")
    return scale


def _clean_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def image_examples(runs, styles, *, object_ids, grid: int, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    by_model = {m: {r["object_id"]: r for r in runs[m]} for m in models}
    oids = [o for o in object_ids if any(o in by_model[m] for m in models)]
    if not oids:
        return []
    table = []
    with plt.rc_context(RC):
        fig = _figure(1.9 * (1 + len(models)) + 1.2, 2.15 * len(oids) + 1.3)
        gs = fig.add_gridspec(len(oids) + 1, 1 + len(models), height_ratios=[1.0] * len(oids) + [0.06])
        for i, oid in enumerate(oids):
            recs = {m: by_model[m][oid] for m in models if oid in by_model[m]}
            ref = next(iter(recs.values()))
            ax = fig.add_subplot(gs[i, 0])
            thumb = _thumbnail(ref)
            if thumb is not None:
                ax.imshow(thumb, extent=[0, 1, 1, 0])
            _clean_axes(ax)
            ax.set_ylabel(f"{textwrap.fill(ref['label'], 18)}\nobject {oid}", fontsize=7.5, color=INK, rotation=0,
                          ha="right", va="center")
            if i == 0:
                ax.set_title("Input", fontsize=9)
            for j, m in enumerate(models):
                ax = fig.add_subplot(gs[i, 1 + j])
                _clean_axes(ax)
                if i == 0:
                    ax.set_title(textwrap.fill(styles[m].label, 20), fontsize=8.5)
                if m not in recs:
                    continue
                scale = _overlay(ax, _thumbnail(recs[m]), agg.image_object_map(recs[m], grid, signed=True))
                ax.set_xlabel(f"{_pred_text(recs[m])}\nmax |Δ| {_fmt(scale)}", fontsize=6.5, color=INK_2)
                table.append({"object_id": oid, "model": m, "max_abs_delta": scale, "clean_spread": recs[m]["clean_spread"]})
        cax = fig.add_subplot(gs[-1, 1:])
        _signed_colorbar(fig, cax)
        _title(fig, title)
        _note(fig, SIGNED_NOTE.replace("Each row", "Each panel"))
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


def image_mean_maps(runs, styles, *, grid: int, out_path: Path, title: str) -> list[dict]:
    models = _models_in(styles, runs)
    maps = {m: agg.image_mean_map(runs[m], grid) for m in models}
    rel = {m: maps[m] * grid * grid for m in models}  # 1 = uniform
    finite = [np.nanmax(v) for v in rel.values() if np.isfinite(v).any()]
    vmax = max(finite) if finite else 1.0
    table = []
    with plt.rc_context(RC):
        fig = _figure(2.4 * len(models) + 4.2, 3.6)
        gs = fig.add_gridspec(2, len(models) + 1, height_ratios=[1.0, 0.06], width_ratios=[1.0] * len(models) + [1.7])
        image = None
        for j, m in enumerate(models):
            ax = fig.add_subplot(gs[0, j])
            image = ax.imshow(np.ma.masked_invalid(rel[m]), cmap=SEQ_CMAP, vmin=0, vmax=vmax, extent=[0, 1, 1, 0],
                              interpolation="nearest")
            ax.set_title(f"{textwrap.fill(styles[m].label, 20)}\n(n = {len(runs[m])})", fontsize=8.5)
            _clean_axes(ax)
        ax = fig.add_subplot(gs[:, -1])
        for m in models:
            r, v = agg.radial_profile(maps[m])
            st = styles[m]
            ax.plot(r, v, color=st.color, lw=2, ls="--" if st.dashed else "-", label=st.label)
            for rr, vv in zip(r, v):
                table.append({"model": m, "radius_frac": round(float(rr), 4), "importance_vs_uniform": float(vv)})
        ax.axhline(1.0, color=AXIS, lw=0.8)
        ax.text(0.005, 1.0, "uniform", color=INK_2, fontsize=7, ha="left", va="bottom")
        ax.set_xlim(0, 0.5)
        ax.set_xlabel("Distance from the image centre (fraction of side)")
        ax.set_ylabel("Importance relative to uniform")
        ax.grid(axis="y")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_title("Radial profile", loc="left", fontsize=9)
        if image is not None:
            cax = fig.add_subplot(gs[1, : len(models)])
            cb = fig.colorbar(image, cax=cax, orientation="horizontal")
            cb.outline.set_visible(False)
            cb.set_label("Mean importance relative to uniform (1 = an average cell)", fontsize=8)
        _title(fig, title)
        _save(fig, out_path)
    write_csv(out_path.with_suffix(".csv"), table)
    return table


# --- summaries -------------------------------------------------------------------------------


SUMMARY_METRICS = {
    "spectra": [("accuracy", "Forced-choice accuracy", (0.0, 1.0), None),
                ("line_enrichment", "Line-window enrichment\n(importance share ÷ window share; 1 = none)", None, 1.0)],
    "lightcurve": [("accuracy", "Forced-choice accuracy", (0.0, 1.0), None),
                   ("share_pre_peak", "Share of importance\nbefore the peak", (0.0, 1.0), None),
                   ("share_g", "Share of importance\nin the g band", (0.0, 1.0), 0.5)],
    "image": [("accuracy", "Forced-choice accuracy", (0.0, 1.0), None),
              ("central_enrichment", "Central enrichment\n(r < 0.2 of the side; 1 = none)", None, 1.0)],
}


def summary_dots(rows: list[dict], styles, *, modality: str, out_path: Path, title: str) -> None:
    metrics = [mt for mt in SUMMARY_METRICS[modality]
               if any(r.get(mt[0]) is not None and np.isfinite(r.get(mt[0])) for r in rows)]
    if not metrics:
        return
    models = [m for m in styles if any(r["model"] == m for r in rows)]
    groups = ["all"] + list(dict.fromkeys(r["group"] for r in rows if r["group"] != "all"))
    if len(groups) > 4:  # e.g. ten Galaxy10 classes: keep the figure to the overall numbers (all are in the CSV)
        groups = ["all"]
    markers = ["o", "s", "^", "D"]
    with plt.rc_context(RC):
        fig = _figure(3.3 * len(metrics) + 2.4, 0.42 * len(models) + 1.7)
        axes = fig.subplots(1, len(metrics), sharey=True, squeeze=False)[0]
        for c, (key, label, xlim, ref) in enumerate(metrics):
            ax = axes[c]
            for g_i, group in enumerate(groups):
                xs, ys = [], []
                for y, m in enumerate(models):
                    row = next((r for r in rows if r["model"] == m and r["group"] == group), None)
                    if row is not None and row.get(key) is not None and np.isfinite(row[key]):
                        xs.append(row[key])
                        ys.append(y + (g_i - (len(groups) - 1) / 2) * 0.16)
                ax.scatter(xs, ys, s=34 if group == "all" else 22, marker=markers[g_i % len(markers)],
                           color=INK if group == "all" else "white", edgecolors=INK, linewidths=1.0, zorder=3,
                           clip_on=False, label=group if c == 0 else None)
            if ref is not None:
                ax.axvline(ref, color=AXIS, lw=0.8)
            if xlim is not None:
                ax.set_xlim(xlim[0] - 0.03, xlim[1] + 0.03)
            ax.grid(axis="x")
            ax.set_title(label, loc="left", fontsize=8.5, fontweight="normal", color=INK)
            ax.set_ylim(len(models) - 0.5, -0.5)
            ax.set_yticks(range(len(models)), [styles[m].label for m in models])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
        if len(groups) > 1:
            fig.legend(loc="outside upper right", ncol=len(groups), fontsize=8, handletextpad=0.2, title="objects",
                       title_fontsize=8)
        _title(fig, title)
        _save(fig, out_path)

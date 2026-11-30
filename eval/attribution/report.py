"""Build the full figure set for one modality from its run records."""
from __future__ import annotations

from pathlib import Path

from eval.attribution import aggregate as agg
from eval.attribution import plots

SUBJECT = {
    ("spectra", "source"): "Spectra · galaxy vs quasar",
    ("spectra", "subclass"): "Spectra · emission-line subclass",
    "spectra": "Spectra",
    "lightcurve": "Light curves · SN Ia / II / Ibc",
    "image": "Galaxy10 images · morphology",
}


def _subject(modality: str, task: str) -> str:
    return SUBJECT.get((modality, task), SUBJECT[modality])


def make_figures(
    runs: dict[str, list[dict]],
    acfg,
    *,
    modality: str,
    task: str,
    target: str,
    out_dir,
    title_prefix: str = "",
    examples_per_class: int = 2,
) -> list[Path]:
    """Heatmap, per-object examples and summary for every model in `runs`; returns the files."""
    out_dir = Path(out_dir)
    stem = f"{modality}_{task}_{target}"
    styles = plots.model_styles(acfg, list(runs))
    subject = title_prefix + _subject(modality, task)
    answer = "own caption" if target == "caption" else "answer"
    written: list[Path] = []
    mcfg = acfg[modality]

    if modality == "spectra":
        rf = mcfg.rest_frame
        edges = agg.rest_edges(float(rf.lo), float(rf.hi), int(rf.n_bins))
        path = out_dir / f"{stem}_heatmap.png"
        plots.spectra_heatmap(runs, styles, edges=edges, min_coverage=int(mcfg.min_coverage), out_path=path,
                              title=f"{subject}: which rest-frame wavelengths move each model's {answer}")
        written += [path, path.with_suffix(".csv")]
        path = out_dir / f"{stem}_examples.png"
        plots.spectra_examples(runs, styles, object_ids=plots.pick_examples(runs, examples_per_class), out_path=path,
                               title=f"{subject}: per-object occlusion maps")
        written += [path, path.with_suffix(".csv")]
    elif modality == "lightcurve":
        ph = mcfg.phase
        edges = agg.phase_edges(float(ph.lo), float(ph.hi), float(ph.width))
        bands = [int(b) for b in mcfg.bands]
        path = out_dir / f"{stem}_heatmap.png"
        plots.lightcurve_heatmap(runs, styles, edges=edges, bands=bands, min_coverage=int(mcfg.min_coverage),
                                 out_path=path, title=f"{subject}: which nights and bands move each model's {answer}")
        written += [path, path.with_suffix(".csv")]
        path = out_dir / f"{stem}_examples.png"
        plots.lightcurve_examples(runs, styles, object_ids=plots.pick_examples(runs, max(1, examples_per_class - 1)),
                                  bands=bands, out_path=path, title=f"{subject}: per-object occlusion maps")
        written += [path, path.with_suffix(".csv")]
    elif modality == "image":
        grid = int(mcfg.map_grid)
        path = out_dir / f"{stem}_examples.png"
        plots.image_examples(runs, styles, object_ids=plots.pick_examples(runs, 1)[:6], grid=grid, out_path=path,
                             title=f"{subject}: which parts of the cutout move each model's {answer}")
        written += [path, path.with_suffix(".csv")]
        path = out_dir / f"{stem}_mean_maps.png"
        plots.image_mean_maps(runs, styles, grid=grid, out_path=path,
                              title=f"{subject}: average occlusion map over all objects")
        written += [path, path.with_suffix(".csv")]
    else:
        raise ValueError(f"unknown modality {modality!r}")

    rows = agg.summary_rows(runs, modality, grid=int(acfg.image.map_grid))
    path = out_dir / f"{stem}_summary.png"
    plots.write_csv(path.with_suffix(".csv"), rows)
    plots.summary_dots(rows, styles, modality=modality, out_path=path, title=f"{subject}: summary")
    written += [path, path.with_suffix(".csv")]
    return [p for p in written if p.exists()]

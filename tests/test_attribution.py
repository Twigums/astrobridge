"""Occlusion-attribution pipeline (eval/attribution): windows, perturbations, the scoring loop,
aggregation and figures, checked on toy data where the right answer is known in advance."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from captioner.model.captioner import IGNORE_INDEX
from conftest import VOCAB_SIZE, make_modality_batch, make_prompt_cfg
from eval.attribution import aggregate as agg
from eval.attribution.observations import sample_per_class
from eval.attribution.occlusion import (
    occlude_image,
    occlude_lightcurve,
    occlude_spectrum,
    patch_windows,
    perturber_for,
    pixel_bounds,
    spectral_windows,
    temporal_windows,
    window_rng,
    windows_for,
)
from eval.attribution.runner import (
    RecordLedger,
    ScoringSpec,
    attribute,
    caption_spec,
    occlusion_effects,
    score_object,
)
from eval.attribution.synthetic import (
    PlantedImageScorer,
    PlantedLightCurveScorer,
    PlantedSpectrumScorer,
    toy_image,
    toy_lightcurve,
    toy_spectrum,
)

ACFG = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs" / "attribution.yaml").attribution


def two_way_spec(labels=("GALAXY", "QUASAR")) -> ScoringSpec:
    return ScoringSpec(system="s", instruction="i", assistant_prefix="Answer:",
                       candidates=tuple(f" {lab}" for lab in labels), labels=tuple(labels))


# --- windows and perturbations ---------------------------------------------------------------


def test_spectral_windows_tile_the_grid():
    lam = np.linspace(3800.0, 9200.0, 4000)
    windows = spectral_windows(lam, 100.0, 100.0)
    assert windows[0]["lo"] == pytest.approx(3800.0)
    assert windows[-1]["hi"] > 9200.0  # the last pixel is inside a window
    assert all(b["lo"] == pytest.approx(a["hi"]) for a, b in zip(windows[:-1], windows[1:-1]))
    assert len(windows) == 54


def test_occlude_spectrum_removes_a_line_and_nothing_else():
    obs = toy_spectrum("g", "GALAXY", 0.0, seed=0)
    near_ha = (obs.wavelength > 6540) & (obs.wavelength < 6590)
    window = {"lo": 6500.0, "hi": 6620.0}
    hidden = occlude_spectrum(obs, window, rng=window_rng(0, "g", 0))
    inside = (obs.wavelength >= 6500) & (obs.wavelength < 6620)
    assert obs.flux[near_ha].max() > 20  # the planted Hα line (amplitude 12 on a ~13 continuum)...
    assert hidden.flux[near_ha].max() < obs.flux[near_ha].max() - 8  # ...is gone after
    np.testing.assert_array_equal(hidden.flux[~inside], obs.flux[~inside])
    again = occlude_spectrum(obs, window, rng=window_rng(0, "g", 0))
    np.testing.assert_array_equal(again.flux, hidden.flux)  # deterministic per window seed
    assert occlude_spectrum(obs, {"lo": 100.0, "hi": 200.0}) is None


def test_temporal_windows_and_lightcurve_occlusion():
    lc = toy_lightcurve("sn", "SN Ia", seed=1)
    windows = temporal_windows(lc, 10.0, bands=(1, 2))
    assert {w["band"] for w in windows} == {1, 2}
    assert sum(w["n_points"] for w in windows) == int(lc.use.sum())
    w = windows[0]
    hidden = occlude_lightcurve(lc, w)
    dropped = lc.use & ~hidden.use
    assert dropped.sum() == w["n_points"]
    assert np.all(lc.band_id[dropped] == w["band"])
    assert np.all((lc.mjd[dropped] >= w["mjd_lo"]) & (lc.mjd[dropped] < w["mjd_hi"]))
    # a window covering everything would leave nothing to encode
    assert occlude_lightcurve(lc, {"band": 1, "mjd_lo": 0, "mjd_hi": 1e9}) is not None  # r band remains
    only_g = lc.__class__(**{**lc.__dict__, "use": lc.band_id == 1})
    assert occlude_lightcurve(only_g, {"band": 1, "mjd_lo": 0, "mjd_hi": 1e9}) is None


def test_patch_windows_cover_the_image_and_occlusion_stays_inside():
    windows = patch_windows(0.1667, 0.0833)
    assert len(windows) == 121
    assert min(w["y0"] for w in windows) == 0.0 and max(w["y1"] for w in windows) == pytest.approx(1.0, abs=1e-3)
    img = toy_image("x", "Round Smooth", seed=0)
    w = {"y0": 0.4, "y1": 0.6, "x0": 0.4, "x1": 0.6}
    for target in ("bands", "rgb"):
        hidden = occlude_image(img, w, target=target, rng=window_rng(0, "x", 1))
        before = img.bands if target == "bands" else img.rgb
        after = hidden.bands if target == "bands" else hidden.rgb
        h, wd = (before.shape[1:] if target == "bands" else before.shape[:2])
        r0, r1, c0, c1 = pixel_bounds(w, h, wd)
        outside = np.ones((h, wd), dtype=bool)
        outside[r0:r1, c0:c1] = False
        if target == "bands":
            np.testing.assert_array_equal(after[:, outside], before[:, outside])
            assert after[:, r0:r1, c0:c1].mean() < 0.25 * before[:, r0:r1, c0:c1].mean()  # the core is now sky
        else:
            np.testing.assert_array_equal(after[outside], before[outside])


# --- scoring arithmetic and the loop ---------------------------------------------------------


def test_occlusion_effects_signs_and_kl():
    clean = np.array([0.0, 2.0])  # p(QUASAR) ~ 0.88
    hidden = np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 4.0], [np.nan, np.nan]])
    eff = occlusion_effects(clean, hidden, target=1)
    assert eff["delta"][0] == pytest.approx(0.0)
    assert eff["delta"][1] > 0  # hiding it lowered p(target): evidence for
    assert eff["delta"][2] < 0  # hiding it raised p(target): evidence against
    assert np.isnan(eff["delta"][3])
    assert eff["kl"][0] == pytest.approx(0.0, abs=1e-12)
    assert eff["kl"][1] > 0 and eff["kl"][2] > 0


def test_score_object_compares_each_window_with_its_own_batch():
    obs = toy_spectrum("q", "QUASAR", 1.0, seed=0)
    windows = spectral_windows(obs.wavelength, 200.0, 200.0)
    scorer = PlantedSpectrumScorer(2798.8)
    calls = {"n": 0}

    def drifting(batch):  # every batch adds its own constant, like batch-size-dependent bf16 drift
        calls["n"] += 1
        return scorer.score(batch, two_way_spec()) + 0.37 * calls["n"]

    perturb = perturber_for("spectra", ACFG.spectra, seed=0)
    steady = score_object(obs, windows, perturb, lambda b: scorer.score(b, two_way_spec()), batch_size=5)
    drift = score_object(obs, windows, perturb, drifting, batch_size=5)
    assert drift["n_batches"] > 1
    np.testing.assert_allclose(drift["windows"], steady["windows"] + 0.37, atol=1e-9)  # one offset, the first batch's
    np.testing.assert_allclose(drift["windows"] - drift["clean"], steady["windows"] - steady["clean"], atol=1e-9)
    assert drift["clean_spread"] == pytest.approx(0.37 * (drift["n_batches"] - 1))


def test_spec_validation_and_caption_split():
    with pytest.raises(ValueError):
        ScoringSpec(system="s", instruction="i", assistant_prefix="  ", candidates=(" a", " b"), labels=("a", "b"))
    with pytest.raises(ValueError):
        ScoringSpec(system="s", instruction="i", assistant_prefix="x", candidates=(" a",), labels=("a",))
    spec = caption_spec(two_way_spec(), "This spectrum shows broad lines.")
    assert spec.assistant_prefix == "This"
    assert spec.candidates == (" spectrum shows broad lines.",)
    assert spec.is_caption


def test_sample_per_class_grows_by_prefix():
    obs = [toy_lightcurve(f"o{i}", lab, seed=i) for i, lab in enumerate(["SN Ia"] * 6 + ["SN II"] * 4)]
    small = sample_per_class(obs, ["SN Ia", "SN II"], 2, seed=3)
    large = sample_per_class(obs, ["SN Ia", "SN II"], 4, seed=3)
    ids_small = [o.object_id for o in small]
    ids_large = [o.object_id for o in large]
    assert ids_small[:2] == ids_large[:2] and ids_small[2:] == ids_large[4:6]


def test_ledger_resumes(tmp_path):
    obs = [toy_spectrum(f"q{i}", "QUASAR", 1.0, seed=i) for i in range(3)]
    spec = two_way_spec()
    scorer = PlantedSpectrumScorer(2798.8)
    ledger = RecordLedger(tmp_path / "run" / "records.jsonl")
    kwargs = dict(modality="spectra", task="source", target="label", model="m", spec=spec,
                  windows_fn=lambda o: windows_for("spectra", o, ACFG.spectra),
                  perturb=perturber_for("spectra", ACFG.spectra, seed=0), score_fn=scorer.score, batch_size=32)
    assert attribute(obs[:2], ledger=ledger, **kwargs) == 2
    assert attribute(obs, ledger=RecordLedger(ledger.path), **kwargs) == 1
    assert [r["object_id"] for r in ledger.records()] == ["q0", "q1", "q2"]


# --- planted signals: the pipeline must find what the toy model reads ------------------------


def _run(observations, modality, scorer, spec, tmp_path, name="m", task="t"):
    ledger = RecordLedger(tmp_path / modality / task / "label" / name / "records.jsonl")
    mcfg = ACFG[modality]
    attribute(observations, modality=modality, task=task, target="label", model=name, spec=spec,
              windows_fn=lambda o: windows_for(modality, o, mcfg), perturb=perturber_for(modality, mcfg, seed=0),
              score_fn=scorer.score, ledger=ledger, batch_size=24, payload_fn=lambda o: o.plot_payload())
    return ledger.records()


def test_planted_spectrum_signal_is_recovered_in_the_rest_frame(tmp_path):
    quasars = [toy_spectrum(f"q{i}", "QUASAR", z, seed=i) for i, z in enumerate([0.6, 0.9, 1.2, 1.5])]
    records = _run(quasars, "spectra", PlantedSpectrumScorer(2798.8), two_way_spec(), tmp_path)
    edges = agg.rest_edges(900.0, 10000.0, 160)
    prof = agg.spectra_profile(records, edges)
    peak_bin = int(np.nanargmax(prof["mean"]))
    centre = np.sqrt(edges[peak_bin] * edges[peak_bin + 1])
    assert abs(centre - 2798.8) < 60, centre
    assert all(r["predicted_label"] == "QUASAR" for r in records)
    assert np.nanmedian([agg.line_enrichment(r) for r in records]) > 2


def test_planted_lightcurve_signal_is_recovered_in_band_and_phase(tmp_path):
    curves = [toy_lightcurve(f"sn{i}", "SN Ia", seed=i) for i in range(4)]
    spec = two_way_spec(("SN Ia", "SN II"))
    records = _run(curves, "lightcurve", PlantedLightCurveScorer(band=2, phase_range=(-5, 25)), spec, tmp_path)
    edges = agg.phase_edges(-60.0, 240.0, 10.0)
    profs = agg.lightcurve_profiles(records, edges)
    assert np.nansum(profs[2]["mean"]) > 5 * np.nansum(profs[1]["mean"])  # r band, not g
    peak_phase = 0.5 * (edges[:-1] + edges[1:])[int(np.nanargmax(profs[2]["mean"]))]
    assert -10 <= peak_phase <= 30
    assert np.median([agg.lightcurve_split(r)["share_g"] for r in records]) < 0.2


def test_planted_image_signal_is_recovered_at_the_right_place(tmp_path):
    images = [toy_image(f"x{i}", "Round Smooth", seed=i) for i in range(3)]
    spec = two_way_spec(("Round Smooth", "Edge-on"))
    core = _run(images, "image", PlantedImageScorer(centre=(0.5, 0.5)), spec, tmp_path, name="core")
    corner = _run(images, "image", PlantedImageScorer(centre=(0.22, 0.22)), spec, tmp_path, name="corner")
    grid = 24
    m_core, m_corner = agg.image_mean_map(core, grid), agg.image_mean_map(corner, grid)
    iy, ix = np.unravel_index(np.nanargmax(m_core), m_core.shape)
    assert abs((iy + 0.5) / grid - 0.5) < 0.15 and abs((ix + 0.5) / grid - 0.5) < 0.15
    iy, ix = np.unravel_index(np.nanargmax(m_corner), m_corner.shape)
    assert (iy + 0.5) / grid < 0.4 and (ix + 0.5) / grid < 0.4
    assert np.nanmedian([agg.central_enrichment(r, grid) for r in core]) > 2


def test_figures_render_for_every_modality(tmp_path):
    from eval.attribution.report import make_figures

    cases = {
        "spectra": ([toy_spectrum(f"g{i}", "GALAXY", 0.05 * (i + 1), seed=i) for i in range(3)]
                    + [toy_spectrum(f"q{i}", "QUASAR", 0.6 + 0.4 * i, seed=10 + i) for i in range(3)],
                    {"a": PlantedSpectrumScorer(2798.8), "b": PlantedSpectrumScorer(6564.6)}, ("GALAXY", "QUASAR")),
        "lightcurve": ([toy_lightcurve(f"s{i}", lab, seed=i) for i, lab in enumerate(["SN Ia", "SN Ia", "SN II", "SN II"])],
                       {"a": PlantedLightCurveScorer(band=2), "b": PlantedLightCurveScorer(band=1, phase_range=(30, 90))},
                       ("SN Ia", "SN II")),
        "image": ([toy_image(f"x{i}", lab, seed=i) for i, lab in enumerate(["Round Smooth", "Edge-on", "Round Smooth"])],
                  {"a": PlantedImageScorer(), "b": PlantedImageScorer(centre=(0.25, 0.25))}, ("Round Smooth", "Edge-on")),
    }
    acfg = OmegaConf.merge(ACFG, {"models": {"a": {"display_name": "Model A", "color_slot": 1},
                                             "b": {"display_name": "Model B", "color_slot": 2, "view": "table"}}})
    for modality, (obs, scorers, labels) in cases.items():
        for name, scorer in scorers.items():
            _run(obs, modality, scorer, two_way_spec(labels), tmp_path, name=name)
        runs = agg.load_runs(tmp_path, modality, "t", "label")
        assert set(runs) == {"a", "b"}
        written = make_figures(runs, acfg, modality=modality, task="t", target="label", out_dir=tmp_path / "fig")
        pngs = [p for p in written if p.suffix == ".png"]
        assert len(pngs) >= 3 and all(p.stat().st_size > 10_000 for p in pngs), written


# --- the AstroBridge scoring path, on the tiny CPU stand-ins from conftest -------------------


class _NoLabels(torch.nn.Module):
    """TinyCausalLM needs `labels`; real HF models do not. Forward without them, like Qwen."""

    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def forward(self, inputs_embeds, attention_mask):
        labels = torch.full(inputs_embeds.shape[:2], IGNORE_INDEX, dtype=torch.long)
        return self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)


class _CharTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(ch) % VOCAB_SIZE for ch in text]])}


class _FluxEncoder:
    """Stand-in for AION: four 6-dim tokens read straight off the first 24 flux values."""

    def encode(self, batch):
        return batch["flux"][:, :24].reshape(-1, 4, 6).float()


def test_continuation_logprobs_matches_the_training_loss(captioner, modality_out_dims):
    from eval.attribution.scorers import continuation_logprobs

    torch.manual_seed(0)
    captioner.eval()
    batch = make_modality_batch(1, modality_out_dims, {"image": 5, "spectra": 4})
    pre, post, target = (torch.randint(0, VOCAB_SIZE, (1, n)) for n in (6, 5, 4))
    with torch.no_grad():
        loss = captioner(batch, pre, post, target).loss  # mean CE over the 4 target tokens
        embed = captioner.llm.get_input_embeddings()
        context = torch.cat([embed(pre), captioner.fusion_stack(batch), embed(post)], dim=1)
        got = continuation_logprobs(_NoLabels(captioner.llm), context, target[0], embed)
    assert got.item() == pytest.approx(-4 * loss.item(), rel=1e-5, abs=1e-5)


def test_astrobridge_scorer_batches_copies_like_single_calls(captioner, monkeypatch):
    import contextlib

    from eval.attribution import scorers
    from eval.attribution.scorers import AstroBridgeScorer

    monkeypatch.setattr(scorers, "_autocast", lambda device: contextlib.nullcontext())  # exact fp32 on CPU
    captioner.eval()
    scorer = AstroBridgeScorer.__new__(AstroBridgeScorer)
    scorer.model = SimpleNamespace(fusion_stack=captioner.fusion_stack, llm=_NoLabels(captioner.llm))
    scorer.tokenizer = _CharTokenizer()
    scorer.encoders = {"spectra": _FluxEncoder()}
    scorer.cfg = OmegaConf.create({"prompt": OmegaConf.to_container(make_prompt_cfg())})
    scorer.modality, scorer.device, scorer.disable_lora = "spectra", "cpu", False
    scorer.out_dims, scorer.max_tokens = {"image": 8, "spectra": 6}, {"image": 5, "spectra": 4}

    import dataclasses

    obs = toy_spectrum("q", "QUASAR", 1.0, seed=0)
    hidden = perturber_for("spectra", ACFG.spectra, seed=0)(obs, {"lo": 3800.0, "hi": 3812.0}, 0)
    blank = dataclasses.replace(obs, flux=np.zeros_like(obs.flux))
    copies = [obs, hidden, blank]
    spec = two_way_spec()
    batched = scorer.score(copies, spec)
    singles = np.concatenate([scorer.score([c], spec) for c in copies])
    assert batched.shape == (3, 2)
    np.testing.assert_allclose(batched, singles, rtol=0, atol=1e-4)  # no mixing between rows
    assert np.abs(batched[2] - batched[0]).max() > 1e-3  # the observation reaches the model...
    assert np.abs(batched[1] - batched[0]).max() > 0  # ...and so does a 12 Å occlusion

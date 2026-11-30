# Occlusion attribution: which parts of each modality each model uses

For every held-out benchmark object we hide one part of the observation at a time, show each model
the occluded copy in the same format the paper's evaluation used, and measure how much the
model's answer moves. Parts whose removal moves the answer most are the parts the model relies on.
The output is one set of figures per modality, comparing AstroBridge with the paper's baselines.

Occlusion is used because AstroBridge's raw inputs cannot carry gradients (AION tokenises spectra
and images into discrete codes, ATCAT runs as an ONNX model), and because it is the only method
that treats every model the same way: AstroBridge reads raw arrays, the baselines read a
rendered plot or a text table, and all of them are perturbed in the same physical coordinates.

## What is measured

Every model gets the same system prompt, the same instruction and the same start of an answer,
and we read off the probability it gives each class name as the next words (teacher forcing, no
sampling, no parsing). Normalised over the candidates, this is the model's belief
`p(class | observation)`.

| Modality | Objects (default) | Instruction | Answer prefix | Candidates |
|---|---|---|---|---|
| Spectra (`--task source`) | 12 galaxies + 12 quasars from `source_class.parquet` | the paper's AstroBridge caption prompt | `This spectrum of a` | ` galaxy`, ` quasar` |
| Spectra (`--task subclass`) | 12 of each SDSS subclass from `subclass.parquet` | same | `This spectrum of` | ` a star-forming galaxy`, ` a starburst galaxy`, ` a broadline`, ` an active galactic nucleus` |
| Light curves | 12 per class from the 266-object YSE set | the v8 benchmark prompt | `This light curve is consistent with the` | ` SN Ia class`, ` SN II class`, ` SN Ibc class` |
| Images | 4 per class from the Galaxy10-AION test split | the Galaxy10 `REASONING_PROMPT` | `Classification:` | the ten Galaxy10 class names |

The prefixes follow AstroBridge's training captions: 1,285 of the 2,024 spectrum captions contain
"spectrum of a(n)", and the light-curve captioning prompt (`scripts/lightcurves/caption_lightcurves.py`)
makes every caption end "... is consistent with the [class] class."

For each hidden window, against the model's belief on the clean observation:

- **Δ log p** = log p(explained class | clean) − log p(explained class | window hidden). Signed:
  positive means hiding the window lowers the model's belief in the class it chose, i.e. the window
  was evidence *for* it. The explained class is the model's own prediction (`explain: predicted`,
  or `true` for the benchmark label).
- **KL** = KL(p_clean ‖ p_hidden). Unsigned: how far the whole answer distribution moved. This is
  the *importance* shown in the heatmaps. It does not depend on which class is explained.

`--target caption` attributes the model's own greedy caption instead: the drop in that caption's
log-likelihood when a window is hidden (importance = |Δ|).

## How each modality is occluded

| Modality | Window | What hiding it does |
|---|---|---|
| Spectra | 100 Å of observed wavelength, tiling the spectrum (about 55 windows for SDSS, 63 for DESI) | the flux becomes a straight line between the median flux just outside the window, plus noise matched to those pixels: lines and narrow features vanish, the continuum stays |
| Light curves | 10 days of one band (g or r), from that band's first to last retained point | those observations are dropped (their `atcat_use` flag is switched off), as if never taken; ATCAT's input, the chart and the table are all rebuilt from what remains |
| Images | squares of 1/6 of the side every 1/12 (11 × 11 overlapping patches) | the square becomes sky: the border median of each band plus sky-level noise |

Window sizes, strides and fills are in `configs/attribution.yaml` under `attribution.<modality>`.

## Models

All defined in `configs/attribution.yaml`; `--model paper` runs the ones the paper evaluated on that
modality, one after another.

| Key | Model | Input |
|---|---|---|
| `astrobridge` | `UniverseTBD/AstroBridge` @ `464d98e`, base `Qwen/Qwen3.5-9B` @ `c202236` | raw arrays through the frozen AION / ATCAT encoders |
| `astrobridge_no_lora` | same, LoRA adapters switched off | same |
| `qwen35_9b_plot`, `qwen35_9b_table` | `Qwen/Qwen3.5-9B` | rendered plot / text table |
| `gemma4_12b_plot`, `gemma4_12b_table` | `google/gemma-4-12B-it` | rendered plot / text table |
| `gemma4_31b_plot`, `gemma4_31b_table` | `google/gemma-4-31B-it` | rendered plot / text table |
| `qwen38_27b_plot` | `Qwen/Qwen3.8-27B` | rendered plot |
| `muse_glimmer_30b_plot` | `meta-models/Muse-Glimmer-30B` | rendered plot |

The baselines' pictures and tables come from the paper's own renderers
(`evals.responders.utils.render_spectrum_plot` / `subsample_spectrum`,
`eval.datasets.lightcurve_yse.render_lightcurve_plot`, `eval.benchmark_protocol.numerical_table`,
`captioner.utils.image.grz_to_rgb`).

## Running it

```bash
make install

# 1. Attribution (GPU). One model, a list, or every paper model in turn; reruns resume.
python scripts/20_attribution_run.py --modality spectra --model paper
python scripts/20_attribution_run.py --modality lightcurve --model paper
python scripts/20_attribution_run.py --modality image --model paper
python scripts/20_attribution_run.py --modality spectra --model astrobridge,qwen35_9b_plot --task subclass
python scripts/20_attribution_run.py --modality image --model astrobridge --target caption

# 2. Figures (CPU, reads every model's records for that modality)
python scripts/21_attribution_plot.py --modality spectra
python scripts/21_attribution_plot.py --modality lightcurve
python scripts/21_attribution_plot.py --modality image

# CPU-only preview of every figure with toy data and planted-signal "models" (no weights)
python scripts/22_attribution_demo.py
```

Or with make: `make attr-run MODALITY=spectra [MODEL=paper] [ARGS="--n-per-class 20"]`,
`make attr-plot MODALITY=spectra`, `make attr-demo`.

**On a separate GPU machine**, one command runs everything and packs the results:

```bash
bash scripts/23_attribution_gpu.sh            # light curves, spectra, images: every paper model, then figures
# -> outputs/attribution_records.tar.gz (records + figures). Plotting needs no GPU, so elsewhere:
tar xzf attribution_records.tar.gz -C some/dir
python scripts/21_attribution_plot.py --modality spectra --root some/dir/attribution
```

All the configured weights are public (none gated) and total about 225 GB of Hugging Face cache
(set `HF_HOME` to a large disk). Models load one at a time; Gemma 4 31B needs about 65 GB of GPU
memory, or several GPUs via `RUN_ARGS="attribution.models.gemma4_31b_plot.device_map=auto"`.

Any config value can be overridden on the command line, e.g.
`attribution.spectra.window_angstrom=50` or `attribution.image.base_view=image_rgb`. Settings are
frozen in each run's `run.json`; a rerun with different settings stops instead of mixing records.
Raising `--n-per-class` extends a finished run with new objects; the existing ones are kept.

**Cost.** With the defaults a model scores about 1,450 occluded spectra (2 candidates each), 700
occluded light curves (3 candidates) and 4,840 occluded images (10 candidates), plus one clean copy
per batch. Scoring is a teacher-forced forward pass that keeps only the last few positions'
logits, batched over the copies of one object.

## Outputs

```text
outputs/attribution/<modality>/<task>/<target>/
├── <model>/run.json          frozen settings, git commit
├── <model>/records.jsonl     one record per object: windows, candidate log-probs, Δ, KL, plot data
└── figures/
    ├── <modality>_<task>_<target>_heatmap.png    + .csv   (spectra, light curves)
    ├── <modality>_<task>_<target>_examples.png   + .csv
    ├── <modality>_<task>_<target>_mean_maps.png  + .csv   (images)
    └── <modality>_<task>_<target>_summary.png    + .csv
```

Light curves and images have no task; their `<task>` folder is `default`.

## Reading the figures

- **Heatmap** (spectra, light curves): one row per model (light curves: per model and band), one
  panel per class. Colour is the average share of a model's importance falling at that rest-frame
  wavelength or day from peak, scaled to the row's maximum. Each object is first normalised to sum
  to 1, so the heatmap shows *where* a model looks, not how much. Grey cells are covered by too few
  objects. The dot column beside it is **total sensitivity** (median Σ KL, log scale), which shows
  how much the model reacts at all. A model whose total sensitivity sits near the noise floor has
  a pattern made of noise.
- **Examples**: individual objects with each model's signed map underneath (red = evidence for the
  class the model chose, blue = against). Each row is scaled to its own largest |Δ log p|, printed
  on the right, so weak models' patterns stay visible. Compare that number with the record's
  `clean_spread` (the numerical noise floor) before reading anything into a faint row.
- **Mean maps** (images): average importance relative to a uniform map (1 = an average cell), and
  its radial profile. Galaxies are centred, so this separates "looks at the core" from "looks at
  the outskirts / neighbours".
- **Summary**: forced-choice accuracy (a sanity check of the protocol, not the paper's metric),
  and a "where" metric per modality:
  - spectra: line-window enrichment, the share of importance in windows containing a catalogued
    line divided by the share of windows that do (1 = no preference);
  - light curves: the share of importance before the peak, and in the g band;
  - images: central enrichment, the share within 0.2 of the side from the centre divided by that
    area's share.

## Choices and caveats

- **This is not the paper's spectra metric.** The paper scores captions with an LLM judge; here
  every model is asked directly. Forced choice isolates what moves the model's own belief, and
  avoids the judge. For spectra, the caption-style prefix keeps AstroBridge in distribution. For
  images, AstroBridge's training captions were written to avoid class names (paper App. A.1), so
  its label maps describe a task it is weak at (paper Table 7); `--target caption` attributes what
  it actually writes.
- **Occlusion is an intervention.** A filled window is slightly off the data manifold, and
  importance measures sensitivity, not reasoning. Re-running with a different
  `window_angstrom` / `window_days` / `patch_frac` is the quickest robustness check.
- **Numerical noise.** Scores are computed in bf16. Each window is compared with a clean copy
  scored in the same batch, which cancels batch-dependent drift. The residual is recorded as
  `clean_spread` per object and reported in the summary CSV.
- **Baseline spectra are trimmed by default.** AstroBridge-Data pads `spectrum.lambda` with a −1
  sentinel on most SDSS rows (80 of the 200 spectra in `source_class.parquet`).
  AstroBridge's evaluation trims it, but the paper's baseline renderers
  (`src/evals/responders/hf_vision.py`, `hf_text.py`) receive the untrimmed arrays. Their plots
  therefore start at 0 Å, with the spectrum squeezed into the right part of the axis and a
  horizontal line drawn to the sentinel. This study trims for every model; set
  `attribution.spectra.untrimmed_baseline_views=true` to reproduce the paper's baseline inputs
  exactly.
- **Images are co-registered by default.** AstroBridge encodes the 96 × 96 grz cutout
  (`image_bands`). The paper's base-model images (`image_rgb`, 256 × 256) cover a wider field. By
  default native models see a Lupton RGB of the same cutout (`captioner.utils.image.grz_to_rgb`,
  resized to 256 px), so all maps are on the same sky. `attribution.image.base_view=image_rgb`
  uses the paper's pictures instead, with maps drawn on each model's own picture.
- **Light-curve phases** are measured from the brightest sampled point (S/N > 3), not a fitted
  peak.

## Tests

`pytest tests/test_attribution.py` (CPU, about 10 s) checks windows and fills, the
batch-drift cancellation, resuming, and that planted-signal toy models are recovered where they
read: Mg II in rest-frame spectra, r band around peak, the image core. It also checks the
AstroBridge scoring path against the training loss on the tiny CPU model from `conftest.py`, and
renders every figure.

#!/usr/bin/env bash
# Run the attribution study for every paper model on a GPU machine, draw the figures, and pack
# everything into attribution_records.tar.gz next to the output folder (copy it anywhere;
# plotting needs no GPU).
#
#   bash scripts/23_attribution_gpu.sh                    # light curves, spectra, images
#   bash scripts/23_attribution_gpu.sh spectra            # one modality
#   MODELS=astrobridge,qwen35_9b_plot bash scripts/23_attribution_gpu.sh lightcurve
#   RUN_ARGS="--n-per-class 6" bash scripts/23_attribution_gpu.sh      # extra args for every run
#   RUN_ARGS="--target caption" PLOT_ARGS="--target caption" bash scripts/23_attribution_gpu.sh image
#
# Reruns resume where they stopped. Models load one at a time; the largest (Gemma 4 31B) needs
# ~65 GB of GPU memory, or several GPUs with RUN_ARGS="attribution.models.gemma4_31b_plot.device_map=auto".
set -euo pipefail

cd "$(dirname "$0")/.."
OUT=${OUT:-outputs/attribution}
MODELS=${MODELS:-paper}
if [ "$#" -gt 0 ]; then modalities=("$@"); else modalities=(lightcurve spectra image); fi

mkdir -p "$OUT"
for modality in "${modalities[@]}"; do
  echo "=== $modality · models: $MODELS · $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # shellcheck disable=SC2086  # RUN_ARGS is a list of arguments on purpose
  python scripts/20_attribution_run.py --modality "$modality" --model "$MODELS" --out-dir "$OUT" ${RUN_ARGS:-} \
    2>&1 | tee -a "$OUT/run_${modality}.log"
  # shellcheck disable=SC2086
  python scripts/21_attribution_plot.py --modality "$modality" --root "$OUT" ${PLOT_ARGS:-}
done

PACK="$(cd "$(dirname "$OUT")" && pwd)/attribution_records.tar.gz"
tar czf "$PACK" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "Packed $(du -h "$PACK" | cut -f1) -> $PACK"

"""Model-agnostic occlusion loop, the answer being scored, and the per-object record format.

The quantity attributed is the model's choice between fixed answer continuations. Every model gets
the same system prompt, the same instruction and the same start of an answer (e.g. "This spectrum
of a"), and we read off the log-probability it gives each candidate ending (" galaxy",
" quasar"). Normalised over the candidates this is a distribution `p(class | observation)`. For
each window:

- `delta  = log p(explained class | clean) - log p(explained class | window hidden)`
  Signed. > 0: hiding the window lowers the model's belief in the class being explained, so the
  window was evidence *for* it; < 0: evidence against it.
- `kl     = KL(p_clean || p_hidden)`
  Unsigned: how much the whole answer distribution moved. This is the "importance" shown in the
  heatmaps, and it does not depend on which class is being explained.

With `--target caption` the single candidate is the model's own greedy caption of the clean
observation, and `delta` is the drop in its log-likelihood (importance = |delta|).

One clean copy is scored inside every batch and each window is compared with the clean copy of
its own batch, so batch-size-dependent numerical drift (bf16 kernels) cancels out. The spread of
the clean scores across batches is kept as `clean_spread`, a floor below which differences are
numerical noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

RECORD_SCHEMA = 1


@dataclass(frozen=True)
class ScoringSpec:
    system: str
    instruction: str
    assistant_prefix: str
    candidates: tuple[str, ...]
    labels: tuple[str, ...]
    is_caption: bool = False

    def __post_init__(self) -> None:
        if not self.assistant_prefix.strip():
            # Chat templates treat an empty final message inconsistently (some keep the end-of-turn
            # token), which would shift every scored position; a non-empty prefix avoids it.
            raise ValueError("assistant_prefix must be non-empty")
        if not self.candidates or len(self.candidates) != len(self.labels):
            raise ValueError("need one label per candidate and at least one candidate")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"duplicate labels in {self.labels}")
        if not self.is_caption and len(self.candidates) < 2:
            raise ValueError("a label target needs at least two candidates")

    def to_dict(self) -> dict:
        return {
            "system": self.system,
            "instruction": self.instruction,
            "assistant_prefix": self.assistant_prefix,
            "candidates": list(self.candidates),
            "labels": list(self.labels),
            "is_caption": self.is_caption,
        }


def caption_spec(base: ScoringSpec, caption: str) -> ScoringSpec:
    """Score the model's own caption: its first word becomes the prefix, the rest the candidate."""
    text = caption.strip()
    head, _, tail = text.partition(" ")
    if not tail:
        raise ValueError(f"caption too short to attribute: {caption!r}")
    return ScoringSpec(
        system=base.system,
        instruction=base.instruction,
        assistant_prefix=head,
        candidates=(" " + tail,),
        labels=("caption",),
        is_caption=True,
    )


# --- score arithmetic ------------------------------------------------------------------------


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    shift = np.max(np.where(np.isfinite(x), x, -np.inf), axis=axis, keepdims=True)
    shift = np.where(np.isfinite(shift), shift, 0.0)  # all-NaN rows (skipped windows) stay NaN
    z = x - shift
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def occlusion_effects(clean: np.ndarray, hidden: np.ndarray, target: int, *, is_caption: bool = False) -> dict:
    """Per-window effects of hiding each window (rows of `hidden`; NaN rows stay NaN)."""
    clean = np.asarray(clean, dtype=float).reshape(-1)
    hidden = np.asarray(hidden, dtype=float).reshape(-1, clean.size)
    if is_caption:
        delta = clean[0] - hidden[:, 0]
        return {"delta": delta, "kl": np.full(delta.shape, np.nan), "importance": np.abs(delta)}
    lp0 = log_softmax(clean)
    lpw = log_softmax(hidden, axis=-1)
    p0 = np.exp(lp0)
    delta = lp0[target] - lpw[:, target]
    kl = np.sum(p0 * (lp0 - lpw), axis=-1)
    kl = np.where(np.isfinite(kl), np.maximum(kl, 0.0), np.nan)  # tiny negatives are rounding
    return {"delta": delta, "kl": kl, "importance": kl}


# --- the loop --------------------------------------------------------------------------------


def score_object(
    obs,
    windows: Sequence[dict],
    perturb: Callable,
    score_fn: Callable[[list], np.ndarray],
    *,
    batch_size: int,
) -> dict:
    """Hide each window of `obs` in turn and score every copy.

    `perturb(obs, window, index)` returns the occluded observation or None. `score_fn(list_of_obs)`
    returns an array (len(list), K) of candidate log-probabilities; the first element of every
    list it receives is the clean observation.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    hidden_obs = [perturb(obs, w, i) for i, w in enumerate(windows)]
    valid = [i for i, h in enumerate(hidden_obs) if h is not None]

    clean_rows: list[np.ndarray] = []
    raw = {}
    for start in range(0, max(len(valid), 1), batch_size):
        chunk = valid[start:start + batch_size]
        scores = np.asarray(score_fn([obs] + [hidden_obs[i] for i in chunk]), dtype=float)
        if scores.ndim != 2 or scores.shape[0] != len(chunk) + 1:
            raise ValueError(f"score_fn returned shape {scores.shape} for a batch of {len(chunk) + 1}")
        clean_rows.append(scores[0])
        for row, i in zip(scores[1:], chunk):
            raw[i] = (row, scores[0])

    clean = clean_rows[0]
    k = clean.size
    window_scores = np.full((len(windows), k), np.nan)
    for i, (row, batch_clean) in raw.items():
        window_scores[i] = row - batch_clean + clean  # compare with the clean copy of the same batch
    spread = float(np.max(np.abs(np.stack(clean_rows) - clean))) if len(clean_rows) > 1 else 0.0
    return {"clean": clean, "windows": window_scores, "clean_spread": spread, "n_batches": len(clean_rows)}


def build_record(
    *,
    modality: str,
    task: str,
    target: str,
    model: str,
    spec: ScoringSpec,
    obs,
    windows: Sequence[dict],
    scored: dict,
    explain: str,
    caption: str | None = None,
    plot_payload: dict | None = None,
) -> dict:
    clean = np.asarray(scored["clean"], dtype=float)
    if spec.is_caption:
        target_index = 0
        probs = [1.0]
        predicted = None
    else:
        probs = np.exp(log_softmax(clean)).tolist()
        pred_index = int(np.argmax(clean))
        predicted = spec.labels[pred_index]
        target_index = pred_index
        if explain == "true":
            if obs.label not in spec.labels:
                raise ValueError(f"true label {obs.label!r} is not one of the candidates {spec.labels}")
            target_index = spec.labels.index(obs.label)
        elif explain != "predicted":
            raise ValueError(f"explain must be 'predicted' or 'true', got {explain!r}")
    effects = occlusion_effects(clean, scored["windows"], target_index, is_caption=spec.is_caption)
    return {
        "schema": RECORD_SCHEMA,
        "modality": modality,
        "task": task,
        "target": target,
        "model": model,
        "object_id": obs.object_id,
        "label": obs.label,
        "spec": spec.to_dict(),
        "explained_label": spec.labels[target_index],
        "predicted_label": predicted,
        "clean_logprobs": _floats(clean),
        "clean_probs": _floats(probs),
        "clean_spread": float(scored["clean_spread"]),
        "windows": [dict(w) for w in windows],
        "window_logprobs": [_floats(r) if np.all(np.isfinite(r)) else None for r in scored["windows"]],
        "delta": _floats(effects["delta"]),
        "kl": _floats(effects["kl"]),
        "importance": _floats(effects["importance"]),
        "meta": obs.meta(),
        "caption": caption,
        "plot": plot_payload or {},
    }


def _floats(values) -> list:
    out = []
    for v in np.asarray(values, dtype=float).reshape(-1):
        out.append(float(v) if math.isfinite(v) else None)
    return out


def array(values) -> np.ndarray:
    """JSON list (with None for NaN) -> float array."""
    return np.array([np.nan if v is None else v for v in values], dtype=float)


# --- persistence -----------------------------------------------------------------------------


@dataclass
class RecordLedger:
    """Append-only JSONL of per-object records; a rerun skips objects already done."""

    path: Path
    _ids: set = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._ids = {r["object_id"] for r in self.records()}

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as handle:
            for n, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"corrupt record at {self.path}:{n}") from exc
        return out

    def done(self, object_id: str) -> bool:
        return object_id in self._ids

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        self._ids.add(record["object_id"])


def run_dir(output_dir, modality: str, task: str, target: str, model: str) -> Path:
    return Path(output_dir) / modality / task / target / model


def attribute(
    observations: Sequence,
    *,
    modality: str,
    task: str,
    target: str,
    model: str,
    spec: ScoringSpec,
    windows_fn: Callable,
    perturb: Callable,
    score_fn: Callable,
    ledger: RecordLedger,
    batch_size: int,
    explain: str = "predicted",
    caption_fn: Callable | None = None,
    payload_fn: Callable | None = None,
    progress: Callable | None = None,
) -> int:
    """Attribute every observation not yet in `ledger`; returns how many were added.

    `score_fn(observations, spec)`; `caption_fn(obs)` (caption target only) returns the clean
    caption; `payload_fn(obs)` returns what the figures need to redraw the object.
    """
    iterator = progress(observations) if progress else observations
    added = 0
    for obs in iterator:
        if ledger.done(obs.object_id):
            continue
        caption = None
        obj_spec = spec
        if target == "caption":
            if caption_fn is None:
                raise ValueError("target='caption' needs a caption_fn")
            caption = caption_fn(obs)
            obj_spec = caption_spec(spec, caption)
        windows = windows_fn(obs)
        scored = score_object(
            obs, windows, perturb, lambda batch: score_fn(batch, obj_spec), batch_size=batch_size,
        )
        ledger.append(build_record(
            modality=modality, task=task, target=target, model=model, spec=obj_spec, obs=obs,
            windows=windows, scored=scored, explain=explain, caption=caption,
            plot_payload=payload_fn(obs) if payload_fn else None,
        ))
        added += 1
    return added

"""Load a model and score fixed answer continuations for a batch of observations.

Both scorers expose the same two calls the runner needs:

- `score(observations, spec) -> (B, K)` summed log-probabilities of each candidate ending,
  teacher-forced after `spec.assistant_prefix` (no sampling, no parsing);
- `caption(obs, spec, max_new_tokens) -> str` the greedy answer to `spec.instruction` (only for
  `--target caption`).

`AstroBridgeScorer` runs the published fusion stack + LoRA exactly as the paper's evaluation does
(raw arrays -> frozen encoder -> Q-Former prefix -> Qwen), with the LoRA optionally switched off.
`NativeScorer` runs an off-the-shelf multimodal model on the rendered plot or text table.

torch / transformers are imported inside the classes so the rest of the package stays importable
on machines without them.
"""
from __future__ import annotations

import contextlib
import copy
import logging

import numpy as np

from eval.attribution.runner import ScoringSpec

log = logging.getLogger(__name__)


# --- shared tensor helpers -------------------------------------------------------------------


def last_logits(model, n_last: int, **inputs):
    """Logits of the last `n_last` positions, without materialising the full (B, T, V) tensor
    when the model supports `logits_to_keep` (all recent HF causal / vision-language models)."""
    try:
        out = model(**inputs, logits_to_keep=n_last)
    except TypeError:
        out = model(**inputs)
    logits = out.logits if hasattr(out, "logits") else out[0]
    return logits[:, -n_last:]


def gather_logprobs(logits, targets, chunk: int = 32):
    """Sum over positions of log p(target token); `logits` (B, c, V) predict `targets` (B, c).

    Softmax is taken in float32, a few positions at a time, to bound memory for long targets.
    """
    import torch

    total = torch.zeros(targets.shape[0], dtype=torch.float32, device=logits.device)
    for start in range(0, targets.shape[1], chunk):
        lg = logits[:, start:start + chunk].float()
        tg = targets[:, start:start + chunk].to(lg.device)
        picked = lg.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
        total += (picked - torch.logsumexp(lg, dim=-1)).sum(-1)
    return total


def continuation_logprobs(llm, context_embeds, target_ids, embed_fn):
    """log p(target_ids | context) for every row of `context_embeds` (B, T, d), summed over tokens."""
    import torch

    batch = context_embeds.shape[0]
    n = int(target_ids.numel())
    targets = target_ids.view(1, n).expand(batch, n)
    x = torch.cat([context_embeds, embed_fn(targets).to(context_embeds.dtype)], dim=1)
    attention_mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
    logits = last_logits(llm, n + 1, inputs_embeds=x, attention_mask=attention_mask)[:, :-1]
    return gather_logprobs(logits, targets)


def _autocast(device: str):
    import torch

    kind = "cuda" if str(device).startswith("cuda") else "cpu"
    return torch.autocast(device_type=kind, dtype=torch.bfloat16)


# --- AstroBridge -----------------------------------------------------------------------------


class AstroBridgeScorer:
    family = "astrobridge"

    def __init__(self, cfg, model_cfg, modality: str, device: str = "cuda") -> None:
        from huggingface_hub import snapshot_download

        from captioner.inference import load_inference_model_from_hub

        cfg = copy.deepcopy(cfg)
        if model_cfg.get("base_llm"):
            revision = model_cfg.get("base_llm_revision")
            # Pinning the base snapshot the way the v8 benchmark does: the LoRA was trained on it.
            cfg.llm.name = (
                snapshot_download(str(model_cfg.base_llm), revision=str(revision)) if revision else str(model_cfg.base_llm)
            )
        self.model, self.tokenizer, self.encoders = load_inference_model_from_hub(
            cfg, str(model_cfg.repo_id), device=device, modality_names=[modality],
            revision=model_cfg.get("revision") or None,
        )
        self.cfg = cfg
        self.modality = modality
        self.device = device
        self.out_dims = {n: int(c.out_dim) for n, c in cfg.modalities.items()}
        self.max_tokens = {n: int(c.max_tokens) for n, c in cfg.modalities.items()}
        self.disable_lora = bool(model_cfg.get("disable_lora", False))
        if self.disable_lora and not hasattr(self.model.llm, "disable_adapter"):
            raise ValueError("disable_lora=true needs a PEFT-wrapped LLM")

    def _lora(self):
        return self.model.llm.disable_adapter() if self.disable_lora else contextlib.nullcontext()

    def _modality_batch(self, observations) -> dict:
        import torch

        from eval.attribution.views import astrobridge_raw_inputs

        raw = astrobridge_raw_inputs(self.modality, observations, self.cfg)
        encoded = self.encoders[self.modality].encode(raw).to(torch.float32)  # (B, T_raw, D)
        batch_size = encoded.shape[0]
        batch = {}
        for name, out_dim in self.out_dims.items():
            length = self.max_tokens[name]
            tokens = torch.zeros((batch_size, length, out_dim), dtype=torch.float32, device=self.device)
            mask = torch.ones((batch_size, length), dtype=torch.bool, device=self.device)  # True = absent
            if name == self.modality:
                n = min(encoded.shape[1], length)
                tokens[:, :n] = encoded[:, :n].to(self.device)
                mask[:, :n] = False
            batch[name] = {"tokens": tokens, "mask": mask}
        return batch

    def _ids(self, text: str):
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(self.device)

    def score(self, observations, spec: ScoringSpec) -> np.ndarray:
        import torch

        from captioner.utils.prompt import build_wrapper_text

        pre_text, post_text = build_wrapper_text(self.cfg.prompt, spec.system, spec.instruction)
        pre_ids = self._ids(pre_text)
        post_ids = self._ids(post_text + spec.assistant_prefix)
        out = np.zeros((len(observations), len(spec.candidates)))
        with torch.no_grad():
            batch = self._modality_batch(observations)
            with _autocast(self.device), self._lora():
                prefix = self.model.fusion_stack(batch)  # (B, n_queries, d_llm)
                embed = self.model.llm.get_input_embeddings()
                n = prefix.shape[0]
                context = torch.cat(
                    [embed(pre_ids)[None].expand(n, -1, -1).to(prefix.dtype), prefix,
                     embed(post_ids)[None].expand(n, -1, -1).to(prefix.dtype)],
                    dim=1,
                )
                for k, candidate in enumerate(spec.candidates):
                    out[:, k] = continuation_logprobs(self.model.llm, context, self._ids(candidate), embed).cpu().numpy()
        return out

    def caption(self, obs, spec: ScoringSpec, max_new_tokens: int = 160) -> str:
        import torch

        from captioner.inference import generate_caption
        from eval.attribution.views import astrobridge_raw_inputs

        raw = {self.modality: astrobridge_raw_inputs(self.modality, [obs], self.cfg)}
        with torch.no_grad(), self._lora():
            text = generate_caption(
                self.model, self.tokenizer, self.encoders, self.out_dims, self.max_tokens, self.cfg.prompt,
                self.device, raw, max_new_tokens=max_new_tokens, question=spec.instruction, system=spec.system,
            )
        return text.strip()


# --- native multimodal models ----------------------------------------------------------------


class NativeScorer:
    family = "native"

    def __init__(self, acfg, model_cfg, modality: str, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.view = str(model_cfg.view)
        if modality == "image" and self.view != "plot":
            raise ValueError("images can only be shown to a native model as a picture (view: plot)")
        model_id = str(model_cfg.hf_model_id)
        revision = model_cfg.get("revision") or None
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "left"  # every row must END at the scored tokens
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map=model_cfg.get("device_map") or {"": device},
        )
        self.model.eval()
        self.acfg = acfg
        self.modality = modality
        self.device = device
        self.merge_system = False
        self._target_lengths: dict = {}
        self._kwargs: dict | None = None

    def _inputs(self, obs, spec: ScoringSpec):
        from eval.attribution.views import native_input

        return native_input(self.modality, self.view, obs, acfg=self.acfg, instruction=spec.instruction)

    def _conversation(self, image, text: str, system: str, assistant: str | None = None) -> list[dict]:
        user = [{"type": "text", "text": text}]
        if image is not None:
            user.insert(0, {"type": "image", "image": image})
        messages = []
        if system and not self.merge_system:
            messages.append({"role": "system", "content": system})
        elif system:
            user[-1] = {"type": "text", "text": f"{system}\n\n{text}"}
        messages.append({"role": "user", "content": user})
        if assistant is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
        return messages

    def _template_kwargs(self) -> dict:
        """Tokenisation + template switches, routed the way the installed transformers expects.

        transformers >= 5 takes processor options in `processor_kwargs` and treats any other keyword
        that the chat template does not use as a processor option too (replacing `processor_kwargs`
        and dropping `padding`), so `enable_thinking` is only passed to templates that read it.
        """
        if self._kwargs is None:
            import inspect

            kwargs: dict = dict(tokenize=True, return_dict=True, return_tensors="pt")
            if "processor_kwargs" in inspect.signature(self.processor.apply_chat_template).parameters:
                kwargs["processor_kwargs"] = {"padding": True}
            else:
                kwargs["padding"] = True
            if "enable_thinking" in str(getattr(self.processor, "chat_template", "") or ""):
                kwargs["enable_thinking"] = False  # Qwen3.x: answer directly, no <think> block
            self._kwargs = kwargs
        return dict(self._kwargs)

    def _apply(self, build, *, generation: bool = False):
        kwargs = self._template_kwargs()
        if generation:
            kwargs["add_generation_prompt"] = True
        else:
            kwargs["continue_final_message"] = True
        try:
            return self.processor.apply_chat_template(build(), **kwargs)
        except Exception as exc:  # some templates refuse a system turn; retry with it folded in
            if self.merge_system:
                raise
            log.warning("chat template failed with a system turn (%s); merging it into the user turn", exc)
            self.merge_system = True
            return self.processor.apply_chat_template(build(), **kwargs)

    def _target_length(self, first_input, spec: ScoringSpec, candidate: str) -> int:
        """How many trailing tokens `candidate` occupies after the template is applied."""
        key = (spec.system, spec.assistant_prefix, candidate, self.merge_system)
        if key not in self._target_lengths:
            image, text = first_input
            full = self._apply(lambda: [self._conversation(image, text, spec.system, spec.assistant_prefix + candidate)])
            ctx = self._apply(lambda: [self._conversation(image, text, spec.system, spec.assistant_prefix)])
            full_ids, ctx_ids = full["input_ids"][0], ctx["input_ids"][0]
            n = int(full_ids.shape[0] - ctx_ids.shape[0])
            if n <= 0:
                raise ValueError(f"candidate {candidate!r} added no tokens after the template was applied")
            if not bool((full_ids[: ctx_ids.shape[0]] == ctx_ids).all()):
                log.warning("tokenisation of %r merges across the prefix boundary; scores include it", candidate)
            self._target_lengths[key] = n
        return self._target_lengths[key]

    def score(self, observations, spec: ScoringSpec) -> np.ndarray:
        import torch

        inputs = [self._inputs(o, spec) for o in observations]
        out = np.zeros((len(observations), len(spec.candidates)))
        for k, candidate in enumerate(spec.candidates):
            n_target = self._target_length(inputs[0], spec, candidate)
            assistant = spec.assistant_prefix + candidate
            enc = self._apply(lambda: [self._conversation(img, txt, spec.system, assistant) for img, txt in inputs])
            enc = enc.to(self.device)
            with torch.no_grad(), _autocast(self.device):
                logits = last_logits(self.model, n_target + 1, **enc)[:, :-1]
                out[:, k] = gather_logprobs(logits, enc["input_ids"][:, -n_target:]).cpu().numpy()
        return out

    def caption(self, obs, spec: ScoringSpec, max_new_tokens: int = 160) -> str:
        import torch

        image, text = self._inputs(obs, spec)
        enc = self._apply(lambda: [self._conversation(image, text, spec.system)], generation=True).to(self.device)
        with torch.no_grad(), _autocast(self.device):
            generated = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, enc["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def build_scorer(cfg, model_name: str, modality: str, device: str = "cuda"):
    acfg = cfg.attribution
    if model_name not in acfg.models:
        raise KeyError(f"unknown model {model_name!r}; configured: {list(acfg.models)}")
    model_cfg = acfg.models[model_name]
    if model_cfg.family == "astrobridge":
        return AstroBridgeScorer(cfg, model_cfg, modality, device)
    if model_cfg.family == "native":
        return NativeScorer(acfg, model_cfg, modality, device)
    raise ValueError(f"model {model_name!r} has unknown family {model_cfg.family!r}")

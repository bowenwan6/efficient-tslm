"""OpenTSLM-Flamingo on this repository's training and evaluation scripts.

``EfficientFlamingo`` subclasses the released ``OpenTSLMFlamingo`` (vendored unchanged under
``third_party/opentslm``, with the OpenFlamingo model code under ``third_party/open_flamingo``).
The time series never enters the prompt as tokens: a patch tokenizer and a perceiver turn all
channels of a sample into 64 latent vectors, and a gated cross-attention block in front of every
decoder layer lets the text read them. Trainable, as released: the tokenizer, the perceiver,
the gated blocks and the input embeddings; the decoder layers stay frozen and there is no LoRA.

Training batches and the loss are the released ones (``OpenTSLMFlamingo.compute_loss``). What
this class adds:

* the language model and tokenizer can be passed in, and the hard-coded choices are arguments;
* right padding for training whatever the tokenizer's default (the released label code assumes
  it; unsloth's copy of Llama-3.2-1B defaults to left padding) and left padding for batched
  generation, which the released ``generate`` gets wrong for batches larger than one;
* checkpoints that hold the trainable parameters only;
* the hooks train.py and evaluate.py call, and three read-outs for analysis: ``gates()``,
  ``cross_attention()`` and ``latents()`` / ``token_change()``.

``media_chunks`` decides where the text may look. In the released layout (``"per_series"``)
every channel text gets its own ``<image>`` marker while all channels form ONE media item.
OpenFlamingo lets a text position attend only to the media item whose index equals the number of
markers before it, so only the text between the first and the second marker (the first channel's
line) has learned cross-attention. Every later position, the question and the answer included,
has all its attention logits masked and therefore receives the plain average of the latents:
the series still reaches the answer, but the question cannot choose what to read.
``"single"`` writes one marker in front of all channel texts, so every later position attends to
the latents with learned weights. ``cross_attention()`` reports which case each position is in.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import torch
from einops import rearrange
from open_flamingo.src.flamingo_lm import FlamingoLMMixin
from open_flamingo.src.utils import extend_instance
from opentslm.model.encoder.CNNTokenizer import CNNTokenizer
from opentslm.model.llm.OpenTSLMFlamingo import OpenTSLMFlamingo
from opentslm.model.llm.TimeSeriesFlamingoWithTrainableEncoder import (
    TimeSeriesFlamingoWithTrainableEncoder,
)
from opentslm.model.llm.TimeSeriesLLM import TimeSeriesLLM
from opentslm.model_config import ENCODER_OUTPUT_DIM
from transformers import AutoModelForCausalLM, AutoTokenizer

from efficient_tslm.models.softprompt import fake_quant

MEDIA_CHUNKS = ("per_series", "single")
# what a text position gets from a gated cross-attention block
NO_MEDIA, LEARNED, AVERAGE = 0, 1, 2


def _decoder_layers_attr(llm: torch.nn.Module) -> str:
    """Where the decoder blocks live; the released code keeps a name table, Llama is 'model.layers'."""
    if hasattr(llm, "model") and hasattr(llm.model, "layers"):
        return "model.layers"
    raise ValueError(f"no decoder layer list found on {type(llm).__name__}; expected .model.layers")


class EfficientFlamingo(OpenTSLMFlamingo):
    def __init__(
        self,
        llm_id: str | None = "meta-llama/Llama-3.2-1B",
        device: str = "cuda",
        *,
        attn_implementation: str = "eager",
        patch_size: int = 4,
        max_patches: int = 1024,
        cross_attn_every_n_layers: int = 1,
        freeze_lm_embeddings: bool = False,
        media_chunks: str = "per_series",
        weight_decay_gated: float = 0.1,
        llm: torch.nn.Module | None = None,
        tokenizer: Any = None,
    ):
        # Same steps as OpenTSLMFlamingo.__init__, with the hard-coded choices made arguments.
        TimeSeriesLLM.__init__(self, device)
        if media_chunks not in MEDIA_CHUNKS:
            raise ValueError(f"media_chunks must be one of {MEDIA_CHUNKS}, got {media_chunks!r}")
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(llm_id, use_fast=True)
        if llm is None:
            # fp32 as released: the gated blocks and the embeddings are trained in place, and
            # bf16 master weights would lose small updates. bf16_compute adds autocast on top.
            llm = AutoModelForCausalLM.from_pretrained(
                llm_id, torch_dtype=torch.float32, device_map={"": device},
                attn_implementation=attn_implementation,
            )
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|endofchunk|>", "<image>"]})
        # The released code adds <PAD> only when there is no pad token. Its label code drops
        # every pad id, so a pad token that is also the end-of-text token would drop the EOS label.
        if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
            tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        tokenizer.padding_side = "right"

        extend_instance(llm, FlamingoLMMixin)
        llm.set_decoder_layers_attr_name(_decoder_layers_attr(llm))
        llm.resize_token_embeddings(len(tokenizer))

        encoder = CNNTokenizer(patch_size=patch_size, max_patches=max_patches)
        model = TimeSeriesFlamingoWithTrainableEncoder(
            SimpleNamespace(visual=encoder),
            llm,
            tokenizer.encode("<|endofchunk|>")[-1],
            tokenizer.encode("<image>")[-1],
            vis_dim=ENCODER_OUTPUT_DIM,
            cross_attn_every_n_layers=cross_attn_every_n_layers,
        )
        model.requires_grad_(False)
        model.perceiver.requires_grad_(True)
        model.lang_encoder.gated_cross_attn_layers.requires_grad_(True)
        if not freeze_lm_embeddings:
            model.lang_encoder.get_input_embeddings().requires_grad_(True)
        model.vision_encoder.requires_grad_(True)

        # the language model is already on the device; move only the parts built here
        for part in (model.vision_encoder, model.perceiver, model.lang_encoder.gated_cross_attn_layers):
            part.to(device)
        self.model = model
        self.llm = self.model
        self.text_tokenizer = tokenizer
        self.tokenizer = tokenizer
        self.patch_size = patch_size
        self.media_chunks = media_chunks
        self.weight_decay_gated = weight_decay_gated
        self.gradient_checkpointing = False
        self.bf16_compute = False
        self._quant_hooks: list = []

    # ------------------------------------------------------------------ switches
    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Kept for the scripts that call it; this model has no recompute switch (no-op)."""
        self.gradient_checkpointing = False

    def set_bf16_compute(self, enabled: bool) -> None:
        """Run the step under bf16 autocast (CUDA only); all weights stay fp32."""
        self.bf16_compute = enabled and str(self.device).startswith("cuda")

    def _compute_context(self):
        if self.bf16_compute:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ batches
    def _chunked(self, batch: list[dict]) -> list[dict]:
        """``single``: all channel texts in one chunk, so the released prompt builder writes one
        ``<image>`` marker in front of them instead of one per channel."""
        if self.media_chunks == "per_series":
            return batch
        return [{**b, "time_series_text": [" ".join(b["time_series_text"])]} for b in batch]

    def _prompt_inputs(self, batch: list[dict], side: str):
        """Prompts without answers, padded on ``side``: input ids, series, attention mask."""
        self.text_tokenizer.padding_side = side
        try:
            # the released flag is named the other way round: True returns the prompt alone
            input_ids, series, mask, _ = self.pad_and_apply_batch(self._chunked(batch), include_labels=True)
        finally:
            self.text_tokenizer.padding_side = "right"
        return input_ids, series, mask

    # ------------------------------------------------------------------ training
    def compute_loss(self, batch: list[dict]) -> torch.Tensor:
        with self._compute_context():
            return super().compute_loss(self._chunked(batch))

    def parameter_groups(
        self,
        lr_encoder: float = 2e-4,
        lr_projector: float = 1e-4,
        lr_lora: float = 1e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict]:
        """AdamW groups as in OpenTSLM's curriculum_learning.py: one base rate for every trainable
        parameter (2e-4 there), weight decay 0.1 on the gated cross-attention blocks and none on
        the rest. ``lr_encoder`` is that base rate; ``lr_projector``, ``lr_lora`` and
        ``weight_decay`` belong to the soft-prompt model and are not used."""
        m = self.model
        gated = [p for p in m.lang_encoder.gated_cross_attn_layers.parameters() if p.requires_grad]
        groups = [
            {"name": "encoder", "params": [p for p in m.vision_encoder.parameters() if p.requires_grad], "weight_decay": 0.0},
            {"name": "perceiver", "params": [p for p in m.perceiver.parameters() if p.requires_grad], "weight_decay": 0.0},
            {"name": "gated_cross_attn", "params": gated, "weight_decay": self.weight_decay_gated},
            {"name": "embeddings", "params": [p for p in m.lang_encoder.get_input_embeddings().parameters() if p.requires_grad],
             "weight_decay": 0.0},
        ]
        for g in groups:
            g["lr"] = lr_encoder
        return [g for g in groups if g["params"]]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for g in self.parameter_groups() for p in g["params"])

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate_left_padded(
        self, batch: list[dict], max_new_tokens: int = 64, **generate_kwargs
    ) -> list[str]:
        """Batched greedy decoding with the prompts padded on the left."""
        input_ids, series, mask = self._prompt_inputs(batch, "left")
        generate_kwargs.setdefault("do_sample", False)
        with self._compute_context():
            ids = self.model.generate(
                vision_x=series, lang_x=input_ids, attention_mask=mask,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.text_tokenizer.eos_token_id,
                pad_token_id=self.text_tokenizer.pad_token_id,
                **generate_kwargs,
            )
        return self.text_tokenizer.batch_decode(ids[:, input_ids.shape[1]:], skip_special_tokens=True)

    def generate(self, batch: list[dict], max_new_tokens: int = 50, **generate_kwargs) -> list[str]:
        return self.generate_left_padded(batch, max_new_tokens=max_new_tokens, **generate_kwargs)

    # ------------------------------------------------------------------ checkpoints
    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}

    def store_to_file(self, path: str = "best_model.pt") -> None:
        """The trainable parameters only (the released method writes the whole language model)."""
        torch.save({"flamingo": self.trainable_state(), "media_chunks": self.media_chunks}, path)

    def load_from_file(self, path: str = "best_model.pt") -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if "flamingo" not in ckpt:
            raise RuntimeError(f"{path} is not a checkpoint written by EfficientFlamingo.store_to_file")
        state = ckpt["flamingo"]
        expected = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if set(state) != expected:
            missing, extra = sorted(expected - set(state))[:5], sorted(set(state) - expected)[:5]
            raise RuntimeError(f"checkpoint and model disagree on the trainable parameters: "
                               f"missing {missing}, unexpected {extra}")
        if ckpt.get("media_chunks", self.media_chunks) != self.media_chunks:
            raise RuntimeError(f"checkpoint was trained with media_chunks={ckpt['media_chunks']!r}, "
                               f"the model is built with {self.media_chunks!r}")
        self.model.load_state_dict(state, strict=False)

    # ------------------------------------------------------------------ read-outs
    def gates(self) -> list[dict]:
        """tanh of the two gates of every gated cross-attention block. Both start at 0, where the
        block passes the text through unchanged."""
        return [
            {"layer": i, "attn_gate": block.attn_gate.detach().tanh().item(), "ff_gate": block.ff_gate.detach().tanh().item()}
            for i, block in enumerate(self.model.lang_encoder.gated_cross_attn_layers)
            if block is not None
        ]

    @torch.no_grad()
    def encoder_tokens(self, series: torch.Tensor) -> torch.Tensor:
        """Patch tokens of ``series`` [samples, channels, steps]: [samples, channels, patches, dim]."""
        n, c, length = series.shape
        tokens = self.model.vision_encoder(series.reshape(n * c, length).to(self.device))
        return tokens.reshape(n, c, *tokens.shape[1:])

    @torch.no_grad()
    def latents(self, series: torch.Tensor) -> torch.Tensor:
        """What the text can read of ``series`` [samples, channels, steps]: the perceiver output,
        [samples, latents, dim], one set of latents for all channels of a sample."""
        tokens = self.encoder_tokens(series)
        return self.model.perceiver(tokens.unsqueeze(1))[:, 0]

    @torch.no_grad()
    def token_change(self, series: torch.Tensor, of: str = "latents") -> float:
        """As efficient_tslm.eval.probe.token_change: mean of |v - v'| / |v| when a sample's series
        is replaced by another sample's, on the perceiver latents (``of="latents"``, what the text
        reads) or on the patch tokens (``of="tokens"``). Near 0: the series is ignored. Compare
        with an untrained model: a fresh perceiver gives a small value too, since its latents
        start from one learned vector each."""
        v = (self.latents(series) if of == "latents" else self.encoder_tokens(series)).float()
        diff = (v - v.roll(1, 0)).norm(dim=-1) / v.norm(dim=-1).clamp_min(1e-12)
        return float(diff.mean())

    @contextlib.contextmanager
    def capture_cross_attention(self):
        """Collect, for every gated block run inside the ``with``, the text-to-latent attention
        weights averaged over heads: a list of ``{"layer", "weights" [batch, text, latents],
        "state" [batch, text]}``. ``state`` is NO_MEDIA (no marker before the position: the block
        adds nothing), LEARNED (attention over the latents) or AVERAGE (every logit masked: the
        position gets the plain mean of the latents, whatever it holds)."""
        records: list[dict] = []
        handles = []
        for i, block in enumerate(self.model.lang_encoder.gated_cross_attn_layers):
            if block is None:
                continue

            def hook(module, args, kwargs, output, layer=i):
                weights, state = _text_to_latent_attention(module, *args, **kwargs)
                records.append({"layer": layer, "weights": weights.float().cpu(), "state": state.cpu()})

            handles.append(block.attn.register_forward_hook(hook, with_kwargs=True))
        try:
            yield records
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def cross_attention(self, batch: list[dict], with_answers: bool = False) -> dict:
        """One forward pass with the attention recorded.

        ``with_answers=False``: prompts only, right-padded; the last real position of a row
        (``attention_mask.sum(1) - 1``) is where the first answer token is predicted.
        ``with_answers=True``: the training layout; ``labels`` marks the answer positions.
        Returns input_ids, attention_mask, labels (or None), media_locations and ``layers`` as
        capture_cross_attention() gives them (one entry per gated block)."""
        if with_answers:
            input_ids, series, mask, labels = self.pad_and_apply_batch(self._chunked(batch), include_labels=False)
        else:
            (input_ids, series, mask), labels = self._prompt_inputs(batch, "right"), None
        with self.capture_cross_attention() as layers, self._compute_context():
            self.model(vision_x=series, lang_x=input_ids, attention_mask=mask)
        return {
            "input_ids": input_ids.cpu(), "attention_mask": mask.cpu(),
            "labels": None if labels is None else labels.cpu(),
            "media_locations": (input_ids == self.model.media_token_id).cpu(), "layers": layers,
        }

    # ------------------------------------------------------------------ latent quantization
    @torch.no_grad()
    def series_token_range(self, batches: list[list[dict]]) -> tuple[float, float]:
        """Smallest and largest value of the latents over calibration batches."""
        low, high = float("inf"), float("-inf")
        for batch in batches:
            lat = self.latents(torch.stack([b["time_series"] for b in batch])).float()
            low, high = min(low, float(lat.min())), max(high, float(lat.max()))
        return low, high

    def set_token_quantization(
        self, bits: int | None, mode: str = "series", series_range: tuple[float, float] | None = None
    ) -> dict | None:
        """Quantize the latents to ``bits`` bits over ``series_range`` (mode ``series``). The text
        embeddings are not quantized for this model; ``bits=None`` removes the quantizer."""
        for handle in self._quant_hooks:
            handle.remove()
        self._quant_hooks = []
        if bits is None:
            return None
        if mode != "series":
            raise ValueError("EfficientFlamingo quantizes the latents only: use mode 'series'")
        if series_range is None:
            raise ValueError("series_range is required: calibrate it with series_token_range()")
        self._quant_hooks.append(self.model.perceiver.register_forward_hook(
            lambda m, a, out: fake_quant(out, series_range[0], series_range[1], bits)))
        return {"bits": bits, "mode": mode, "series_range": list(series_range), "text_range": None}


def _text_to_latent_attention(module, x, media, media_locations=None, use_cached_media=False):
    """The attention weights MaskedCrossAttention.forward computes and does not return (same
    steps as open_flamingo/src/helpers.py), averaged over heads, and each position's state."""
    t_txt, (_, t_img, n) = x.shape[1], media.shape[:3]
    q = module.to_q(module.norm(x))
    k, _ = module.to_kv(rearrange(media, "b t n d -> b (t n) d")).chunk(2, dim=-1)
    q = rearrange(q, "b n (h d) -> b h n d", h=module.heads) * module.scale
    k = rearrange(k, "b n (h d) -> b h n d", h=module.heads)
    sim = torch.einsum("... i d, ... j d -> ... i j", q, k)
    state = torch.full(x.shape[:2], LEARNED, dtype=torch.long, device=x.device)
    if media_locations is not None:
        if use_cached_media:
            text_time = torch.count_nonzero(media_locations, dim=1)[:, None].expand(-1, t_txt)
        else:
            text_time = media_locations.cumsum(dim=-1)
        media_time = (torch.arange(t_img, device=x.device) + 1).repeat_interleave(n)
        op = torch.eq if module.only_attend_immediate_media else torch.ge
        allowed = op(text_time[:, None, :, None], media_time[None, None, None, :])
        sim = sim.masked_fill(~allowed, -torch.finfo(sim.dtype).max)
        state[~allowed.any(dim=-1)[:, 0]] = AVERAGE
    attn = (sim - sim.amax(dim=-1, keepdim=True)).softmax(dim=-1)
    if media_locations is not None and module.only_attend_immediate_media:
        attn = attn.masked_fill((text_time == 0)[:, None, :, None], 0.0)
        state[text_time == 0] = NO_MEDIA
    return attn.mean(dim=1), state


def build_flamingo(cfg: dict, device: str) -> EfficientFlamingo:
    """Build from the ``model:`` section of a config with ``type: flamingo``.

    Keys: llm_id, attn, patch_size, max_patches, bf16_compute, and under ``flamingo``:
    cross_attn_every_n_layers, freeze_lm_embeddings, media_chunks, weight_decay_gated. The
    soft-prompt keys (lora, loss, layout, the memory switches) do not apply and are ignored.
    """
    fl = cfg.get("flamingo", {}) or {}
    model = EfficientFlamingo(
        cfg.get("llm_id", "meta-llama/Llama-3.2-1B"),
        device,
        attn_implementation=cfg.get("attn", "eager"),
        patch_size=int(cfg.get("patch_size", 4)),
        max_patches=int(cfg.get("max_patches", 1024)),
        cross_attn_every_n_layers=int(fl.get("cross_attn_every_n_layers", 1)),
        freeze_lm_embeddings=bool(fl.get("freeze_lm_embeddings", False)),
        media_chunks=str(fl.get("media_chunks", "per_series")),
        weight_decay_gated=float(fl.get("weight_decay_gated", 0.1)),
    )
    model.set_bf16_compute(bool(cfg.get("bf16_compute", False)))
    return model

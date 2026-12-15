"""OpenTSLM-SoftPrompt with the Technique 1 and Technique 2 switches.

``EfficientSoftPrompt`` subclasses the released ``OpenTSLMSP`` (vendored unchanged under
``third_party/opentslm``). With default arguments it is the released model; each switch
changes exactly one thing:

* ``attn_implementation``: ``"eager"`` (released), ``"sdpa"``, ``"flash_attention_2"``, or
  ``"flex_channel"`` for Technique 4 (``set_sparse_attention``, models/sparse.py).
* gradient checkpointing on the LLM (released: off).
* ``loss_mode``: ``"full"`` (released: logits at every position), ``"answer_only"`` (the LM
  head runs only where a label exists) or ``"fused"`` (Liger fused linear cross-entropy,
  logits are never materialized).
* ``patch_size`` / ``max_patches`` of the encoder (released: 4 / 1024).
* ``layout`` of a training batch: ``"released"`` or ``"packed"``.

With ``layout="released"`` the batch is built exactly as the released ``compute_loss`` builds
it, so Technique 1 runs can be checked against the released loss at a fixed seed. That layout
right-pads the prompts and then appends the answers (which start with BOS), so for every
sample but the longest the first answer token is predicted from a padding position. A model
trained that way does not continue a prompt that ends in "Answer:" at inference.
``layout="packed"`` puts each answer (no BOS, ending in EOS) right after its own prompt and pads
at the end, as in standard supervised fine-tuning; the training configs use it.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any

import torch
import torch.nn.functional as F
from opentslm.model.encoder.TransformerCNNEncoder import TransformerCNNEncoder
from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP
from opentslm.model.llm.TimeSeriesLLM import TimeSeriesLLM
from opentslm.model.projector.MLPProjector import MLPProjector
from opentslm.model_config import ENCODER_OUTPUT_DIM
from torch.nn.utils.rnn import pad_sequence
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from efficient_tslm.models import sparse
from efficient_tslm.models.bypass import ConditionModel, LevelBypass
from efficient_tslm.models.tiling import tile_mlp

LOSS_MODES = ("full", "answer_only", "fused")
LAYOUTS = ("released", "packed")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class EfficientSoftPrompt(OpenTSLMSP):
    def __init__(
        self,
        llm_id: str | None = "meta-llama/Llama-3.2-1B",
        device: str = "cuda",
        *,
        attn_implementation: str = "eager",
        patch_size: int = 4,
        max_patches: int = 1024,
        torch_dtype: torch.dtype = torch.bfloat16,
        llm: torch.nn.Module | None = None,
        tokenizer: Any = None,
    ):
        # Same steps as OpenTSLMSP.__init__, with the hard-coded choices made arguments.
        TimeSeriesLLM.__init__(self, device)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(llm_id, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # pad_and_apply_batch keeps the first `length` positions of every tokenized piece, which
        # is only correct with right padding; some tokenizer configs (e.g. unsloth's copy of
        # Llama-3.2-1B) default to left padding and would hand the model padding instead of text.
        tokenizer.padding_side = "right"
        self.tokenizer = tokenizer

        if llm is None:
            llm = AutoModelForCausalLM.from_pretrained(
                llm_id,
                torch_dtype=torch_dtype,
                device_map={"": device},
                attn_implementation=attn_implementation,
            )
        self.llm = llm
        self.llm.resize_token_embeddings(len(self.tokenizer))

        self.encoder = TransformerCNNEncoder(patch_size=patch_size, max_patches=max_patches).to(device)
        self.projector = MLPProjector(
            ENCODER_OUTPUT_DIM, self.llm.config.hidden_size, device=device
        ).to(device)
        self.patch_size = patch_size

        self.lora_enabled = False
        self.original_llm = None
        for p in self.llm.parameters():
            p.requires_grad = False

        self.loss_mode = "full"
        self.layout = "released"
        self.gradient_checkpointing = False
        self.bf16_compute = False
        self.sparse_mask: str | None = None
        self.sparse_block = 128
        self.sparse_pad = 128

    # ------------------------------------------------------------------ switches
    def set_loss_mode(self, mode: str) -> None:
        if mode not in LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {LOSS_MODES}, got {mode!r}")
        self.loss_mode = mode

    def set_layout(self, layout: str) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        self.layout = layout

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self.llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.llm.config.use_cache = False
        elif self.gradient_checkpointing:
            self.llm.gradient_checkpointing_disable()
            self.llm.config.use_cache = True
        self.gradient_checkpointing = enabled

    def set_sparse_attention(self, mask: str | None, block_size: int = 128, pad_multiple: int = 128) -> None:
        """Technique 4. ``"channel"``: each channel's line and series tokens attend to the header and
        to their own channel only (models/sparse.py). Needs the LLM loaded with
        ``attn_implementation="flex_channel"`` and the packed batch layout. Training inputs are
        padded at the end to a multiple of ``pad_multiple`` tokens."""
        if mask is not None and mask not in sparse.MASKS:
            raise ValueError(f"sparse mask must be one of {sparse.MASKS} or None, got {mask!r}")
        if mask is not None and self.llm.config._attn_implementation != sparse.ATTN_NAME:
            raise ValueError(f"the {mask} mask needs the LLM loaded with attn: {sparse.ATTN_NAME}")
        if block_size < 16 or pad_multiple < 1:
            raise ValueError("block_size must be at least 16 and pad_multiple at least 1")
        self.sparse_mask = mask
        self.sparse_block = block_size
        self.sparse_pad = pad_multiple

    def segment_runs(self, batch: list[dict], with_answers: bool) -> list[list[sparse.Run]]:
        """Kind, channel and length of every run of tokens of this batch (``sparse.segment_runs``)."""
        return sparse.segment_runs(self.tokenizer, self.patch_size, batch, with_answers)

    def _sparse_inputs(self, batch, inputs_embeds, attention_mask, labels):
        """Packed inputs with the channel BlockMask in place of the 2D mask, padded to ``sparse_pad``."""
        runs = self.segment_runs(batch, with_answers=True)
        got, expect = [sum(n for _, _, n in r) for r in runs], attention_mask.sum(1).tolist()
        if got != expect:
            raise RuntimeError(f"token layout {got} disagrees with the assembled inputs {expect}")
        extra = (-inputs_embeds.shape[1]) % self.sparse_pad
        inputs_embeds = F.pad(inputs_embeds, (0, 0, 0, extra))
        labels = F.pad(labels, (0, extra), value=-100)
        layout = sparse.layout_from_runs(runs, length=inputs_embeds.shape[1]).to(self.device)
        return inputs_embeds, sparse.channel_block_mask(layout, self.sparse_block), labels

    def set_bf16_compute(self, enabled: bool) -> None:
        """Mixed precision for the trainable parts: the step runs under bf16 autocast and LoRA
        layers stop casting their input to the fp32 adapter dtype (that cast stores an fp32 copy
        of every LoRA input for the backward pass). Adapter weights stay fp32 master weights.
        The flag is set on the modules, so recomputation under checkpointing sees it too."""
        # autocast is CUDA-only here; elsewhere the flag is a no-op and PEFT keeps casting
        self.bf16_compute = enabled and str(self.device).startswith("cuda")
        for module in self.llm.modules():
            if hasattr(module, "cast_input_dtype_enabled"):
                module.cast_input_dtype_enabled = not self.bf16_compute

    def reinit_position_embedding(self, std: float) -> None:
        """Redraw the encoder's position embedding with standard deviation ``std``. The released
        code draws it with std 1, larger than the patch content it is added to (about 0.6 for
        z-scored input at 60 samples per patch); 0 starts without positions."""
        with torch.no_grad():
            if std > 0:
                self.encoder.pos_embed.normal_(0.0, std)
            else:
                self.encoder.pos_embed.zero_()

    def enable_level_bypass(self, condition=None) -> None:
        """A linear path around the encoder (models/bypass.py), off unless this is called.

        The encoder cannot pass on how large a signal is: its patch embedding has no bias and is
        followed by a LayerNorm, so with a small position embedding a series and twice that series
        give almost the same tokens. The bypass adds a linear map of each patch's mean and standard
        deviation to the projected token, after the projector: the encoder and projector are the
        released ones, and the numbers reach the language model without passing a normalisation.
        With ``condition`` (a fitted ``ConditionModel``) each token also gets the mean and standard
        deviation of its patch's residual against the operating condition.

        The layer starts at zero, lives in the projector module (trained and saved with it) and
        standardises its inputs with ``fit_level_statistics`` (training data only)."""
        if hasattr(self.projector, "level"):
            return
        # built without drawing from the global random generator, so that a run with the bypass sees
        # the same initial weights and the same batch order as the same run without it
        with torch.random.fork_rng(devices=[]):
            self.projector.level = LevelBypass(self.llm.config.hidden_size, self.patch_size, condition).to(self.device)
        self._level_inputs: dict = {}

        def remember(module, args):
            self._level_inputs["series"] = args[0]

        def add(module, args, out):
            series = self._level_inputs.pop("series", None)
            residual = self._level_inputs.pop("residual", None)
            if series is None or series.shape[0] != out.shape[0]:
                return out
            if residual is not None and residual.shape != series.shape:
                residual = None
            return out + module.level(series, residual).to(out.dtype)

        self.encoder.register_forward_pre_hook(remember)
        self.projector.register_forward_hook(add)

    def _residual_stream(self, batch: list[dict]) -> torch.Tensor | None:
        """Residual of every series of the batch against the operating condition, in the order and
        padding in which ``pad_and_apply_batch`` hands the series to the encoder."""
        level = getattr(self.projector, "level", None)
        if level is None or level.condition is None:
            return None
        rows = []
        device_type = str(self.device).split(":")[0]
        # in float32 whatever the compute precision: the residual is a small difference of two
        # numbers of ordinary size, which bf16 would round away
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False) if device_type == "cuda" else contextlib.nullcontext():
            for sample in batch:
                series = sample["time_series"]
                if len(series) == 0:
                    continue
                if not torch.is_tensor(series) or series.dim() != 2:
                    raise ValueError("the condition residual needs every channel of a sample at the same length")
                rows.append(level.condition.residual(series.to(self.device, torch.float32)))
        if not rows:
            return None
        longest = max(r.shape[1] for r in rows)
        longest += -longest % self.patch_size
        return torch.cat([torch.nn.functional.pad(r, (0, longest - r.shape[1])) for r in rows])

    def pad_and_apply_batch(self, batch: list[dict]):
        if hasattr(self.projector, "level"):
            self._level_inputs["residual"] = self._residual_stream(batch)
        if not hasattr(self.projector, "deep"):
            return super().pad_and_apply_batch(batch)
        self._deep_features = {}
        out = super().pad_and_apply_batch(batch)
        # where each sample's series tokens sit in its prompt, and what goes there in deeper layers
        self._deep_batch = (self.segment_runs(batch, with_answers=False),
                            [self._deep_features[j] for j in self.deep_encoder_layers])
        return out

    # ------------------------------------------------------------------ DeepStack
    def enable_deepstack(self, encoder_layers: tuple[int, ...] = (1, 3, 5)) -> None:
        """DeepStack for time-series tokens, after Qwen3-VL. The output of each listed encoder
        layer passes through its own LayerNorm and linear map. The result is added to the hidden
        states at the series positions after decoder layers 0, 1, 2, ... in turn. The series still
        enter at the input as before. The linear maps start at zero, so the model starts identical
        to the one without them. They live in the projector module, trained and saved with it.

        Positions come from ``segment_runs`` (the order ``pad_and_apply_batch`` assembles a
        prompt): from 0 in right-padded rows (training, the attention checks), after the padding in
        left-padded ones (generation). Decoding steps after the prompt get nothing. Each batch from
        ``pad_and_apply_batch`` serves one prompt pass of the decoder."""
        if hasattr(self.projector, "deep"):
            return
        layers = self.encoder.encoder.layers
        # a level added after the last decoder layer would reach no later position
        if len(encoder_layers) >= len(self._decoder().layers) or max(encoder_layers) >= len(layers):
            raise ValueError("every DeepStack level must come before the last decoder layer, from an existing encoder layer")
        dim, hidden = layers[0].linear1.in_features, self.llm.config.hidden_size
        with torch.random.fork_rng(devices=[]):   # same initial weights and batches as without it
            maps = []
            for _ in encoder_layers:
                linear = torch.nn.Linear(dim, hidden)
                torch.nn.init.zeros_(linear.weight)
                torch.nn.init.zeros_(linear.bias)
                maps.append(torch.nn.Sequential(torch.nn.LayerNorm(dim), linear))
            self.projector.deep = torch.nn.ModuleList(maps).to(self.device)
        self.deep_encoder_layers = tuple(int(j) for j in encoder_layers)
        self._deep_features, self._deep_batch, self._deep_active = {}, None, None
        stack = self.encoder.encoder

        # The stack's own loop, keeping the outputs of the chosen layers. A forward hook on an encoder
        # layer would turn off PyTorch's fused fast path in evaluation and change the numbers.
        def forward(src, mask=None, src_key_padding_mask=None, is_causal=None):
            if mask is not None or src_key_padding_mask is not None:
                raise ValueError("DeepStack expects the encoder without masks, as OpenTSLM calls it")
            out = src
            for j, layer in enumerate(stack.layers):
                out = layer(out, src_mask=None, is_causal=False, src_key_padding_mask=None)
                if j in self.deep_encoder_layers:
                    self._deep_features[j] = out
            return stack.norm(out) if stack.norm is not None else out

        stack.forward = forward
        decoder = self._decoder()
        decoder.register_forward_pre_hook(self._place_deepstack, with_kwargs=True)
        for k in range(len(self.deep_encoder_layers)):
            decoder.layers[k].register_forward_hook(functools.partial(self._add_deepstack, k))

    def _decoder(self):
        model = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        return model.model

    def _place_deepstack(self, module, args, kwargs):
        """Before the decoder runs: the rows and positions that get each DeepStack level."""
        self._deep_active = None
        embeds, mask = kwargs.get("inputs_embeds"), kwargs.get("attention_mask")
        if self._deep_batch is None or embeds is None or embeds.shape[1] < 2:
            return None   # decoding steps after the prompt, or no series batch
        (runs, features), self._deep_batch = self._deep_batch, None   # one prompt pass per batch
        if embeds.shape[0] != len(runs):
            raise ValueError("DeepStack got a different batch than pad_and_apply_batch built")
        rows, cols = [], []
        length = embeds.shape[1]
        for i, row in enumerate(runs):
            # a prompt starts at 0 (right padding: training rows, checks) unless everything before
            # its last n positions is padding (left padding: generation, even with prompt positions
            # hidden from attention)
            n_prompt, pos = sum(n for _, _, n in row), 0
            if mask is not None and mask.dim() == 2 and length > n_prompt and not mask[i, : length - n_prompt].any():
                pos = length - n_prompt
            for kind, _, n in row:
                if kind == sparse.SERIES:
                    cols.append(torch.arange(pos, pos + n))
                    rows.append(torch.full((n,), i))
                pos += n
        rows, cols = torch.cat(rows).to(embeds.device), torch.cat(cols).to(embeds.device)
        if len(rows) != features[0].shape[0] * features[0].shape[1] or int(cols.max()) >= embeds.shape[1]:
            raise ValueError("DeepStack positions do not match the series tokens of this batch")
        values = [deep(f.reshape(-1, f.shape[-1])) for deep, f in zip(self.projector.deep, features)]
        self._deep_active = (rows, cols, values)
        return None

    def _add_deepstack(self, k, module, args, out):
        if self._deep_active is None:
            return None
        rows, cols, values = self._deep_active
        hidden = out[0] if isinstance(out, tuple) else out
        hidden = hidden.index_put((rows, cols), values[k].to(hidden.dtype), accumulate=True)
        return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

    @torch.no_grad()
    def fit_level_statistics(self, samples: list[dict]) -> None:
        """Set the bypass's standardisation from ``samples`` (training samples only)."""
        level = self.projector.level
        series = torch.cat([s["time_series"].to(self.device, torch.float32) for s in samples])
        series = torch.nn.functional.pad(series, (0, -series.shape[1] % self.patch_size))
        residual = self._residual_stream(samples)
        level.set_statistics(level.features(series, residual))

    def set_token_norm(self, target: float | None) -> None:
        """Rescale every time-series token to L2 norm ``target`` before it enters the language
        model (``None``: as the projector gives them, about 15-23 against about 0.9 for a text
        embedding). The direction of a token is kept; only its length is fixed."""
        if getattr(self, "_token_norm_hook", None) is not None:
            self._token_norm_hook.remove()
        self._token_norm_hook = None
        if target is not None:
            self._token_norm_hook = self.projector.register_forward_hook(
                lambda m, a, out: out * (target / out.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(out.dtype))

    def set_encoder_checkpointing(self, enabled: bool) -> None:
        """Recompute each of the encoder's transformer layers in the backward pass."""
        for layer in self.encoder.encoder.layers:
            if enabled and not hasattr(layer, "_plain_forward"):
                layer._plain_forward = layer.forward
                layer.forward = functools.partial(_checkpointed, layer._plain_forward)
            elif not enabled and hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward
                del layer._plain_forward

    def set_tiled_mlp(self, chunk_tokens: int) -> None:
        """Run every decoder MLP over sequence chunks of ``chunk_tokens`` (see tiling.py)."""
        backbone, _ = self._backbone_and_head()
        for layer in backbone.layers:
            tile_mlp(layer.mlp, chunk_tokens)

    def enable_liger_kernels(self) -> None:
        """Liger's fused RMSNorm, SwiGLU and RoPE kernels on the loaded Llama (instance patch)."""
        from liger_kernel.transformers import apply_liger_kernel_to_llama

        model = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        apply_liger_kernel_to_llama(
            rope=True, rms_norm=True, swiglu=True, cross_entropy=False,
            fused_linear_cross_entropy=False, model=model,
        )

    # ------------------------------------------------------------------ input-token quantization
    @torch.no_grad()
    def series_token_range(self, batches: list[list[dict]]) -> tuple[float, float]:
        """Smallest and largest value of the projected time-series tokens over calibration batches."""
        low, high = float("inf"), float("-inf")
        seen = []
        handle = self.projector.register_forward_hook(lambda m, a, out: seen.append(out.detach().float()))
        try:
            for batch in batches:
                self.pad_and_apply_batch(batch)
        finally:
            handle.remove()
        for t in seen:
            low, high = min(low, float(t.min())), max(high, float(t.max()))
        return low, high

    def set_token_quantization(
        self, bits: int | None, mode: str = "series", series_range: tuple[float, float] | None = None
    ) -> dict | None:
        """Quantize what enters the language model to ``bits`` bits with fixed ranges.

        ``series``: only the time-series tokens (the projector output), over ``series_range``.
        ``separate``: time-series tokens over ``series_range`` and text embeddings over the range
        of the embedding matrix, each with its own scale. ``shared``: both over the union of the
        two ranges, i.e. one scale for the whole input. ``bits=None`` removes the quantizers.
        Returns the ranges in use."""
        for handle in getattr(self, "_quant_hooks", []):
            handle.remove()
        self._quant_hooks = []
        if bits is None:
            return None
        if mode not in ("series", "separate", "shared"):
            raise ValueError(f"mode must be series, separate or shared, got {mode!r}")
        if series_range is None:
            raise ValueError("series_range is required: calibrate it with series_token_range()")
        weight = self.llm.get_input_embeddings().weight
        text_range = (float(weight.min()), float(weight.max()))
        if mode == "shared":
            series_range = text_range = (min(series_range[0], text_range[0]), max(series_range[1], text_range[1]))
        self._quant_hooks.append(self.projector.register_forward_hook(
            lambda m, a, out: fake_quant(out, series_range[0], series_range[1], bits)))
        if mode != "series":
            self._quant_hooks.append(self.llm.get_input_embeddings().register_forward_hook(
                lambda m, a, out: fake_quant(out, text_range[0], text_range[1], bits)))
        return {"bits": bits, "mode": mode, "series_range": list(series_range), "text_range": list(text_range)}

    @torch.no_grad()
    def quantize_llm_weights(self, bits: int, group_size: int | None = None) -> dict:
        """Merge the LoRA adapters into the language model, then round the weight of every linear
        layer in its decoder layers with ``fake_quant_weight``. The embeddings, the output head,
        the encoder and the projector keep their precision. Changes the weights in place."""
        merged = False
        if self.lora_enabled and hasattr(self.llm, "merge_adapter"):
            self.llm.merge_adapter()
            merged = True
        layers = parameters = 0
        for name, module in self.llm.named_modules():
            if isinstance(module, torch.nn.Linear) and ".layers." in name and "lora_" not in name:
                module.weight.copy_(fake_quant_weight(module.weight, bits, group_size))
                layers += 1
                parameters += module.weight.numel()
        return {"weight_bits": bits, "group_size": group_size, "layers": layers, "parameters": parameters,
                "lora_merged": merged}

    def _compute_context(self):
        if self.bf16_compute and str(self.device).startswith("cuda"):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ training
    def parameter_groups(
        self,
        lr_encoder: float = 2e-4,
        lr_projector: float = 1e-4,
        lr_lora: float = 1e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict]:
        """AdamW groups with OpenTSLM's defaults (LoRA uses the projector rate there)."""
        groups = [
            {"name": "encoder", "params": [p for p in self.encoder.parameters() if p.requires_grad], "lr": lr_encoder},
            {"name": "projector", "params": [p for p in self.projector.parameters() if p.requires_grad], "lr": lr_projector},
        ]
        if self.lora_enabled:
            groups.append({"name": "lora", "params": self.get_lora_parameters(), "lr": lr_lora})
        for g in groups:
            g["weight_decay"] = weight_decay
        return [g for g in groups if g["params"]]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for g in self.parameter_groups() for p in g["params"])

    def _inputs_with_answers(self, batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Released layout from OpenTSLMSP.compute_loss: prompt, then answer tokens, labels on answers."""
        answers = [b["answer"] for b in batch]
        inputs_embeds, attention_mask = self.pad_and_apply_batch(batch)
        batch_size, prompt_len, _ = inputs_embeds.size()

        ans_tok = self.tokenizer(answers, return_tensors="pt", padding=True, truncation=True)
        ans_ids = ans_tok.input_ids.to(self.device, non_blocking=True)
        ans_mask = ans_tok.attention_mask.to(self.device, non_blocking=True)
        ans_emb = self.llm.get_input_embeddings()(ans_ids)

        inputs_embeds = torch.cat([inputs_embeds, ans_emb], dim=1)
        attention_mask = torch.cat([attention_mask, ans_mask], dim=1)
        labels = torch.full(
            (batch_size, attention_mask.size(1)), -100, device=self.device, dtype=torch.long
        )
        labels[:, prompt_len:] = ans_ids
        return inputs_embeds, attention_mask, labels

    def _packed_inputs(self, batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each answer directly after its own prompt; one padding block at the end of the row."""
        prompt_embeds, prompt_mask = self.pad_and_apply_batch(batch)
        answer_ids = self.tokenizer([b["answer"] for b in batch], add_special_tokens=False)["input_ids"]
        embed = self.llm.get_input_embeddings()
        rows, labels = [], []
        for i, (n, ids) in enumerate(zip(prompt_mask.sum(dim=1).tolist(), answer_ids)):
            ids = torch.tensor(ids, device=self.device, dtype=torch.long)
            rows.append(torch.cat([prompt_embeds[i, :n], embed(ids)], dim=0))
            labels.append(torch.cat([torch.full((n,), -100, device=self.device, dtype=torch.long), ids]))
        mask = [torch.ones(len(lab), device=self.device, dtype=torch.long) for lab in labels]
        return (
            pad_sequence(rows, batch_first=True),
            pad_sequence(mask, batch_first=True),
            pad_sequence(labels, batch_first=True, padding_value=-100),
        )

    def _backbone_and_head(self):
        model = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        return model.model, model.lm_head

    def compute_loss(self, batch: list[dict]) -> torch.Tensor:
        with self._compute_context():
            return self._compute_loss(batch)

    def _compute_loss(self, batch: list[dict]) -> torch.Tensor:
        if self.sparse_mask and self.layout != "packed":
            raise ValueError("sparse attention needs layout: packed")
        if self.layout == "released" and self.loss_mode == "full":
            return super().compute_loss(batch)

        build = self._inputs_with_answers if self.layout == "released" else self._packed_inputs
        # The record_function ranges name the phases in a torch.profiler trace; they cost
        # nothing when no profiler is running.
        with record_function("assemble_inputs"):
            inputs_embeds, attention_mask, labels = build(batch)
        if self.sparse_mask:
            with record_function("sparse_mask"):
                inputs_embeds, attention_mask, labels = self._sparse_inputs(batch, inputs_embeds, attention_mask, labels)
        if self.loss_mode == "full":
            with record_function("llm_forward"):
                return self.llm(
                    inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels,
                    return_dict=True,
                ).loss
        backbone, lm_head = self._backbone_and_head()
        with record_function("llm_forward"):
            hidden = backbone(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False
            ).last_hidden_state
        # position t predicts token t + 1, as in transformers' causal LM loss
        shift_hidden = hidden[:, :-1, :]
        shift_labels = labels[:, 1:]

        if self.loss_mode == "answer_only":
            with record_function("loss"):
                keep = shift_labels != -100
                logits = lm_head(shift_hidden[keep]).float()
                return F.cross_entropy(logits, shift_labels[keep])

        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        with record_function("loss"):
            return loss_fn(
                lm_head.weight,
                shift_hidden.reshape(-1, shift_hidden.size(-1)),
                shift_labels.reshape(-1),
            )

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate_left_padded(
        self, batch: list[dict], max_new_tokens: int = 64, **generate_kwargs
    ) -> list[str]:
        """Batched greedy decoding.

        The released ``generate`` right-pads the prompt embeddings, which is only correct for
        batch size 1. Here each row is moved to the right edge so new tokens follow real text.
        """
        embeds, mask = self.pad_and_apply_batch(batch)
        batch_size, length, hidden = embeds.shape
        left_embeds = embeds.new_zeros(batch_size, length, hidden)
        left_mask = mask.new_zeros(batch_size, length)
        for i, n in enumerate(mask.sum(dim=1).tolist()):
            left_embeds[i, length - n :] = embeds[i, :n]
            left_mask[i, length - n :] = 1
        generate_kwargs.setdefault("do_sample", False)
        # with bf16_compute the LoRA layers no longer cast their input, so generation needs the
        # same autocast as the training step
        with self._compute_context():
            ids = self.llm.generate(
                inputs_embeds=left_embeds,
                attention_mask=left_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                **generate_kwargs,
            )
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    @torch.no_grad()
    def generate_sparse(self, sample: dict, max_new_tokens: int = 64) -> str:
        """Greedy decoding of one sample under the channel mask: the prompt is prefilled with the
        BlockMask, and every new token attends to the whole cache, as answer tokens do in training."""
        if not self.sparse_mask:
            raise ValueError("generate_sparse needs set_sparse_attention('channel')")
        embeds, mask = self.pad_and_apply_batch([sample])
        runs = self.segment_runs([sample], with_answers=False)
        if sum(n for _, _, n in runs[0]) != int(mask.sum()):
            raise RuntimeError("token layout disagrees with the assembled prompt")
        layout = sparse.layout_from_runs(runs).to(self.device)
        block_mask = sparse.channel_block_mask(layout.padded((-layout.length) % self.sparse_block),
                                               self.sparse_block, seq_len=layout.length)
        embed = self.llm.get_input_embeddings()
        ids: list[int] = []
        with self._compute_context():
            out = self.llm(inputs_embeds=embeds, attention_mask=block_mask, use_cache=True)
            for _ in range(max_new_tokens):
                nxt = out.logits[:, -1].argmax(-1)
                ids.append(int(nxt))
                if ids[-1] == self.tokenizer.eos_token_id:
                    break
                out = self.llm(inputs_embeds=embed(nxt)[:, None], past_key_values=out.past_key_values, use_cache=True)
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def fake_quant(x: torch.Tensor, low: float, high: float, bits: int) -> torch.Tensor:
    """Uniform quantization of ``x`` to ``2**bits`` levels between ``low`` and ``high`` (values
    outside are clipped), returned in the dtype of ``x``."""
    if high <= low:
        return x
    steps = 2**bits - 1
    scale = (high - low) / steps
    q = torch.round((x.float().clamp(low, high) - low) / scale)
    return (q * scale + low).to(x.dtype)


def fake_quant_weight(weight: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """Round-to-nearest quantization of a linear weight (outputs, inputs) to ``2**bits`` levels:
    one scale and one integer zero point per output row, or per group of ``group_size`` inputs
    within a row (the usual W8 and W4-g128 formats; weights are dequantized back to the dtype of
    ``weight``, so only the rounding is simulated)."""
    rows, cols = weight.shape
    if group_size and cols % group_size:
        raise ValueError(f"{cols} inputs do not split into groups of {group_size}")
    w = weight.float().reshape(rows, cols // group_size, group_size) if group_size else weight.float()
    low, high = w.amin(dim=-1, keepdim=True), w.amax(dim=-1, keepdim=True)
    top = 2**bits - 1
    scale = ((high - low) / top).clamp(min=1e-8)
    zero = torch.round(-low / scale).clamp(0, top)
    q = (torch.round(w / scale) + zero).clamp(0, top)
    return ((q - zero) * scale).reshape(rows, cols).to(weight.dtype)


def _checkpointed(fn, *args, **kwargs):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False, **kwargs)
    return fn(*args, **kwargs)


def build_model(cfg: dict, device: str) -> EfficientSoftPrompt:
    """Build from the ``model:`` section of a config.

    Keys: llm_id, llm_dtype (bfloat16 or float32), attn, patch_size, max_patches, lora {enabled, r, alpha, dropout, targets},
    gradient_checkpointing, loss, layout, and the extra memory switches bf16_compute,
    encoder_checkpointing, liger, tiled_mlp_chunk, level_bypass (with condition_residual: a
    file from scripts/fit_condition_model.py), deepstack {encoder_layers}. ``attn: flex_channel`` with
    ``sparse: {mask: channel, block: 128, pad_multiple: 128}`` turns on Technique 4
    (models/sparse.py). ``type: flamingo`` builds the Flamingo model instead
    (models/flamingo.py, its own keys).
    """
    if cfg.get("type", "softprompt") == "flamingo":
        from efficient_tslm.models.flamingo import build_flamingo  # needs the "flamingo" extra

        return build_flamingo(cfg, device)
    if cfg.get("attn") == sparse.ATTN_NAME:
        sparse.register()
    dtype_name = cfg.get("llm_dtype", "bfloat16")
    llm_dtypes = {"bfloat16": torch.bfloat16, "float32": torch.float32}
    if dtype_name not in llm_dtypes:
        raise ValueError(f"Unsupported LLM dtype {dtype_name!r}; expected bfloat16 or float32")
    model = EfficientSoftPrompt(
        cfg.get("llm_id", "meta-llama/Llama-3.2-1B"),
        device,
        attn_implementation=cfg.get("attn", "eager"),
        patch_size=int(cfg.get("patch_size", 4)),
        max_patches=int(cfg.get("max_patches", 1024)),
        torch_dtype=llm_dtypes[dtype_name],
    )
    lora = cfg.get("lora", {}) or {}
    if lora.get("enabled", True):
        model.enable_lora(
            lora_r=int(lora.get("r", 16)),
            lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=list(lora.get("targets", LORA_TARGETS)),
        )
    model.set_loss_mode(cfg.get("loss", "full"))
    model.set_layout(cfg.get("layout", "released"))
    model.set_gradient_checkpointing(bool(cfg.get("gradient_checkpointing", False)))
    if cfg.get("liger"):
        model.enable_liger_kernels()  # before tiling, which wraps whatever mlp.forward is
    if cfg.get("tiled_mlp_chunk"):
        model.set_tiled_mlp(int(cfg["tiled_mlp_chunk"]))
    model.set_encoder_checkpointing(bool(cfg.get("encoder_checkpointing", False)))
    model.set_bf16_compute(bool(cfg.get("bf16_compute", False)))
    if cfg.get("pos_init_std") is not None:
        model.reinit_position_embedding(float(cfg["pos_init_std"]))
    if cfg.get("level_bypass"):
        condition = ConditionModel.load(cfg["condition_residual"]) if cfg.get("condition_residual") else None
        model.enable_level_bypass(condition)
    if cfg.get("token_norm") is not None:
        model.set_token_norm(float(cfg["token_norm"]))
    if cfg.get("deepstack"):
        model.enable_deepstack(tuple(cfg["deepstack"].get("encoder_layers", (1, 3, 5))))
    if cfg.get("sparse"):
        sp = cfg["sparse"]
        model.set_sparse_attention(sp.get("mask", "channel"), block_size=int(sp.get("block", 128)),
                                   pad_multiple=int(sp.get("pad_multiple", 128)))
    return model

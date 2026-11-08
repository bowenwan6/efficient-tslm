"""Analytical peak-memory estimate for one training step of OpenTSLM-SoftPrompt on Llama-3.2-1B.

Byte counts follow what PyTorch autograd saves (frozen linear inputs are not saved, LoRA-A
inputs are; SDPA saves q, k, v, output and log-sum-exp; eager attention saves the fp32 softmax
and the bf16 attention weights). It is an estimate to plan runs and to compare against
measurements, not a substitute for them. Returns bytes (1e9 = GB, 2**30 = GiB).
"""

from __future__ import annotations

from dataclasses import dataclass

H, FF, LAYERS, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 2048, 8192, 16, 32, 8, 64, 128256
LLM_PARAMS = VOCAB * H + LAYERS * (H * H + 2 * H * KV_HEADS * HEAD_DIM + H * H + 3 * H * FF) + H
ENCODER_PARAMS = 2_375_424  # TransformerCNNEncoder (patch 4, 1024 positions) + MLPProjector
LORA_SHAPES = {
    "none": [],
    "attention": [(H, H), (H, KV_HEADS * HEAD_DIM), (H, KV_HEADS * HEAD_DIM), (H, H)],
    "all": [(H, H), (H, KV_HEADS * HEAD_DIM), (H, KV_HEADS * HEAD_DIM), (H, H), (H, FF), (H, FF), (FF, H)],
}


@dataclass
class Setting:
    tokens: int
    attn: str = "eager"  # "eager" or "sdpa"
    checkpointing: bool = False
    loss: str = "full"  # "full", "answer_only" or "fused"
    lora: str = "all"  # "none", "attention" or "all"
    lora_rank: int = 16
    answer_tokens: int = 128


def lora_params(setting: Setting) -> int:
    return LAYERS * sum(setting.lora_rank * (i + o) for i, o in LORA_SHAPES[setting.lora])


def estimate_bytes(s: Setting) -> dict[str, float]:
    per_tok = 4 * H + 2 * H + 2 * H + 2 * 2 * KV_HEADS * HEAD_DIM + 2 * H  # attention block
    if s.attn == "eager":
        per_tok += 2 * 2 * H  # repeat_kv materializes K and V for all heads
    per_tok += 4 * H + 3 * 2 * FF  # MLP block
    if s.lora == "all":
        per_tok += 2 * H + 2 * FF  # LoRA-A inputs of gate/up and down
    if s.attn == "eager":
        quad_saved, quad_transient = 6 * HEADS * s.tokens**2, 4 * HEADS * s.tokens**2
    else:
        quad_saved, quad_transient = 4 * HEADS * s.tokens, 0
    if s.checkpointing:
        acts = LAYERS * 2 * H * s.tokens + per_tok * s.tokens + quad_saved + quad_transient
    else:
        acts = LAYERS * (per_tok * s.tokens + quad_saved) + quad_transient
    encoder_acts = 0.3e9 * max(1.0, s.tokens / 4950)
    logits = {"full": 10 * VOCAB * s.tokens, "answer_only": 10 * VOCAB * s.answer_tokens, "fused": 0.6e9}[s.loss]
    weights = 2 * LLM_PARAMS
    optimizer = 16 * (lora_params(s) + ENCODER_PARAMS)
    total = (weights + optimizer + acts + encoder_acts + logits) * 1.10 + 1.0e9
    return {
        "weights": weights,
        "optimizer": optimizer,
        "activations": acts + encoder_acts,
        "logits": logits,
        "total": total,
    }

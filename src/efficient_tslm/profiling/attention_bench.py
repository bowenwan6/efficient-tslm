"""Technique 4 benchmarks: the attention kernel alone, and whole training steps, dense against the channel mask.

Kernel (``kernel_rows``): one attention call of Llama-3.2-1B's shape (32 query heads, 8 key-value
heads, head dim 64) over one EngineMT token layout, three ways:

* ``sdpa``: what the dense model runs, ``F.scaled_dot_product_attention`` with ``is_causal`` and
  ``enable_gqa`` (Transformers' SDPA path for a batch without padding);
* ``flex_causal``: FlexAttention with the causal mask, the kernel family of the channel mask;
* ``flex_channel``: FlexAttention with the channel mask (models/sparse.py).

The forward pass, and forward plus backward, are timed after a warm-up (which also compiles), with
CUDA events on a GPU. Effective TFLOP/s count useful work only: 4 x heads x head_dim FLOPs per
query-key pair the mask keeps in the forward pass, 2.5 times that in the backward pass
(FlashAttention's convention); blocks the kernel computes and then masks out are not counted.
``max_abs_err`` compares the forward output with SDPA: causal SDPA for ``flex_causal``; SDPA with the
mask written out as a boolean matrix for ``flex_channel``, up to ``check_max_tokens`` tokens (the
matrix takes tokens^2 bytes).

Steps (``step_rows``): training steps of one model with the channel mask off (``dense``: the
attention function then calls Transformers' SDPA path, the same call as ``attn: sdpa``) and on
(``channel``), measured by ``profiling.memory.run_steps`` as in scripts/memory_sweep.py. For every
input and repeat the two arms run one after the other, so a slow drift of the GPU affects both alike.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from collections.abc import Callable, Iterator, Sequence

import torch
import torch.nn.functional as F

from efficient_tslm.models import sparse
from efficient_tslm.profiling.memory import StepStats, count_tokens, run_steps
from efficient_tslm.utils import GIB

VARIANTS = ("sdpa", "flex_causal", "flex_channel")
ARMS = ("dense", "channel")
BACKWARD_FLOPS = 2.5  # backward FLOPs per forward FLOP


def attention_flops(pairs: float, heads: int, head_dim: int, backward: bool = False) -> float:
    """FLOPs of attention over ``pairs`` query-key pairs: two matmuls of 2 x head_dim FLOPs per pair and
    head in the forward pass; with ``backward``, forward plus backward."""
    forward = 4.0 * heads * head_dim * pairs
    return forward * (1 + BACKWARD_FLOPS) if backward else forward


def timed(fn: Callable[[], object], warmup: int, iters: int, device: torch.device | str) -> list[float]:
    """Milliseconds of each of ``iters`` calls of ``fn`` after ``warmup`` calls; CUDA events on a GPU,
    wall time elsewhere."""
    cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            times.append(1000 * (time.perf_counter() - t0))
    return times


def _first_line(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ''}"


def _sdpa_flash(q, k, v, gqa: bool) -> bool:
    """Whether SDPA can run FlashAttention on these inputs (the backend it prefers)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        with torch.no_grad(), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            F.scaled_dot_product_attention(q[:, :, :128], k[:, :, :128], v[:, :, :128], is_causal=True, enable_gqa=gqa)
        return True
    except RuntimeError:
        return False


def kernel_rows(
    runs: Sequence[sparse.Run],
    *,
    heads: int = 32,
    kv_heads: int = 8,
    head_dim: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    block: int = 128,
    warmup: int = 5,
    iters: int = 20,
    variants: Sequence[str] = VARIANTS,
    check_max_tokens: int = 16384,
    kernel_options: dict | None = None,
    seed: int = 0,
) -> list[dict]:
    """One row per variant for the token layout ``runs`` (one sample); see the module docstring."""
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants {sorted(unknown)}; choose from {VARIANTS}")
    device = torch.device(device)
    cuda = device.type == "cuda"
    layout = sparse.layout_from_runs([runs])
    n = layout.length
    share = sparse.kept_share(layout, block)
    causal_pairs = n * (n + 1) / 2
    on_device = layout.to(device)

    # BlockMasks as the model builds them for a prompt: the layout padded to whole blocks, the actual length
    def channel_mask():
        return sparse.channel_block_mask(on_device.padded((-n) % block), block, seq_len=n)

    causal = sparse.layout_from_runs([[(sparse.QUESTION, -1, n)]]).to(device)
    masks = {"flex_channel": channel_mask(),
             "flex_causal": sparse.channel_block_mask(causal.padded((-n) % block), block, seq_len=n)}
    mask_build_ms = statistics.median(timed(channel_mask, 1, 5, device))

    torch.manual_seed(seed)
    q = torch.randn(1, heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, kv_heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, kv_heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    grad_out = torch.randn(1, heads, n, head_dim, device=device, dtype=dtype)
    gqa = kv_heads != heads
    flex = sparse.flex_kernel(device)

    def call(variant: str) -> torch.Tensor:
        if variant == "sdpa":
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
        return flex(q, k, v, block_mask=masks[variant], enable_gqa=gqa, kernel_options=kernel_options)

    reference: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        try:
            reference["flex_causal"] = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
            if "flex_channel" in variants and n <= check_max_tokens:
                keep = sparse.allowed(on_device)[:, None]
                rep = heads // kv_heads
                reference["flex_channel"] = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=keep)
                del keep
        except torch.OutOfMemoryError:
            pass  # rows without max_abs_err

    rows = []
    for variant in variants:
        dense_variant = variant != "flex_channel"
        pairs = causal_pairs if dense_variant else share["kept_pairs"] * causal_pairs
        row: dict = {
            "variant": variant, "tokens": n, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "dtype": str(dtype).removeprefix("torch."), "block": block, "device": torch.cuda.get_device_name(device) if cuda else device.type,
            "kept_pairs": 1.0 if dense_variant else round(share["kept_pairs"], 5),
            "kept_blocks": 1.0 if dense_variant else round(share["kept_blocks"], 5),
            "full_blocks": "" if dense_variant else round(share["full_blocks"], 5),
            "mask_build_ms": "" if dense_variant else round(mask_build_ms, 2),
            "sdpa_flash": _sdpa_flash(q, k, v, gqa) if variant == "sdpa" and cuda else "",
            "status": "ok", "error": "", "max_abs_err": "",
            "fwd_ms": "", "fwd_ms_min": "", "fwd_ms_max": "", "fwd_bwd_ms": "", "fwd_bwd_ms_min": "", "fwd_bwd_ms_max": "",
            "fwd_tflops": "", "fwd_bwd_tflops": "", "peak_allocated_gib": "",
            "speedup_fwd_vs_sdpa": "", "speedup_fwd_bwd_vs_sdpa": "", "warmup": warmup, "iters": iters,
        }
        try:
            with torch.no_grad():
                out = call(variant)
                if variant in reference:
                    row["max_abs_err"] = float((out.float() - reference[variant].float()).abs().max())
                del out
                fwd = timed(lambda: call(variant), warmup, iters, device)  # noqa: B023 - called right here
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            both = timed(lambda: torch.autograd.grad(call(variant), (q, k, v), grad_out), warmup, iters, device)  # noqa: B023
        except torch.OutOfMemoryError as exc:
            row.update(status="oom", error=_first_line(exc))
        except Exception as exc:  # a kernel that does not compile or run here; recorded, the others still run
            row.update(status="error", error=_first_line(exc))
        else:
            fwd_ms, both_ms = statistics.median(fwd), statistics.median(both)
            row.update(
                fwd_ms=round(fwd_ms, 4), fwd_ms_min=round(min(fwd), 4), fwd_ms_max=round(max(fwd), 4),
                fwd_bwd_ms=round(both_ms, 4), fwd_bwd_ms_min=round(min(both), 4), fwd_bwd_ms_max=round(max(both), 4),
                fwd_tflops=round(attention_flops(pairs, heads, head_dim) / fwd_ms / 1e9, 2),
                fwd_bwd_tflops=round(attention_flops(pairs, heads, head_dim, backward=True) / both_ms / 1e9, 2),
                peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / GIB, 3) if cuda else "",
            )
        rows.append(row)
    base = next((r for r in rows if r["variant"] == "sdpa" and r["status"] == "ok"), None)
    for row in rows:
        if base is not None and row["status"] == "ok":
            row["speedup_fwd_vs_sdpa"] = round(base["fwd_ms"] / row["fwd_ms"], 3)
            row["speedup_fwd_bwd_vs_sdpa"] = round(base["fwd_bwd_ms"] / row["fwd_bwd_ms"], 3)
    return rows


def _compiled_graphs() -> int:
    try:
        from torch._dynamo.utils import counters
    except ImportError:  # pragma: no cover - torch without dynamo
        return 0
    return int(counters["stats"]["unique_graphs"])


def step_rows(
    model,
    inputs: Sequence[tuple[str, list[dict]]],
    *,
    arms: Sequence[str] = ARMS,
    warmup: int = 3,
    steps: int = 5,
    repeats: int = 3,
    columns: dict | None = None,
    stop_after_failure: bool = True,
) -> Iterator[list[dict]]:
    """Training steps of ``model`` (built with the channel mask) with the mask off and on, for each
    named batch in ``inputs`` (short to long). Yields the rows of each input as soon as it is done, one
    per arm that ran, with the columns of scripts/memory_sweep.py (``columns`` adds fixed ones, e.g. the config's switches):
    ``step_ms`` is the median of the repeats' medians and ``step_ms_repeats`` lists them; peak memory
    is the largest of the repeats. An arm that runs out of memory or fails stops there
    (``stop_after_failure``)."""
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms {sorted(unknown)}; choose from {ARMS}")
    if not getattr(model, "sparse_mask", None):
        raise ValueError("build the model with the channel mask (sparse: in its config); the dense arm turns it off")
    mask, block, pad = model.sparse_mask, model.sparse_block, model.sparse_pad
    model.train()
    optimizer = torch.optim.AdamW([p for g in model.parameter_groups() for p in g["params"]], lr=2e-4, weight_decay=0.1)
    failed: set[str] = set()
    try:
        for name, batch in inputs:
            measured: dict[str, list[StepStats]] = {}
            graphs: dict[str, int] = {}
            for _ in range(repeats):
                for arm in arms:
                    if arm in failed:
                        continue
                    model.set_sparse_attention(mask if arm == "channel" else None, block, pad)
                    before = _compiled_graphs()
                    stats = run_steps(model, batch, optimizer, warmup, steps)
                    graphs[arm] = graphs.get(arm, 0) + _compiled_graphs() - before
                    measured.setdefault(arm, []).append(stats)
                    if stats.status != "ok" and stop_after_failure:
                        failed.add(arm)
            yield list(_step_rows_of(model, name, batch, measured, graphs, mask, block, pad, warmup, steps, columns))
    finally:
        model.set_sparse_attention(mask, block, pad)


def _step_rows_of(model, name, batch, measured, graphs, mask, block, pad, warmup, steps, columns) -> Iterator[dict]:
    tokens = count_tokens(model, batch)
    runs = model.segment_runs(batch, with_answers=True)
    packed = max(sum(n for _, _, n in r) for r in runs)
    padded = -(-packed // pad) * pad
    kept = sparse.kept_share(sparse.layout_from_runs(runs, length=padded), block)["kept_blocks"]
    for arm, done in measured.items():
        ok = [s for s in done if s.status == "ok"]
        bad = next((s for s in done if s.status != "ok"), None)
        step_ms = statistics.median(s.step_ms for s in ok) if ok else math.nan
        channel = arm == "channel"
        yield {
            **(columns or {}), "run": arm, "input": name, "attn": sparse.ATTN_NAME if channel else "sdpa",
            "gradient_checkpointing": model.gradient_checkpointing, "loss_mode": model.loss_mode,
            "lora": model.lora_enabled, "patch_size": model.patch_size, "bf16_compute": model.bf16_compute,
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), **tokens,
            "status": bad.status if bad else "ok",
            "peak_allocated_gib": max(s.peak_allocated_gib for s in done),
            "peak_reserved_gib": max(s.peak_reserved_gib for s in done),
            "step_ms": round(step_ms, 1), "last_loss": done[-1].last_loss, "error": bad.error if bad else "",
            "losses": "|".join(s.losses for s in done),
            "tokens_per_s": round(tokens["total_tokens"] / (step_ms / 1000), 1) if ok else "",
            "warmup": warmup, "steps": steps,
            "sparse_mask": mask if channel else "none", "repeats": len(done),
            "step_ms_repeats": ";".join(str(s.step_ms) for s in done),
            "sequence_tokens": padded if channel else packed, "kept_blocks": round(kept, 5) if channel else 1.0,
            "compiled_graphs": graphs.get(arm, 0),
        }

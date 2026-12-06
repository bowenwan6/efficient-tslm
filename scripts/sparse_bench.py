#!/usr/bin/env python
"""Technique 4 timing: the attention kernel alone, and whole training steps, dense against the channel mask.

    python scripts/sparse_bench.py kernel --tokenizer meta-llama/Llama-3.2-1B --out results/sparse
    python scripts/sparse_bench.py steps --config configs/train/sp_lora_p4_history_channel.yaml --out results/memory

Inputs are stage-3 EngineMT questions over a 10-cycle history in the prompt format of
data/enginemt.py, with random series (``enginemt_history_sample``). ``--history-steps`` keeps that
many steps of every cycle; the default 60 180 360 600 gives about 5.6k, 15.5k, 30.4k and 50.2k
tokens at 4 samples per token.

``kernel``: one attention call of Llama-3.2-1B's shape, three ways: SDPA as the dense model runs it,
FlexAttention with the causal mask, FlexAttention with the channel mask; forward, and forward plus
backward (profiling/attention_bench.py). Needs the tokenizer only. Writes <time>_sparse_kernel.csv.

``steps``: training steps of the model in ``--config``, which must have the channel mask
(``sparse:``), once with the mask off (SDPA, the same call as ``attn: sdpa``) and once with it on,
``--repeats`` times each, alternating. Writes <time>_<config name>_steps.csv with the columns of
scripts/memory_sweep.py plus the mask columns, so plot_memory.py and the W&B import read it like
a memory sweep (keep it out of the kernel CSV's folder).

Next to each CSV, <time>_<name>.env.json records the GPU, software versions, inputs, dtype, warm-up
and repetitions. ``TORCH_LOGS=recompiles`` prints every recompilation; the step CSV counts the
graphs compiled while each row was measured. ``--kernel-options`` passes tile sizes to
FlexAttention, e.g. ``'{"BLOCK_M": 64, "BLOCK_N": 64}'`` on a GPU with less shared memory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import NUM_CHANNELS
from efficient_tslm.data.synthetic import enginemt_history_sample
from efficient_tslm.models import build_model, sparse
from efficient_tslm.profiling.attention_bench import ARMS, VARIANTS, kernel_rows, step_rows
from efficient_tslm.utils import (
    append_csv,
    default_device,
    env_info,
    seed_everything,
    timestamp,
    write_json,
)


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # as EfficientSoftPrompt sets it
    return tokenizer


def run_kernel(args, stamp: str) -> None:
    tokenizer = load_tokenizer(args.tokenizer)
    dtype = getattr(torch, args.dtype)
    csv_path = Path(args.out) / f"{stamp}_sparse_kernel.csv"
    write_json(csv_path.with_suffix(".env.json"), {"env": env_info(), "config": {
        "name": "sparse_kernel", "tokenizer": args.tokenizer,
        "inputs": {"kind": "enginemt_history", "history_steps": args.history_steps, "channels": NUM_CHANNELS,
                   "patch_size": args.patch_size, "seed": args.seed},
        "measure": {"variants": args.variants, "heads": args.heads, "kv_heads": args.kv_heads, "head_dim": args.head_dim,
                    "dtype": args.dtype, "block": args.block, "warmup": args.warmup, "iters": args.iters,
                    "check_max_tokens": args.check_max_tokens, "kernel_options": sparse.KERNEL_OPTIONS},
    }})
    for steps in args.history_steps:
        sample = enginemt_history_sample(steps, tokenizer.eos_token, seed=args.seed)
        runs = sparse.segment_runs(tokenizer, args.patch_size, [sample], with_answers=True)[0]
        rows = kernel_rows(runs, heads=args.heads, kv_heads=args.kv_heads, head_dim=args.head_dim, dtype=dtype,
                           device=args.device, block=args.block, warmup=args.warmup, iters=args.iters,
                           variants=args.variants, check_max_tokens=args.check_max_tokens,
                           kernel_options=sparse.KERNEL_OPTIONS, seed=args.seed)
        for row in rows:
            append_csv(csv_path, {"history_steps_per_cycle": steps, **row})
            err = f"{row['max_abs_err']:.1e}" if row["max_abs_err"] != "" else "-"
            print(f"{steps:4d} steps/cycle {row['tokens']:6d} tokens {row['variant']:12s} {row['status']:5s} "
                  f"fwd {row['fwd_ms']!s:>9} ms  fwd+bwd {row['fwd_bwd_ms']!s:>9} ms  "
                  f"x{row['speedup_fwd_bwd_vs_sdpa']!s:>6} vs sdpa  {row['fwd_bwd_tflops']!s:>7} TFLOP/s  "
                  f"err {err}  {row['error']}", flush=True)
    print(f"results: {csv_path}")


def run_steps_bench(args, stamp: str) -> None:
    cfg = load_config(args.config, args.set)
    model_cfg = cfg["model"]
    if not model_cfg.get("sparse"):
        raise SystemExit(f"{args.config} has no sparse: section; use the channel config (the dense arm turns the mask off)")
    seed_everything(args.seed)
    model = build_model(model_cfg, args.device)
    name = f"{cfg['name']}_steps"
    csv_path = Path(args.out) / f"{stamp}_{name}.csv"
    write_json(csv_path.with_suffix(".env.json"), {"env": env_info(), "config": {
        "name": name, "model": model_cfg,
        "inputs": {"kind": "enginemt_history", "history_steps": args.history_steps, "channels": NUM_CHANNELS,
                   "patch_size": model.patch_size, "seed": args.seed},
        "measure": {"arms": args.arms, "warmup": args.warmup, "steps": args.steps, "repeats": args.repeats,
                    "seed": args.seed, "kernel_options": sparse.KERNEL_OPTIONS},
    }})
    eos = model.get_eos_token()
    inputs = [(f"emt_history_S{s}", [enginemt_history_sample(s, eos, seed=args.seed)]) for s in args.history_steps]
    columns = {"config": name, "encoder_checkpointing": bool(model_cfg.get("encoder_checkpointing", False)),
               "tiled_mlp_chunk": model_cfg.get("tiled_mlp_chunk") or "", "liger": bool(model_cfg.get("liger", False))}
    for rows in step_rows(model, inputs, arms=args.arms, warmup=args.warmup, steps=args.steps,
                          repeats=args.repeats, columns=columns):
        for row in rows:  # written as each input finishes
            append_csv(csv_path, row)
        if not rows:
            continue
        parts = [f"{rows[0]['input']:16s} {rows[0]['total_tokens']:6d} tokens"]
        for r in rows:
            parts.append(f"{r['run']} {r['status']} {r['step_ms']} ms [{r['step_ms_repeats']}] "
                         f"{r['peak_allocated_gib']} GiB, {r['compiled_graphs']} graphs")
        arms = {r["run"]: r for r in rows}
        dense, channel = arms.get("dense"), arms.get("channel")
        if dense and channel and dense["status"] == channel["status"] == "ok":
            parts.append(f"speedup x{dense['step_ms'] / channel['step_ms']:.2f}")
            if dense["peak_allocated_gib"] > 0:  # measured on a GPU only
                parts.append(f"memory {channel['peak_allocated_gib'] / dense['peak_allocated_gib']:.0%} of dense")
        print(" | ".join(parts), flush=True)
    print(f"results: {csv_path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--history-steps", type=int, nargs="+", default=[60, 180, 360, 600],
                        help="steps kept from each of the 10 cycles (600 = the whole history)")
    common.add_argument("--device", default=None, help="default: cuda if available")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--kernel-options", type=json.loads, default=None, help="FlexAttention kernel options, JSON")

    k = sub.add_parser("kernel", parents=[common], help="the attention call alone")
    k.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B", help="Hugging Face id or local folder")
    k.add_argument("--patch-size", type=int, default=4)
    k.add_argument("--heads", type=int, default=32)
    k.add_argument("--kv-heads", type=int, default=8)
    k.add_argument("--head-dim", type=int, default=64)
    k.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    k.add_argument("--block", type=int, default=128)
    k.add_argument("--warmup", type=int, default=5)
    k.add_argument("--iters", type=int, default=20)
    k.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    k.add_argument("--check-max-tokens", type=int, default=16384,
                   help="compare the channel kernel with masked SDPA up to this many tokens (tokens^2 bytes)")
    k.add_argument("--out", default="results/sparse")

    s = sub.add_parser("steps", parents=[common], help="whole training steps of the model in --config")
    s.add_argument("--config", required=True, help="a config with the channel mask")
    s.add_argument("--set", nargs="*", default=[], help="overrides, e.g. model.tiled_mlp_chunk=8192")
    s.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    s.add_argument("--warmup", type=int, default=3)
    s.add_argument("--steps", type=int, default=5)
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--out", default="results/memory")
    args = ap.parse_args(argv)

    args.device = args.device or default_device()
    sparse.KERNEL_OPTIONS = args.kernel_options
    stamp = timestamp()
    print(json.dumps(env_info(), indent=1), flush=True)
    if args.mode == "kernel":
        run_kernel(args, stamp)
    else:
        run_steps_bench(args, stamp)


if __name__ == "__main__":
    main()

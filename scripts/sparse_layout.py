#!/usr/bin/env python
"""Token layout and block sparsity of the channel mask (Technique 4) on EngineMT inputs, from the tokenizer alone.

    python scripts/sparse_layout.py --tokenizer unsloth/Llama-3.2-1B --history-steps 60 180 360 600

No model weights and no EngineMT data: prompts are built by data/enginemt.py from random windows
(``enginemt_history_sample``), so the text has the real format (header, "Channel c, mean m, std s:"
lines, question) and the series have the real length. For every history length it prints
the tokens per kind, the share of causal query-key pairs and of blocks the mask keeps, how long the
block tables take to build, and the step time the Technique 1 fit predicts with and without the mask.

The fit: step seconds = a*n + b*n^2 over the eight lengths of
results/2026-11-08_h200/memory/20261108-074719_t1_long.csv (H200, SDPA, all Technique 1 switches,
batch 1). The prediction assumes the n^2 part shrinks with the share of kept blocks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from efficient_tslm.data.synthetic import enginemt_history_sample
from efficient_tslm.models import sparse

FIT_A, FIT_B = 2.91e-5, 9.39e-10  # seconds per token and per token^2 (see the module docstring)


def measure(tokenizer, steps: int, patch: int, block: int) -> dict:
    sample = enginemt_history_sample(steps, tokenizer.eos_token)
    runs = sparse.segment_runs(tokenizer, patch, [sample], with_answers=True)
    layout = sparse.layout_from_runs(runs)
    tokens = {name: sum(n for k, _, n in runs[0] if k == code) for code, name in enumerate(sparse.KIND_NAMES[:5])}
    start = time.perf_counter()
    sparse.channel_block_mask(layout.padded((-layout.length) % block), block, seq_len=layout.length)
    build_ms = 1000 * (time.perf_counter() - start)
    share = sparse.kept_share(layout, block)
    n = layout.length
    dense_s = FIT_A * n + FIT_B * n * n
    sparse_s = FIT_A * n + FIT_B * n * n * share["kept_blocks"]
    return {
        "history_steps_per_cycle": steps, "tokens": n, "tokens_by_kind": tokens,
        "line_tokens_per_channel": sorted({nn for k, _, nn in runs[0] if k == sparse.LINE}),
        "kept_pairs": round(share["kept_pairs"], 4), "kept_blocks": round(share["kept_blocks"], 4),
        "full_blocks": round(share["full_blocks"], 4), "block_table_build_ms": round(build_ms, 1),
        "dense_mask_bytes": n * n, "block_table_bytes": 4 * 2 * (-(-n // block)) ** 2,
        "fit_step_ms_dense": round(1000 * dense_s, 1), "fit_step_ms_channel": round(1000 * sparse_s, 1),
        "predicted_speedup": round(dense_s / sparse_s, 2), "attention_share_dense": round(FIT_B * n * n / dense_s, 3),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--history-steps", type=int, nargs="+", default=[60, 180, 360, 600])
    ap.add_argument("--patch-size", type=int, default=4)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--out", type=Path, help="write the rows as JSON here")
    args = ap.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    rows = [measure(tokenizer, steps, args.patch_size, args.block) for steps in args.history_steps]
    for r in rows:
        print(f"{r['history_steps_per_cycle']:4d} steps/cycle  {r['tokens']:6d} tokens  "
              f"kept pairs {100 * r['kept_pairs']:5.1f}%  kept blocks {100 * r['kept_blocks']:5.1f}%  "
              f"tables {r['block_table_build_ms']:7.1f} ms  fit {r['fit_step_ms_dense']:7.1f} -> "
              f"{r['fit_step_ms_channel']:7.1f} ms ({r['predicted_speedup']}x)  {r['tokens_by_kind']}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

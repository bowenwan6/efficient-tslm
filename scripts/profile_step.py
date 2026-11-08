#!/usr/bin/env python
"""Profile training steps of one memory-sweep run: torch.profiler trace and a CUDA memory snapshot.

    python scripts/profile_step.py --config configs/memory/t1_sweep.yaml --run released --length 360
    python scripts/profile_step.py --config configs/memory/t1_sweep.yaml --run sdpa_answer_logits_ckpt --length 360

Writes results/profile/<time>_<run>_L<length>/:
  trace.json.gz          open in https://ui.perfetto.dev or chrome://tracing
  ops.txt                operators sorted by GPU time and by GPU memory
  memory_snapshot.pickle drag into https://pytorch.org/memory_viz
  meta.json              run settings, token counts, peak memory, software versions
"""

from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from efficient_tslm.config import deep_merge, load_config
from efficient_tslm.data.synthetic import enginemt_like_sample
from efficient_tslm.models import build_model
from efficient_tslm.profiling import count_tokens
from efficient_tslm.utils import (
    GIB,
    default_device,
    env_info,
    seed_everything,
    timestamp,
    write_json,
)


def _table(prof, keys: list[str], rows: int) -> str:
    for key in keys:
        try:
            return prof.key_averages().table(sort_by=key, row_limit=rows)
        except (KeyError, AttributeError, ValueError):
            continue
    return prof.key_averages().table(row_limit=rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="run name inside the config")
    ap.add_argument("--length", type=int, required=True, help="time steps per channel")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--out", default="results/profile")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    run = next(r for r in cfg["runs"] if r["name"] == args.run)
    model_cfg = deep_merge(cfg["model"], {k: v for k, v in run.items() if k not in ("name", "measure", "model")})
    model_cfg = deep_merge(model_cfg, run.get("model", {}))
    seed_everything(0)
    model = build_model(model_cfg, default_device())
    model.train()
    params = [p for g in model.parameter_groups() for p in g["params"]]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.1)
    channels = int(cfg.get("inputs", {}).get("channels", 33))
    batch = [enginemt_like_sample(args.length, model.get_eos_token(), channels, model.patch_size)]
    tokens = count_tokens(model, batch)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        loss.backward()
        optimizer.step()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    out = Path(args.out) / f"{timestamp()}_{args.run}_L{args.length}"
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_snapshot:
        torch.cuda.memory._record_memory_history(max_entries=100_000)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True) as prof:
        for _ in range(args.steps):
            with record_function("train_step"):
                step()
        torch.cuda.synchronize()
    if not args.no_snapshot:
        torch.cuda.memory._dump_snapshot(str(out / "memory_snapshot.pickle"))
        torch.cuda.memory._record_memory_history(enabled=None)

    raw = out / "trace.json"
    prof.export_chrome_trace(str(raw))
    with raw.open("rb") as src, gzip.open(out / "trace.json.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()
    (out / "ops.txt").write_text(
        "== by GPU time ==\n"
        + _table(prof, ["device_time_total", "cuda_time_total"], 30)
        + "\n\n== by GPU memory ==\n"
        + _table(prof, ["self_device_memory_usage", "self_cuda_memory_usage"], 20)
        + "\n"
    )
    write_json(out / "meta.json", {
        "run": run, "model": model_cfg, "length": args.length, "tokens": tokens,
        "steps": args.steps, "warmup": args.warmup,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "env": env_info(),
    })
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

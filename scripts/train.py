#!/usr/bin/env python
"""Fine-tune OpenTSLM-SoftPrompt, or the question-only baseline, on EngineMT-QA.

    python scripts/train.py --config configs/train/sp_lora_p60.yaml
    python scripts/train.py --config configs/train/question_only.yaml --set train.max_minutes=30

Writes runs/<time>_<name>/ with train_log.csv, checkpoint.pt (encoder, projector, LoRA) and
the resolved config. ``train.max_minutes`` stops cleanly at a time budget.

Every log row carries ``order_hash``, a hash of all sample ids seen so far: two runs that log
the same hash at a step have trained on the same samples in the same order up to that step, and ``token_change`` (see token_change()),
which falls towards 0 if the encoder stops passing information about its input.
``train.lora_frozen_steps: N`` trains the encoder and projector alone for the first N steps.
``train.profile: {start: 100, steps: 10}`` records those optimizer steps with torch.profiler
into runs/<run>/profile/ (trace, operator tables and a time summary).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import time
import zlib
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import collate, dataset_from_config, read_split_pairs
from efficient_tslm.eval.probe import token_change
from efficient_tslm.models import build_model
from efficient_tslm.profiling.trace import summarize_trace
from efficient_tslm.train import linear_warmup_decay
from efficient_tslm.utils import (
    GIB,
    append_csv,
    default_device,
    env_info,
    seed_everything,
    timestamp,
    write_json,
)


def load_train_pairs(data_cfg: dict, seed: int):
    split = json.loads(Path(data_cfg["split"]).read_text())
    pairs = read_split_pairs(data_cfg["root"], split, "train")
    stages = data_cfg.get("stages")
    if stages:
        pairs = [p for p in pairs if p.stage in set(stages)]
    max_pairs = data_cfg.get("max_train_pairs")
    if max_pairs and len(pairs) > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    return pairs


def sample_id(sample: dict) -> str:
    """Stable id of one question: jsonl line, stage and a checksum of the question and its answer."""
    text = sample["post_prompt"] + "\n" + sample["reference"]
    return f"{sample['row']}/{sample['stage']}/{zlib.crc32(text.encode()):08x}"


def probe_series(dataset, count: int, seed: int = 1234) -> torch.Tensor | None:
    """Series of ``count`` fixed training samples, [count, channels, steps], for token_change()."""
    if count <= 0 or not dataset.use_signal:
        return None
    rng = random.Random(seed)
    idx = rng.sample(range(len(dataset)), min(count, len(dataset)))
    return torch.stack([dataset[i]["time_series"] for i in idx])


def _table(events, keys: tuple[str, ...], rows: int = 40) -> str:
    for key in keys:
        try:
            return events.table(sort_by=key, row_limit=rows)
        except (KeyError, AttributeError, ValueError):
            continue
    return events.table(row_limit=rows)


def save_profile(prof, out: Path, steps: int, wall_s: float) -> dict:
    """Trace, operator tables and the time per training phase of the profiled steps."""
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "trace.json"
    prof.export_chrome_trace(str(trace))
    with trace.open("rb") as src, gzip.open(f"{trace}.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    trace.unlink()
    events = prof.key_averages()
    (out / "ops_by_gpu_time.txt").write_text(_table(events, ("device_time_total", "cuda_time_total")))
    (out / "ops_by_cpu_time.txt").write_text(_table(events, ("cpu_time_total",)))
    # from the trace: operator averages merge a range's host and GPU copies under one name
    summary = {"wall_ms_per_step": round(wall_s * 1e3 / steps, 2), **summarize_trace(f"{trace}.gz", steps)}
    write_json(out / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tr, data = cfg["train"], cfg["data"]
    seed = int(tr.get("seed", 0))
    seed_everything(seed)
    device = default_device()
    run_dir = Path(args.out) / f"{timestamp()}_{cfg['name']}"
    write_json(run_dir / "config.json", {"config": cfg, "env": env_info()})

    model = build_model(cfg["model"], device)
    # task: computed reads its own question file (data/computed.py), not the EngineMT-QA question files
    pairs = [] if data.get("task") == "computed" else load_train_pairs(data, seed)
    dataset = dataset_from_config(pairs, data, eos_token=model.get_eos_token(), train=True, seed=seed)
    if getattr(getattr(model, "projector", None), "level", None) is not None and getattr(dataset, "use_signal", True):
        # model.level_bypass: its inputs are standardised with statistics of training samples only
        picks = random.Random(seed).sample(range(len(dataset)), min(256, len(dataset)))
        model.fit_level_statistics([dataset[i] for i in picks])
    if tr.get("save_initial"):
        # the model as training starts: the "untrained model" of the attention checks (eval/attention.py)
        model.store_to_file(str(run_dir / "checkpoint_init.pt"))
    workers = int(tr.get("num_workers", 4))
    loader = DataLoader(
        dataset, batch_size=int(tr["batch_size"]), shuffle=True, num_workers=workers,
        collate_fn=collate, drop_last=True, persistent_workers=workers > 0,
    )
    accum = int(tr.get("grad_accum", 1))
    epoch_steps = (len(loader) // accum) * int(tr.get("epochs", 1))
    total_steps = int(tr.get("max_steps") or epoch_steps)  # where the run stops
    # schedule: epoch keeps the learning-rate schedule over the full epochs even when max_steps
    # or max_minutes stops the run earlier, so runs cut at the same step are comparable.
    schedule_steps = epoch_steps if tr.get("schedule") == "epoch" else total_steps
    groups = model.parameter_groups(
        lr_encoder=float(tr.get("lr_encoder", 2e-4)),
        lr_projector=float(tr.get("lr_projector", 1e-4)),
        lr_lora=float(tr.get("lr_lora", 1e-4)),
        weight_decay=float(tr.get("weight_decay", 1e-2)),
    )
    params = [p for g in groups for p in g["params"]]
    # train.lora_frozen_steps: train the encoder and projector alone first (LLM frozen, LoRA not
    # updated), as OpenTSLM's first curriculum stages do, then switch LoRA on
    lora_params = [p for g in groups if g.get("name") == "lora" for p in g["params"]]
    lora_frozen_steps = int(tr.get("lora_frozen_steps", 0))
    if lora_frozen_steps and lora_params:
        for p in lora_params:
            p.requires_grad_(False)
    probe = probe_series(dataset, int(tr.get("probe_samples", 32)))
    optimizer = torch.optim.AdamW(groups)
    scheduler = linear_warmup_decay(optimizer, schedule_steps, float(tr.get("warmup_frac", 0.03)))
    print(f"{len(dataset)} training pairs, {total_steps} optimizer steps (schedule {schedule_steps}), "
          f"{sum(p.numel() for p in params):,} trainable parameters")

    model.train()
    max_seconds = float(tr.get("max_minutes", 0)) * 60
    log_every, save_every = int(tr.get("log_every", 20)), int(tr.get("save_every", 0))
    prof_cfg = tr.get("profile") or {}
    prof_start, prof_steps = int(prof_cfg.get("start", 0)), int(prof_cfg.get("steps", 0))
    prof, prof_t0, prof_summary = None, 0.0, None
    order = hashlib.sha1()
    start, step, micro, seen = time.time(), 0, 0, 0
    running, since_log, data_wait = 0.0, 0, 0.0
    stop = False
    while not stop:
        batches = iter(loader)
        while True:
            fetch_t0 = time.perf_counter()
            with record_function("fetch"):
                batch = next(batches, None)
            if batch is None:
                break
            data_wait += time.perf_counter() - fetch_t0
            order.update(("|".join(sample_id(s) for s in batch) + ";").encode())
            with record_function("forward"):
                loss = model.compute_loss(batch)
            with record_function("backward"):
                (loss / accum).backward()
            running += float(loss.detach())
            micro += 1
            since_log += 1
            seen += len(batch)
            if micro % accum:
                continue
            with record_function("optimizer"):
                grad_norm = clip_grad_norm_(params, float(tr.get("grad_clip", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if lora_frozen_steps and step == lora_frozen_steps:
                for p in lora_params:
                    p.requires_grad_(True)
                print(f"step {step}: LoRA switched on", flush=True)
            if prof_steps and step == prof_start:
                activities = [ProfilerActivity.CPU]
                if torch.cuda.is_available():
                    activities.append(ProfilerActivity.CUDA)
                    torch.cuda.synchronize()
                prof = profile(activities=activities)
                prof.start()
                prof_t0 = time.perf_counter()
            elif prof is not None and step == prof_start + prof_steps:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                prof.stop()
                prof_summary = save_profile(prof, run_dir / "profile", prof_steps, time.perf_counter() - prof_t0)
                print({"profile": prof_summary}, flush=True)
                prof = None
            elapsed = time.time() - start
            if step % log_every == 0 or step == total_steps:
                row = {
                    "step": step, "samples": seen, "loss": round(running / since_log, 4),
                    "grad_norm": round(float(grad_norm), 3), "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": round(elapsed, 1), "samples_per_s": round(seen / elapsed, 2),
                    "data_wait_s": round(data_wait, 1),
                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2) if torch.cuda.is_available() else -1,
                    "order_hash": order.hexdigest()[:12],
                    "token_change": round(token_change(model, probe), 5) if probe is not None else "",
                    "lora_training": bool(lora_params) and (not lora_frozen_steps or step >= lora_frozen_steps),
                }
                append_csv(run_dir / "train_log.csv", row)
                print(row, flush=True)
                running, since_log = 0.0, 0
            if save_every and step % save_every == 0:
                model.store_to_file(str(run_dir / "checkpoint.pt"))
            if step >= total_steps or (max_seconds and elapsed > max_seconds):
                stop = True
                break
    model.store_to_file(str(run_dir / "checkpoint.pt"))
    write_json(run_dir / "summary.json", {
        "steps": step, "samples": seen, "schedule_steps": schedule_steps,
        "minutes": round((time.time() - start) / 60, 1), "data_wait_minutes": round(data_wait / 60, 2),
        "order_hash": order.hexdigest(), "profile": prof_summary,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2) if torch.cuda.is_available() else None,
    })
    print(f"saved {run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()

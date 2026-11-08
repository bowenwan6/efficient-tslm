#!/usr/bin/env python
"""Fine-tune OpenTSLM-SoftPrompt, or the question-only baseline, on EngineMT-QA.

    python scripts/train.py --config configs/train/sp_lora_p60.yaml
    python scripts/train.py --config configs/train/question_only.yaml --set train.max_minutes=30

Writes runs/<time>_<name>/ with train_log.csv, checkpoint.pt (encoder, projector, LoRA) and
the resolved config. ``train.max_minutes`` stops cleanly at a time budget.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import EngineMTQADataset, collate, read_split_pairs
from efficient_tslm.models import build_model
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
    pairs = load_train_pairs(data, seed)
    use_signal = bool(data.get("use_signal", True))
    dataset = EngineMTQADataset(
        pairs,
        Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal,
        denoise=data.get("denoise"),
        eos_token=model.get_eos_token(),
    )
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
    optimizer = torch.optim.AdamW(groups)
    scheduler = linear_warmup_decay(optimizer, schedule_steps, float(tr.get("warmup_frac", 0.03)))
    print(f"{len(pairs)} training pairs, {total_steps} optimizer steps (schedule {schedule_steps}), "
          f"{sum(p.numel() for p in params):,} trainable parameters")

    model.train()
    max_seconds = float(tr.get("max_minutes", 0)) * 60
    log_every, save_every = int(tr.get("log_every", 20)), int(tr.get("save_every", 0))
    start, step, micro, running, seen = time.time(), 0, 0, 0.0, 0
    stop = False
    while not stop:
        for batch in loader:
            loss = model.compute_loss(batch)
            (loss / accum).backward()
            running += float(loss.detach())
            micro += 1
            seen += len(batch)
            if micro % accum:
                continue
            grad_norm = clip_grad_norm_(params, float(tr.get("grad_clip", 1.0)))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            elapsed = time.time() - start
            if step % log_every == 0 or step == total_steps:
                row = {
                    "step": step, "samples": seen, "loss": round(running / (log_every * accum), 4),
                    "grad_norm": round(float(grad_norm), 3), "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": round(elapsed, 1), "samples_per_s": round(seen / elapsed, 2),
                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2) if torch.cuda.is_available() else -1,
                }
                append_csv(run_dir / "train_log.csv", row)
                print(row, flush=True)
                running = 0.0
            if save_every and step % save_every == 0:
                model.store_to_file(str(run_dir / "checkpoint.pt"))
            if step >= total_steps or (max_seconds and elapsed > max_seconds):
                stop = True
                break
    model.store_to_file(str(run_dir / "checkpoint.pt"))
    write_json(run_dir / "summary.json", {"steps": step, "samples": seen, "schedule_steps": schedule_steps,
                                          "minutes": round((time.time() - start) / 60, 1)})
    print(f"saved {run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()

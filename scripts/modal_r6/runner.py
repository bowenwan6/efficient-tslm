"""Single-card R6 training, epoch validation, and checkpoint evaluation."""

from __future__ import annotations

import csv
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from efficient_tslm.data.computed import load_computed
from efficient_tslm.data.enginemt import collate
from efficient_tslm.eval.computed import run_conditions, summarize
from efficient_tslm.models import build_model
from efficient_tslm.train import linear_warmup_decay
from efficient_tslm.utils import GIB, append_csv, seed_everything


class BudgetExpired(Exception):
    """End this allocation after persisting the training state."""


def write_json(path, obj):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise BudgetExpired


def require_a10():
    if torch.version.cuda is None or torch.cuda.device_count() != 1:
        raise RuntimeError("This run requires exactly one NVIDIA CUDA GPU.")
    device = torch.cuda.get_device_name()
    if "A10" not in device or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected one A10 with BF16 support, received {device}.")


def order_for_epoch(length, seed, epoch, batch_size, offset=0):
    order = torch.randperm(length, generator=torch.Generator().manual_seed(seed + epoch))
    return order[offset * batch_size : length // batch_size * batch_size].tolist()


def save_state(path, model, optimizer, scheduler, step):
    weights = io.BytesIO()
    model.store_to_file(weights)
    temporary = path.with_suffix(".partial")
    torch.save({
        "weights": weights.getvalue(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "step": step, "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(), "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
    }, temporary)
    temporary.replace(path)


@torch.no_grad()
def validate(model, dataset, batch_size, limit, deadline):
    model.eval()
    indices = list(range(len(dataset)))
    if limit and limit < len(indices):
        indices = sorted(random.Random(0).sample(indices, limit))
    loss = 0.0
    for start in range(0, len(indices), batch_size):
        check_time(deadline)
        batch = [dataset[i] for i in indices[start : start + batch_size]]
        loss += model.compute_loss(batch).item() * len(batch)

    records = run_conditions(model, dataset, ("own", "far", "swap"), batch_size=batch_size,
                             limit=limit or None, seed=0, log=lambda _: check_time(deadline))
    return {"validation_loss": loss / len(indices), "quality": summarize(records), "questions": len(indices)}


def assessment(run, epoch):
    rows = [json.loads((run / f"epoch-{e:02d}.json").read_text()) for e in range(1, epoch + 1)]

    def quality(row):
        q = row["quality"]
        return (row["validation_loss"], q["own"]["pooled"]["accuracy"],
                q["far"]["pooled"]["follows_new_series"], q["swap"]["pooled"]["follows_new_series"])

    # Heuristic fixed up front. Use three successive epoch measurements, not test scores.
    last = list(zip(*(quality(row) for row in rows[-3:])))
    spans = [max(values) - min(values) for values in last]
    return {
        "epochs_evaluated": epoch, "best_validation_loss_epoch": min(rows, key=lambda row: row["validation_loss"])["epoch"],
        "last_three_spans": dict(zip(("loss", "own", "far", "swap"), spans)),
        "stable": epoch >= 3 and all(delta <= tolerance for delta, tolerance in zip(spans, (0.02, 0.01, 0.02, 0.02))),
    }


def train(cfg, run: Path, *, schedule_epochs, target_epochs, budget_minutes, commit, smoke_steps=0,
          workers=2, validation_limit=0, stop_stable_after=0):
    deadline = time.monotonic() + budget_minutes * 60 - 45  # time for the final save and Volume commit
    tr = cfg["train"]
    seed, batch_size = tr["seed"], tr["batch_size"]
    if tr["grad_accum"] != 1 or tr["lora_frozen_steps"] != 0:
        raise ValueError("The R6 runner expects accumulation 1 and LoRA enabled from step 1.")
    if not 1 <= target_epochs <= schedule_epochs:
        raise ValueError("Choose 1 <= target_epochs <= schedule_epochs.")
    if not 0 <= stop_stable_after <= target_epochs:
        raise ValueError("The earliest convergence check must be within the epoch target.")
    require_a10()
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / "run-config.json"
    state_path = run / "resume.pt"
    identity = {"config": cfg, "schedule_epochs": schedule_epochs, "smoke_steps": smoke_steps,
                "validation_limit": validation_limit}
    if config_path.exists() and json.loads(config_path.read_text()) != identity:
        raise ValueError("Resume requires the same config and learning-rate schedule. Use a new run name otherwise.")
    write_json(config_path, identity)
    write_json(run / "environment.json", {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                                         "cuda": torch.version.cuda})
    seed_everything(seed)
    model = build_model(cfg["model"], "cuda")
    eos_token = model.get_eos_token()
    dataset = load_computed(cfg["data"], "train", eos_token=eos_token)
    dev = load_computed(cfg["data"], "test", eos_token=eos_token)
    steps_per_epoch = len(dataset) // batch_size
    target_steps = smoke_steps or target_epochs * steps_per_epoch
    groups = model.parameter_groups(tr["lr_encoder"], tr["lr_projector"], tr["lr_lora"], tr["weight_decay"])
    parameters = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups)
    scheduler = linear_warmup_decay(optimizer, schedule_epochs * steps_per_epoch, tr["warmup_frac"])
    step = 0
    if state_path.exists():
        # This file is written by this run to its own private Volume directory.
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_from_file(io.BytesIO(state["weights"]))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        step = state["step"]
        del state
        log = run / "train.csv"
        if log.exists():
            with log.open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = [row for row in reader if int(row["step"]) <= step]
                fields = reader.fieldnames
            temporary = log.with_suffix(".partial")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(log)
    else:
        fit_indices = random.Random(seed).sample(range(len(dataset)), min(256, len(dataset)))
        model.fit_level_statistics([dataset[i] for i in fit_indices])
        save_state(state_path, model, optimizer, scheduler, step)
        commit()

    def finish_epoch(epoch):
        weights_path = run / f"epoch-{epoch:02d}.pt"
        if not weights_path.exists():
            temp = weights_path.with_suffix(".partial")
            model.store_to_file(str(temp))
            temp.replace(weights_path)
            commit()
        metrics_path = weights_path.with_suffix(".json")
        if not metrics_path.exists():
            result = validate(model, dev, batch_size, validation_limit, deadline)
            write_json(metrics_path, {"epoch": epoch, "step": step, **result})
        convergence = assessment(run, epoch)
        write_json(run / "convergence.json", convergence)
        commit()
        model.train()
        return stop_stable_after > 0 and epoch >= stop_stable_after and convergence["stable"]

    print(f"{len(dataset)} train, {len(dev)} dev, {steps_per_epoch} steps/epoch, resuming at {step}", flush=True)
    model.train()
    last_tick = time.monotonic()
    last_loss = 0.0
    last_step = step
    torch.cuda.reset_peak_memory_stats()
    try:
        stable = bool(step and not smoke_steps and step % steps_per_epoch == 0
                      and finish_epoch(step // steps_per_epoch))
        while step < target_steps and not stable:
            epoch, offset = divmod(step, steps_per_epoch)
            order = order_for_epoch(len(dataset), seed, epoch, batch_size, offset)
            loader = DataLoader(dataset, batch_size=batch_size, sampler=order, collate_fn=collate,
                                num_workers=workers, generator=torch.Generator().manual_seed(seed + epoch))
            for batch in loader:
                check_time(deadline)
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite loss at step {step + 1}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, tr["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                step += 1
                last_loss += loss.detach().item()
                epoch_finished = step % steps_per_epoch == 0
                if step % 20 == 0 or step == target_steps or epoch_finished:
                    interval = step - last_step
                    point = {"step": step, "loss": last_loss / interval, "grad_norm": norm.item(),
                             "lr": scheduler.get_last_lr()[0],
                             "samples_s": interval * batch_size / (time.monotonic() - last_tick),
                             "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB}
                    append_csv(run / "train.csv", point)
                    print(point, flush=True)
                    last_step, last_loss, last_tick = step, 0.0, time.monotonic()
                if step % 300 == 0 or epoch_finished or step == target_steps:
                    save_state(state_path, model, optimizer, scheduler, step)
                    commit()
                if epoch_finished and not smoke_steps:
                    stable = finish_epoch(step // steps_per_epoch)
                    last_tick = time.monotonic()
                if step >= target_steps or stable:
                    break
    except BudgetExpired:
        save_state(state_path, model, optimizer, scheduler, step)
        commit()
    summary = {"steps": step, "target_steps": target_steps, "steps_per_epoch": steps_per_epoch,
               "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB}
    if smoke_steps and (run / "train.csv").exists():
        with (run / "train.csv").open(newline="") as stream:
            rates = [float(p["samples_s"]) for p in csv.DictReader(stream)]
        summary["samples_s"] = float(np.median(rates[1:] or rates))
        summary["estimated_training_hours_for_10_epochs"] = 10 * steps_per_epoch * batch_size / summary["samples_s"] / 3600
    write_json(run / "last-session.json", summary)
    commit()
    return summary


@torch.inference_mode()
def benchmark(model, dataset, batch_sizes=(1, 8)):
    timings = {}
    for size in batch_sizes:
        batches = [[dataset[i] for i in range(start, start + size)] for start in range(0, 20 * size, size)]
        for batch in batches[:3]:
            model.generate_left_padded(batch, max_new_tokens=4)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        duration = []
        for batch in batches:
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.generate_left_padded(batch, max_new_tokens=4)
            torch.cuda.synchronize()
            duration.append(time.perf_counter() - start)
        timings[str(size)] = {"median_ms": 1000 * float(np.median(duration)),
                              "p95_ms": 1000 * float(np.quantile(duration, 0.95)),
                              "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                              "samples_s": size * len(batches) / sum(duration)}
    return timings


def formal_evaluation(cfg, run, epoch, official_bank, output, commit):
    if not (run / f"epoch-{epoch:02d}.json").is_file():
        raise ValueError("Select an epoch that has completed dev evaluation.")
    output.mkdir(parents=True, exist_ok=True)
    selection = output / "selection.json"
    if selection.exists() and json.loads(selection.read_text())["epoch"] != epoch:
        raise ValueError("A formal test was already started with a different epoch.")
    write_json(selection, {"epoch": epoch, "questions": str(official_bank)})
    commit()
    cfg["data"]["questions"] = str(official_bank)
    dataset = load_computed(cfg["data"], "test")
    for attention, merge in (("eager", False), ("sdpa", True), ("sdpa", False), ("eager", True)):
        name = attention + ("-merged" if merge else "")
        path = output / f"{name}.json"
        if path.exists():
            continue
        model_cfg = dict(cfg["model"], attn=attention, gradient_checkpointing=False, encoder_checkpointing=False)
        model = build_model(model_cfg, "cuda")
        model.load_from_file(str(run / f"epoch-{epoch:02d}.pt"))
        model.eval()
        if merge:
            model.llm = model.llm.merge_and_unload(safe_merge=True)
        records = run_conditions(model, dataset, ("own", "far", "swap"), batch_size=8, seed=0,
                                 log=lambda message, label=name: print(label, message, flush=True))
        write_json(path, {"quality": summarize(records), "latency": benchmark(model, dataset), "predictions": records})
        del model
        torch.cuda.empty_cache()
        commit()

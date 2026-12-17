#!/usr/bin/env python3
"""Compare unmerged and merged LoRA inference on one NVIDIA GPU.

Run with efficient-tslm installed in the GPU environment. Use the original training
config and base model snapshot. Supply the eval bank and raw EngineMT root explicitly.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from efficient_tslm.config import load_config
from efficient_tslm.data.computed import load_computed
from efficient_tslm.eval.computed import run_conditions, summarize
from efficient_tslm.models import build_model
from efficient_tslm.utils import env_info, seed_everything, write_json
from peft import LoraConfig, PeftType, TaskType
from peft.tuners.lora.config import LoraRuntimeConfig

CORE_CONDITIONS = ("own", "far", "swap")
EXTRA_CONDITIONS = ("near", "scale", "lower")
ARMS = ("sdpa_unmerged", "sdpa_merged")
GIB = 2**30


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Training config.json or YAML")
    parser.add_argument("--questions", type=Path, required=True, help="Computed eval bank JSON")
    parser.add_argument("--data-root", type=Path, required=True, help="Contains time_series_data.h5")
    parser.add_argument("--model", help="Override llm_id with the exact training base snapshot")
    parser.add_argument("--split", default="test", help="Bank key holding eval questions (default: test)")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--batch-sizes", nargs="+", type=positive_int, default=[1, 8])
    parser.add_argument("--quality-batch", type=positive_int, default=8)
    parser.add_argument("--timed-samples", type=positive_int, default=48)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--limit", type=positive_int, help="Limit quality evaluation for a smoke run")
    parser.add_argument("--extra-perturbations", action="store_true", help="Also score Near, Scale, and Lower")
    args = parser.parse_args()

    for path in (args.config, args.checkpoint, args.questions, args.data_root / "time_series_data.h5"):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("--batch-sizes must contain unique values")
    return args


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def load_arm(settings: dict, weights: dict, *, merge: bool):
    seed_everything(0)
    model = build_model(settings, "cuda")
    model.encoder.load_state_dict(weights["encoder_state"])
    model.projector.load_state_dict(weights["projector_state"])
    if not model.load_lora_state_from_checkpoint(weights, allow_missing=False):
        raise ValueError("The checkpoint did not load any trained LoRA parameters.")
    model.eval()
    if merge:
        model.llm = model.llm.merge_and_unload(safe_merge=True)
    model.llm.eval()
    model.llm.config.use_cache = True
    if model.llm.config._attn_implementation != "sdpa":
        raise RuntimeError("Both arms must use SDPA.")
    return model


@torch.inference_mode()
def measure(model, samples: list[dict], batch_size: int, repeats: int) -> tuple[dict, list[float]]:
    batches = [
        samples[i : i + batch_size]
        for i in range(0, len(samples) - batch_size + 1, batch_size)
    ]
    torch.cuda.empty_cache()
    for batch in batches[:3]:
        model.generate_left_padded(batch, max_new_tokens=4)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    timings = []
    for _ in range(repeats):
        for batch in batches:
            start = time.perf_counter()
            model.generate_left_padded(batch, max_new_tokens=4)
            torch.cuda.synchronize()
            timings.append(1000 * (time.perf_counter() - start))

    median, tail = np.percentile(timings, [50, 95])
    result = {
        "batch_size": batch_size,
        "max_new_tokens": 4,
        "timed_questions": len(batches) * batch_size,
        "timed_batches": len(timings),
        "p50_ms": float(median),
        "p95_ms": float(tail),
        "requests_per_second": len(timings) * batch_size * 1000 / sum(timings),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }
    return result, timings


def score_fields(quality: dict, evaluated: tuple[str, ...]) -> dict:
    own = quality["own"]["pooled"]
    scores = {"own_accuracy": own["accuracy"], "own_n": own["questions"]}
    for condition in CORE_CONDITIONS[1:] + EXTRA_CONDITIONS:
        if condition in EXTRA_CONDITIONS and condition not in evaluated:
            continue
        pooled = quality.get(condition, {}).get("pooled", {})
        scores[f"{condition}_follows"] = pooled.get("follows_new_series")
        scores[f"{condition}_changed_n"] = pooled.get("answer_changed", 0)
    return scores


def write_summary(out: Path, records: dict, results: dict, conditions: tuple[str, ...]) -> None:
    rows = []
    baseline, merged = (records[arm] for arm in ARMS)

    def pairing_keys(predictions):
        return {(r["condition"], r["index"], r["reference"], r["own_reference"]) for r in predictions}

    keys_a, keys_b = pairing_keys(baseline), pairing_keys(merged)
    if keys_a != keys_b or len(keys_a) != len(baseline) or len(keys_b) != len(merged):
        raise RuntimeError("The two arms did not evaluate identical question and label pairs.")
    for arm in ARMS:
        quality = score_fields(results[arm]["quality"], conditions)
        for perf in results[arm]["performance"]:
            rows.append({"arm": arm, **perf, **quality})

    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "summary.json", results)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or not torch.version.cuda or torch.cuda.device_count() != 1:
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES to expose exactly one NVIDIA CUDA GPU.")

    cfg = load_config(args.config)
    cfg = cfg.get("config", cfg)
    settings = dict(cfg["model"])
    if not settings.get("lora", {}).get("enabled") or settings.get("sparse"):
        raise ValueError("Use a dense training config with LoRA enabled.")
    if not cfg["data"].get("use_signal", True):
        raise ValueError("The config must use time-series inputs.")
    settings.update(attn="sdpa", gradient_checkpointing=False, encoder_checkpointing=False)
    if args.model:
        settings["llm_id"] = args.model

    data = dict(cfg["data"], root=str(args.data_root), questions=str(args.questions))
    dataset = load_computed(data, args.split)
    sample_count = min(len(dataset), args.timed_samples)
    if sample_count < max(args.batch_sizes):
        raise ValueError("Too few evaluation questions for the requested timing batch sizes.")
    indices = sorted(random.Random(0).sample(range(len(dataset)), sample_count))
    samples = [dataset.sample(index) for index in indices]

    checkpoint_file = fingerprint(args.checkpoint)
    # OpenTSLM stores PEFT configuration objects alongside the state dictionaries.
    with torch.serialization.safe_globals([LoraConfig, LoraRuntimeConfig, PeftType, TaskType]):
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not weights.get("lora_enabled") or not weights.get("lora_state"):
        raise ValueError("Expected a complete TSLM checkpoint with trained LoRA weights.")

    conditions = CORE_CONDITIONS + (EXTRA_CONDITIONS if args.extra_perturbations else ())
    args.out.mkdir(parents=True)
    write_json(args.out / "provenance.json", {
        "env": env_info(),
        "checkpoint": checkpoint_file,
        "source_config": fingerprint(args.config),
        "questions": fingerprint(args.questions),
        "data": data,
        "eval_split": args.split,
        "bank_questions": len(dataset),
        "quality_conditions": conditions,
        "quality_limit": args.limit,
        "quality_batch": args.quality_batch,
        "model": settings,
        "timing_indices": indices,
        "timing_repeats": args.repeats,
    })
    records, results = {}, {}
    for arm in ARMS:
        print(f"[{arm}] Loading {args.checkpoint.name}", flush=True)
        out = args.out / arm
        out.mkdir()
        model = load_arm(settings, weights, merge=arm == "sdpa_merged")
        performance = []
        for size in args.batch_sizes:
            print(f"[{arm}] Timing batch {size}", flush=True)
            result, timings = measure(model, samples, size, args.repeats)
            performance.append(result)
            write_json(out / f"timings-batch{size}.json", {"summary": result, "batch_latency_ms": timings})
        records[arm] = run_conditions(
            model, dataset, conditions, batch_size=args.quality_batch, limit=args.limit,
            seed=0, log=lambda line, name=arm: print(f"[{name}] {line}", flush=True),
        )
        quality = summarize(records[arm])
        write_json(out / "quality.json", quality)
        with (out / "predictions.jsonl").open("w") as stream:
            for prediction in records[arm]:
                stream.write(json.dumps(prediction) + "\n")
        results[arm] = {"performance": performance, "quality": quality}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    write_summary(args.out, records, results, conditions)
    print(f"Finished. Compare the two arms in {args.out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

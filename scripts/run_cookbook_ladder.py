#!/usr/bin/env python3
"""Measure the cumulative cookbook R0–R9 ladder on idle RTX 3090s."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

from cookbook_forward import (
    ROOT,
    GpuOccupiedError,
    idle_gpu,
    load_config,
    run_arm,
    write_json,
    write_yaml,
)
from cookbook_forward_gate import read_json
from run_cookbook_forward import (
    QUESTIONS,
    archive_attempt,
    command,
    completed_screening,
    gpu_environment,
    quality_config_id,
    reusable_quality_checkpoint,
)

CONFIGS = ROOT / "configs/train/cookbook"
PROFILES = {"controlled": (4, 300, 20, 32), "target": (8, 20, 1, 0)}
ALLOCATOR = "expandable_segments:True"


def forward_active() -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", "=tslm-forward"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def free_gpus(gpus: list[int]) -> dict[int, str]:
    candidates = {}
    reserve_two = 2 in gpus and forward_active()
    for gpu in gpus:
        if gpu == 2 and reserve_two:
            continue
        try:
            candidates[gpu] = idle_gpu(gpu)
        except GpuOccupiedError:
            continue
    return candidates


def select_gpu(gpus: list[int]) -> tuple[int, str]:
    waiting = False
    while True:
        first = free_gpus(gpus)
        if first:
            time.sleep(15)
            again = free_gpus(gpus)
            for gpu, uuid in first.items():
                if again.get(gpu) == uuid:
                    print(f"Using idle GPU {gpu}", flush=True)
                    return gpu, uuid
        if not waiting:
            print(f"Waiting for an idle GPU among GPUs {gpus}", flush=True)
            waiting = True
        time.sleep(20)


def configs(rung: int, source: Path, model: str, validation: Path) -> dict:
    make = {}
    for kind, (micro, steps, log_every, probe) in PROFILES.items():
        cfg = load_config(source)
        cfg["model"]["llm_id"] = model
        cfg["data"].update(root="data/raw/enginemt", questions=QUESTIONS)
        cfg["train"].update(seed=0, batch_size=micro, grad_accum=1, max_steps=steps,
                            log_every=log_every, probe_samples=probe, save_initial=False)
        make[kind] = cfg

    cfg = load_config(source)
    cfg["model"]["llm_id"] = model
    cfg["data"].update(root="data/raw/enginemt", questions=str(validation))
    cfg["train"].update(seed=0, epochs=1, batch_size=4, grad_accum=2, max_steps=None,
                        log_every=20, probe_samples=32, save_initial=True)
    make["quality"] = cfg
    for cfg in make.values():
        cfg["name"] = f"r{rung}"
    return make


def config_matches(config: dict, path: Path) -> bool:
    actual = load_config(path)
    return {k: v for k, v in config.items() if k != "name"} == {
        k: v for k, v in actual.items() if k != "name"
    }


def reused_profile(cfg: dict, forward: Path, rung: int, kind: str) -> dict | None:
    if rung > 1:
        return None
    arm = ("parent", "candidate")[rung]
    existing = forward / "01-sdpa" / kind
    report_path = existing / "performance.json"
    if not report_path.is_file() or not config_matches(cfg, existing / f"{arm}.yaml"):
        return None
    report = read_json(report_path)
    row = report.get(arm, {})
    if row.get("status") not in {"pass", "oom"}:
        return None
    return {**row, "gpu": report["gpu"], "gpu_uuid": report["gpu_uuid"],
            "reused_from": str(report_path)}


def profile(folder: Path, cfg: dict, rung: int, gpus: list[int]) -> dict:
    folder.mkdir(exist_ok=True)
    archive_attempt(folder, [folder / "run"])
    write_yaml(folder / "run.yaml", cfg)
    gpu, uuid = select_gpu(gpus)
    env = gpu_environment(gpu)
    if env["CUDA_VISIBLE_DEVICES"] != uuid:
        raise RuntimeError(f"GPU {gpu} changed while assigning the profile")
    if rung == 9:
        env["PYTORCH_CUDA_ALLOC_CONF"] = ALLOCATOR
    tr = cfg["train"]
    result = run_arm(folder, "run", env, steps=tr["max_steps"], log_every=tr["log_every"],
                     probe_samples=tr["probe_samples"])
    return {**result, "gpu": gpu, "gpu_uuid": uuid}


def summarize_quality(checkpoint: Path, output: Path, *, reused: bool) -> dict:
    summary_path = checkpoint.with_name("summary.json")
    training = read_json(summary_path)
    if not 0 < training["steps"] == training["schedule_steps"]:
        raise ValueError(f"Incomplete quality training: {summary_path}")
    metrics = read_json(output / "eval/metrics.json")
    own = metrics["summary"]["own"]["pooled"]
    far = metrics["summary"]["far"]["pooled"]
    with checkpoint.with_name("train_log.csv").open() as stream:
        throughput = list(csv.DictReader(stream))[-1]["samples_per_s"]
    return {"status": "pass", "checkpoint": str(checkpoint), "eval": str(output / "eval"),
            "steps": training["steps"], "order_hash": training["order_hash"],
            "peak_reserved_gib": training["peak_reserved_gib"], "samples_per_s": float(throughput),
            "own": own["accuracy"], "own_questions": own["questions"],
            "far": far["follows_new_series"], "far_changed_questions": far["answer_changed"],
            "reused": reused}


def quality(folder: Path, cfg: dict, rung: int, gpus: list[int], cache: dict) -> dict:
    config = folder / "quality.yaml"
    output = folder / "quality"
    write_yaml(config, cfg)
    if rung < 2 and (cached := cache.get(quality_config_id(config))):
        return summarize_quality(cached, cached.parent.parent, reused=True)
    checkpoint = reusable_quality_checkpoint(config, output)
    if checkpoint:
        return summarize_quality(checkpoint, output, reused=True)

    runs = list(output.glob("*/summary.json"))
    if len(runs) == 1 and (checkpoint := runs[0].with_name("checkpoint.pt")).is_file():
        actual = read_json(runs[0].with_name("config.json"))["config"]
        report = read_json(runs[0])
        if actual != cfg or not 0 < report["steps"] == report["schedule_steps"]:
            checkpoint = None
    else:
        checkpoint = None
    if checkpoint is None:
        archive_attempt(folder, [output])
        gpu, _ = select_gpu(gpus)
        env = gpu_environment(gpu)
        if rung == 9:
            env["PYTORCH_CUDA_ALLOC_CONF"] = ALLOCATOR
        rc = command("train", "--config", config, "--out", output, log=output / "train.log", env=env)
        checkpoints = list(output.glob("*/checkpoint.pt"))
        if rc or len(checkpoints) != 1:
            log = output / "train.log"
            failure = "oom" if "OutOfMemoryError" in log.read_text(errors="replace") else "train_error"
            return {"status": failure, "gpu": gpu, "log": str(log)}
        checkpoint = checkpoints[0]

    gpu, _ = select_gpu(gpus)
    rc = command("evaluate_computed", "--config", config, "--checkpoint", checkpoint,
                 "--conditions", "own", "far", "--batch-size", 8, "--out", output / "eval",
                 log=output / "eval.log", env=gpu_environment(gpu))
    if rc:
        return {"status": "eval_error", "checkpoint": str(checkpoint), "log": str(output / "eval.log")}
    return summarize_quality(checkpoint, output, reused=False)


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    write_json(temporary, data)
    os.replace(temporary, path)


def compare(previous: dict, current: dict) -> dict:
    if previous["order_hash"] != current["order_hash"]:
        return {"status": "order_mismatch"}
    from efficient_tslm.eval.computed import compare_quantized

    result = compare_quantized(previous["eval"], current["eval"], section="cookbook")
    return {"own": result["accuracy"], "far": result["far_shift_follow"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--forward", type=Path, required=True, help="Existing screening results and validation split")
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="Physical GPUs in preference order")
    args = parser.parse_args()
    top, forward = args.out.resolve(), args.forward.resolve()
    top.mkdir(parents=True, exist_ok=True)
    validation = forward / "validation.json"
    _, cache = completed_screening(forward, args.model, validation)
    print(f"Using existing engine-disjoint validation split and {len(cache)} evaluated checkpoints", flush=True)

    records = []
    for rung in range(10):
        if rung == 9:
            # Apply allocator to the highest rung with completed training and quality results.
            previous = [r for r in records if r["controlled"]["status"] == r["quality"]["status"] == "pass"]
            if not previous:
                print("No runnable parent for R9", flush=True)
                records.append({"rung": 9, "status": "no_runnable_parent"})
                save(top / "results.json", {"rungs": records})
                break
            source = Path(previous[-1]["cookbook_config"])
        else:
            source, = CONFIGS.glob(f"r{rung}_*.yaml")

        folder = top / f"r{rung}"
        folder.mkdir(exist_ok=True)
        path = folder / "result.json"
        record = read_json(path) if path.exists() else {
            "rung": rung, "cookbook_config": str(source), "allocator": ALLOCATOR if rung == 9 else None,
        }
        if record["cookbook_config"] != str(source):
            raise ValueError(f"Saved R{rung} used a different parent")
        cfgs = configs(rung, source, args.model, validation)
        print(f"R{rung}: {source.stem}" + (f" with {ALLOCATOR}" if rung == 9 else ""), flush=True)
        for kind in PROFILES:
            if kind not in record:
                print(f"R{rung}: {kind} profile", flush=True)
                record[kind] = reused_profile(cfgs[kind], forward, rung, kind) or profile(
                    folder / kind, cfgs[kind], rung, args.gpus,
                )
                save(path, record)
        if "quality" not in record:
            print(f"R{rung}: one-epoch quality", flush=True)
            record["quality"] = quality(folder, cfgs["quality"], rung, args.gpus, cache)
            save(path, record)
        if record["quality"]["status"] == "pass":
            for label, previous in (("vs_R0", records[0] if records else None),
                                    ("vs_previous", records[-1] if len(records) > 1 else None)):
                if label not in record and previous and previous["quality"]["status"] == "pass":
                    record[label] = compare(previous["quality"], record["quality"])
            save(path, record)
        records.append(record)
        save(top / "results.json", {"rungs": records})
        print(f"R{rung}: controlled={record['controlled']['status']}, target={record['target']['status']}, "
              f"quality={record['quality']['status']}", flush=True)


if __name__ == "__main__":
    main()

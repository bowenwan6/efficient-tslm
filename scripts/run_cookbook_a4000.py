#!/usr/bin/env python3
"""Evaluate the existing R6 checkpoint and run the R7–R9 ladder on RTX A4000s."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from cookbook_forward import GpuOccupiedError, idle_gpu, load_config
from cookbook_forward_gate import read_json
from run_cookbook_forward import gpu_environment
from run_cookbook_ladder import (
    ALLOCATOR,
    CONFIGS,
    PROFILES,
    compare,
    configs,
    profile,
    quality,
    save,
)


def source_config(rung: int) -> Path:
    path, = CONFIGS.glob(f"r{rung}_*.yaml")
    return path


def check_device(gpu: int) -> str:
    name = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=name", "--format=csv,noheader"],
        text=True,
    ).strip()
    if name != "NVIDIA RTX A4000":
        raise ValueError(f"GPU {gpu} has unexpected hardware: {name}")
    return name


def preflight(gpu: int, output: Path) -> None:
    snippet = """
import torch
assert torch.cuda.get_device_name(0) == "NVIDIA RTX A4000"
assert torch.cuda.is_bf16_supported()
x = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda")
assert (x @ x)[0, 0].item() == 64
torch.cuda.synchronize()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), "BF16 OK")
"""
    log = output / "cuda-preflight.log"
    with log.open("w") as stream:
        rc = subprocess.run([sys.executable, "-c", snippet], env=gpu_environment(gpu),
                            stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"GPU {gpu} CUDA preflight failed; see {log}")


def prepare_checkpoint(evidence: Path, output: Path, cfg: dict, baseline: dict) -> None:
    old = evidence / "r6/quality"
    summary, = old.glob("*/summary.json")
    planned = load_config(evidence / "r6/quality.yaml")
    actual = read_json(summary.with_name("config.json"))["config"]
    run = read_json(summary)
    if (actual != cfg or planned != cfg or run["steps"] != run["schedule_steps"]
            or run["order_hash"] != baseline["quality"]["order_hash"]
            or not summary.with_name("checkpoint.pt").is_file()):
        raise ValueError("R6 checkpoint and original training budget do not match the current setup")
    target = output / "quality" / summary.parent.name
    if not target.exists():
        shutil.copytree(summary.parent, target)


def measure(
    output: Path, rung: int, parent_rung: int, gpu: int, model: str, validation: Path, evidence: Path,
) -> dict:
    device = check_device(gpu)
    source = source_config(parent_rung)
    cfgs = configs(rung, source, model, validation)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "result.json"
    preflight(gpu, output)
    record = read_json(path) if path.exists() else {
        "rung": rung, "cookbook_config": str(source), "config_rung": parent_rung,
        "gpu": gpu, "gpu_name": device, "host": socket.gethostname(),
        "allocator": ALLOCATOR if rung == 9 else None,
    }
    if (record["gpu"], record["config_rung"]) != (gpu, parent_rung):
        raise ValueError(f"Existing result uses a different device or parent: {path}")
    parts = ("quality", *PROFILES) if rung == 6 else (*PROFILES, "quality")
    for kind in parts:
        if kind in record:
            continue
        print(f"R{rung} {kind} queued on GPU {gpu} (config R{parent_rung})", flush=True)
        if kind == "quality":
            if rung == 6:
                baseline = read_json(evidence / "results.json")["rungs"][0]
                prepare_checkpoint(evidence, output, cfgs[kind], baseline)
            row = quality(output, cfgs[kind], rung, [gpu], {})
            row["training_gpu_name"] = "NVIDIA GeForce RTX 3090" if rung == 6 else device
            row["evaluation_gpu_name"] = device
            row["reused_ironman_checkpoint"] = rung == 6
        else:
            row = profile(output / kind, cfgs[kind], rung, [gpu])
        record[kind] = row
        save(path, record)
        print(f"R{rung} {kind}: {row['status']}", flush=True)
    return record


def runnable(record: dict) -> bool:
    return all(record.get(kind, {}).get("status") == "pass" for kind in ("controlled", "quality"))


def summarize(top: Path, records: dict[int, dict]) -> None:
    for rung in range(7, 10):
        current = records.get(rung, {})
        parent = current.get("config_rung", 8) if rung == 9 else rung - 1
        previous = records.get(parent, {})
        if all(row.get("quality", {}).get("status") == "pass" for row in (current, previous)):
            if "vs_previous" not in current:
                current["vs_previous"] = compare(previous["quality"], current["quality"])
    save(top / "results.json", {"host": socket.gethostname(), "hardware": "NVIDIA RTX A4000",
                                "rungs": [records[k] for k in sorted(records)]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, metavar="GPU")
    parser.add_argument("--rungs", type=int, nargs="+", choices=range(6, 10), default=list(range(6, 10)),
                        help="Run only these canonical configurations when a subset is selected")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("Provide distinct physical GPU indices")
    if len(set(args.rungs)) != len(args.rungs):
        parser.error("Provide distinct rung numbers")
    top = args.out.resolve()
    top.mkdir(parents=True, exist_ok=True)
    cache = top / "kernel-cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "torchinductor"))
    records = {}
    options = args.model, args.validation.resolve(), args.evidence.resolve()

    assigned = set()
    assignment_lock = Lock()

    def run_on_free_card(output: Path, rung: int, parent: int) -> dict:
        saved = output / "result.json"
        devices = [read_json(saved)["gpu"]] if saved.exists() else args.gpus
        print(f"R{rung} waiting for an idle A4000 among GPUs {devices}", flush=True)
        gpu = None
        while gpu is None:
            with assignment_lock:
                for candidate in devices:
                    if candidate in assigned:
                        continue
                    try:
                        idle_gpu(candidate)
                    except GpuOccupiedError:
                        continue
                    assigned.add(candidate)
                    gpu = candidate
                    break
            if gpu is None:
                time.sleep(20)
        print(f"R{rung} assigned GPU {gpu}", flush=True)
        try:
            return measure(output, rung, parent, gpu, *options)
        finally:
            with assignment_lock:
                assigned.remove(gpu)

    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(run_on_free_card, top / f"r{rung}", rung, min(rung, 8)): rung
                 for rung in args.rungs}
        for task in as_completed(tasks):
            rung = tasks[task]
            try:
                records[rung] = task.result()
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
                previous = top / f"r{rung}/result.json"
                records[rung] = read_json(previous) if previous.exists() else {"rung": rung}
                records[rung].update(status="error", error=str(exc))
                print(f"R{rung} stopped: {exc}", flush=True)
            summarize(top, records)

    if set(records) == set(range(6, 10)) and not runnable(records[8]):
        retained = [rung for rung in (6, 7) if runnable(records[rung])]
        if retained:
            fallback = retained[-1]
            current = records[9]
            records[9] = run_on_free_card(top / f"r9_from_r{fallback}", 9, fallback)
            records[9]["r8_allocator_attempt"] = current
            summarize(top, records)
    print(f"Results saved to {top / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()

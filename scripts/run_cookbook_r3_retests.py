#!/usr/bin/env python3
"""Retest Liger, encoder checkpointing and the allocator independently on R3."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from cookbook_forward import GpuOccupiedError, idle_gpu, load_config, write_json, write_yaml
from cookbook_forward_gate import ACCURACY_LOSS, FAR_LOSS, MEMORY, SPEED, numerical, prediction_keys
from run_cookbook_a4000 import check_device, source_config
from run_cookbook_forward import parity
from run_cookbook_ladder import ALLOCATOR, PROFILES, compare, configs, profile, quality, save

CHANGES = {"r3": {}, "liger": {"liger": True}, "encoder_ckpt": {"encoder_checkpointing": True}, "allocator": {}}


def retest_configs(model: str, validation: Path) -> dict:
    base = source_config(3)
    expected = {"attn": "sdpa", "loss": "answer_only", "gradient_checkpointing": True}
    baseline = load_config(base)["model"]
    if any(baseline.get(key) != value for key, value in expected.items()):
        raise ValueError("R3 must use SDPA, Answer-only and decoder checkpointing")
    if any(baseline.get(key) for key in ("liger", "encoder_checkpointing")):
        raise ValueError("R3 already enables a switch under test")
    variants = {}
    for name, changes in CHANGES.items():
        variants[name] = configs(3, base, model, validation)
        for config in variants[name].values():
            config.update(name=name)
            config["model"].update(changes)
    return variants


def profile_case(folder: Path, settings: dict, gpu: int, run: int) -> dict:
    folder.mkdir(exist_ok=True)
    reports = {}
    for kind in PROFILES:
        print(f"{folder.name} {kind} queued on GPU {gpu}", flush=True)
        reports[kind] = profile(folder / kind, settings[kind], run, [gpu])
        save(folder / "profile.json", reports)
        print(f"{folder.name} {kind}: {reports[kind]['status']}", flush=True)
    return reports


def verdict(parent: dict, candidate: dict) -> dict:
    for stage in ("controlled", "target", "quality"):
        state = candidate.get(stage, {}).get("status", "missing")
        if state != "pass":
            status = "fail" if state in {"oom", "nonfinite", "token_change_failed"} else "unclear"
            return {"status": status, "reason": f"{stage}: {state}"}
    before = candidate["same_gpu_r3"]["controlled"]
    after = candidate["controlled"]
    if before["status"] != "pass" or before["order_hash"] != after["order_hash"]:
        return {"status": "unclear", "reason": "Missing comparable R3 resource results"}
    saved = before["peak_reserved_gib"] - after["peak_reserved_gib"]
    gain = after["samples_per_s"] / before["samples_per_s"] - 1
    resource_ok = saved >= MEMORY - 1e-9 or (gain >= SPEED - 1e-9 and saved >= -MEMORY - 1e-9)
    resource = {"status": "pass" if resource_ok else "fail", "saved_gib": saved, "throughput_gain": gain}
    if parent.get("quality", {}).get("status") != "pass":
        return {"status": "unclear", "reason": "R3 quality evaluation unavailable", "resource": resource}
    a, b = parent["quality"], candidate["quality"]
    if prediction_keys(Path(a["eval"]) / "predictions.jsonl") != prediction_keys(Path(b["eval"]) / "predictions.jsonl"):
        return {"status": "unclear", "reason": "Evaluation questions differ", "resource": resource}
    paired = compare(a, b)
    if "status" in paired:
        return {"status": "unclear", "reason": "Training data order differs", "resource": resource}
    gates = {"resource": resource, "numerical": candidate["numerical"]}
    for metric, margin in (("own", ACCURACY_LOSS), ("far", FAR_LOSS)):
        effect = paired[metric]
        status = "pass" if effect["low"] >= -margin else "fail" if effect["high"] < -margin else "unclear"
        gates[metric] = {"status": status, "margin": margin, **effect}
    statuses = {gate["status"] for gate in gates.values()}
    return {"status": next((s for s in ("fail", "unclear") if s in statuses), "pass"), **gates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="Eligible A4000 indices")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct")

    top = args.out.resolve()
    top.mkdir(parents=True, exist_ok=True)
    variants = retest_configs(args.model, args.validation.resolve())
    for name, settings in variants.items():
        folder = top / name
        folder.mkdir()
        for stage, config in settings.items():
            write_yaml(folder / f"{stage}.yaml", config)
    write_json(top / "plan.json", {"host": socket.gethostname(), "gpu_limit": 2, "eligible_gpus": args.gpus,
                                   "variants": CHANGES, "allocator": ALLOCATOR})
    if args.prepare_only:
        return

    for gpu in args.gpus:
        check_device(gpu)
    os.environ["TRITON_CACHE_DIR"] = str(top / "kernel-cache" / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(top / "kernel-cache" / "torchinductor")
    claimed, busy, lock = set(), set(), Lock()
    references = {}

    def measure(name: str) -> dict:
        folder = top / name
        record = {"name": name, "status": "waiting_for_gpu"}
        save(folder / "result.json", record)
        gpu = None
        while gpu is None:
            with lock:
                eligible = args.gpus if len(claimed) < 2 else sorted(claimed)
                for index in (i for i in eligible if i not in busy):
                    try:
                        idle_gpu(index)
                    except GpuOccupiedError:
                        continue
                    gpu = index
                    claimed.add(gpu)
                    busy.add(gpu)
                    break
            if gpu is None:
                time.sleep(20)
        try:
            print(f"{name} assigned A4000 GPU {gpu}", flush=True)
            record.update(gpu=gpu, status="running", allocator=ALLOCATOR if name == "allocator" else None)
            save(folder / "result.json", record)
            if gpu not in references:
                references[gpu] = profile_case(top / f"r3-profile-gpu{gpu}", variants["r3"], gpu, 3)
            record["same_gpu_r3"] = references[gpu]
            if name in ("liger", "encoder_ckpt"):
                write_json(folder / "plan.json", {"optimization": name})
                write_yaml(folder / "parity.yaml", {"name": name, "model": variants["r3"]["controlled"]["model"],
                           "inputs": {"channels": 33}, "runs": [{"name": "parent"}, {"name": "candidate", **CHANGES[name]}]})
                parity(folder, gpu)
                record["numerical"] = numerical(folder, name)
            else:
                record["numerical"] = {"status": "not_applicable", "reason": "Model arithmetic was not changed"}
            run = 9 if name == "allocator" else 3
            record.update(references[gpu] if name == "r3" else profile_case(folder, variants[name], gpu, run))
            save(folder / "result.json", record)
            if record["controlled"]["status"] == "pass":
                print(f"{name} one-epoch training queued on GPU {gpu}", flush=True)
                record["quality"] = quality(folder, variants[name]["quality"], run, [gpu], {})
            record["status"] = record.get("quality", {}).get("status", "profile_failed")
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            record.update(status="error", error=str(exc))
        finally:
            with lock:
                busy.remove(gpu)
        save(folder / "result.json", record)
        print(f"{name}: {record['status']}", flush=True)
        return record

    records = {}
    print(f"Waiting for idle A4000s among {args.gpus}; up to two physical GPUs", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(measure, name) for name in variants]
        for task in as_completed(tasks):
            result = task.result()
            records[result["name"]] = result
            if "r3" in records:
                for name in records.keys() - {"r3"}:
                    records[name]["gate"] = verdict(records["r3"], records[name])
                    save(top / name / "result.json", records[name])
            with lock:
                devices = sorted(claimed)
            save(top / "results.json", {"host": socket.gethostname(), "gpus": devices, "results": records})
    print(f"Results saved to {top / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()

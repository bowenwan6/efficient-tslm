#!/usr/bin/env python3
"""Create one cookbook comparison, or execute only its bounded profiling runs."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from efficient_tslm.config import load_config  # noqa: E402

BASE = ROOT / "configs/train/cookbook/r0_fixed_tslm.yaml"
SWITCHES = {
    "sdpa": ("attn", "sdpa"),
    "answer_only": ("loss", "answer_only"),
    "grad_ckpt": ("gradient_checkpointing", True),
    "bf16_lora": ("bf16_compute", True),
    "encoder_ckpt": ("encoder_checkpointing", True),
    "tiled_mlp": ("tiled_mlp_chunk", 128),
}
CONTROLLED_STEPS = 300
TARGET_STEPS = 20
ARMS = ("parent", "candidate")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def plan(args: argparse.Namespace) -> None:
    base = load_config(BASE)
    parent = load_config(args.parent)["model"] if args.parent else copy.deepcopy(base["model"])
    allowed = {key: value for key, value in SWITCHES.values()}
    changed = {k for k in parent.keys() | base["model"].keys() if parent.get(k) != base["model"].get(k)}
    if any(k not in allowed or parent[k] != allowed[k] for k in changed - {"llm_id"}):
        raise ValueError("The parent may only change the six supported R0 optimizations")
    key, value = SWITCHES[args.optimization]
    if parent.get(key) == value:
        raise ValueError(f"{args.optimization} is already enabled in the parent")
    parent["llm_id"] = args.model
    candidate = {**parent, key: value}
    out = args.out.resolve()
    out.mkdir(parents=True)
    new = {
        "optimization": args.optimization, "switch": key, "value": value,
        "source_parent": str(args.parent.resolve()) if args.parent else str(BASE),
        "profiles": {}, "quality_split": "validation" if args.validation_questions else "original",
        "patch_size": 60, "seed": args.seed,
    }
    for profile, micro in (("controlled", args.micro_batch), ("target", 8),
                           ("quality", args.micro_batch)):
        folder = out / profile
        folder.mkdir()
        quality = profile == "quality"
        accum = 8 // micro if quality else 1
        steps = None if quality else CONTROLLED_STEPS if profile == "controlled" else TARGET_STEPS
        log_every = 1 if profile == "target" else 20
        probe_samples = 0 if profile == "target" else 32
        new["profiles"][profile] = {"micro_batch": micro, "grad_accum": accum,
                                    "effective_batch": micro * accum, "max_steps": steps,
                                    "log_every": log_every, "probe_samples": probe_samples}
        for arm, model in zip(ARMS, (parent, candidate)):
            cfg = copy.deepcopy(base)
            cfg.update(name=arm, model=model)
            cfg["data"]["root"] = args.data_root
            cfg["data"]["questions"] = args.validation_questions if quality and args.validation_questions else args.questions
            cfg["train"].update(
                seed=args.seed, batch_size=micro, grad_accum=accum,
                epochs=1 if quality else base["train"]["epochs"],
                max_steps=steps, log_every=log_every,
                save_initial=quality, probe_samples=probe_samples,
            )
            write_yaml(folder / f"{arm}.yaml", cfg)
    write_yaml(out / "parity.yaml", {
        "name": f"forward_{args.optimization}", "model": parent, "inputs": {"channels": 33},
        "runs": [{"name": "parent"}, {"name": "candidate", key: value}],
    })
    write_json(out / "plan.json", new)
    print(f"Prepared {out}; no GPU work started")


class GpuOccupiedError(ValueError):
    pass


def idle_gpu(index: int) -> str:
    rows = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid,memory.used",
         "--format=csv,noheader,nounits"], text=True
    )
    (uuid, used), = csv.reader(rows.splitlines(), skipinitialspace=True)
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    )
    if uuid in active.split() or int(used) > 1024:
        raise GpuOccupiedError(f"GPU {index} is occupied ({used} MiB)")
    return uuid


def wait_for_idle_gpu(index: int) -> str:
    busy = False
    while True:
        try:
            uuid = idle_gpu(index)
            if busy:
                time.sleep(15)
                if idle_gpu(index) != uuid:
                    raise ValueError(f"GPU {index} changed while waiting")
                print(f"GPU {index} is available", flush=True)
            return uuid
        except GpuOccupiedError as exc:
            if not busy:
                print(f"{exc}. Waiting for this GPU to become idle.", flush=True)
                busy = True
            time.sleep(20)


def run_arm(folder: Path, arm: str, env: dict, *, steps: int, log_every: int, probe_samples: int) -> dict:
    output = folder / arm
    output.mkdir()
    cmd = [sys.executable, "-u", "scripts/train.py", "--config", str(folder / f"{arm}.yaml"),
           "--out", str(output)]
    log = output / "console.log"
    with log.open("w") as stream:
        ret = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    result = {"status": "oom" if "OutOfMemoryError" in log.read_text(errors="replace") else "error",
              "returncode": ret.returncode, "log": str(log)}
    if ret.returncode:
        return result
    (summary_path,) = output.glob("*/summary.json")
    summary = json.loads(summary_path.read_text())
    with summary_path.with_name("train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected_steps = [*range(log_every, steps, log_every), steps]
    if [int(row["step"]) for row in rows] != expected_steps or summary["steps"] != steps:
        return {**result, "status": "incomplete"}
    if not all(math.isfinite(float(row[k])) for row in rows for k in ("loss", "grad_norm")):
        return {**result, "status": "nonfinite"}
    last = rows[-1]
    token_change = float(last["token_change"]) if probe_samples else None
    if token_change is not None and (not math.isfinite(token_change) or token_change <= 0.05):
        return {**result, "status": "token_change_failed",
                "token_change": token_change if math.isfinite(token_change) else None}
    speed = float(last["samples_per_s"])
    if not math.isfinite(speed) or speed <= 0:
        return {**result, "status": "invalid_timing"}
    return {**result, "status": "pass", "steps": steps, "token_change": token_change,
            "order_hash": summary["order_hash"], "last_loss": float(last["loss"]),
            "samples_per_s": speed, "peak_reserved_gib": summary["peak_reserved_gib"]}

def run(args: argparse.Namespace) -> None:
    folder = args.out.resolve() / args.profile
    manifest = json.loads((folder.parent / "plan.json").read_text())
    expected = manifest["profiles"][args.profile]
    cfgs = {arm: load_config(folder / f"{arm}.yaml") for arm in ARMS}
    for cfg in cfgs.values():
        tr = cfg["train"]
        expected_steps = CONTROLLED_STEPS if args.profile == "controlled" else TARGET_STEPS
        if (tr["max_steps"], tr["batch_size"], tr["grad_accum"], tr["log_every"], tr["probe_samples"]) != (
                expected_steps, expected["micro_batch"], 1, expected["log_every"], expected["probe_samples"]):
            raise ValueError("Only the bounded profiling configs can be executed here")
    a, b = cfgs["parent"], cfgs["candidate"]
    changed = {k for k in a["model"].keys() | b["model"].keys()
               if a["model"].get(k) != b["model"].get(k)}
    if (changed != {manifest["switch"]} or b["model"].get(manifest["switch"]) != manifest["value"]
            or a["train"] != b["train"] or a["data"] != b["data"]):
        raise ValueError("Profiling configs must share data and training settings and change exactly one optimization")
    for arm in ARMS:
        if (folder / arm).exists():
            raise ValueError(f"An output already exists for {arm}; use a fresh plan")
    source = folder / "performance.json"
    if source.exists():
        raise ValueError("Performance report already exists")
    cmd = "scripts/train.py"
    if not args.execute:
        print(f"Dry run: {cmd} on GPU {args.gpu}, {args.profile}, two arms of {expected_steps} optimizer steps")
        return
    claim_gpu = wait_for_idle_gpu if args.wait_for_gpu else idle_gpu
    uuid = claim_gpu(args.gpu)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=uuid, ETSLM_DEVICE="cuda", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4")
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    report = {"gpu": args.gpu, "gpu_uuid": uuid, "profile": args.profile, **expected}
    for arm in ARMS:
        if claim_gpu(args.gpu) != uuid:
            raise ValueError(f"GPU {args.gpu} changed between profiling arms")
        report[arm] = run_arm(folder, arm, env, steps=expected_steps,
                              log_every=expected["log_every"], probe_samples=expected["probe_samples"])
        write_json(source, report)
        print(f"{arm}: {report[arm]['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("plan")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--parent", type=Path, help="Previous passing candidate YAML; default R0")
    prep.add_argument("--optimization", choices=SWITCHES, required=True)
    prep.add_argument("--micro-batch", type=int, choices=(1, 2, 4, 8), required=True)
    prep.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    prep.add_argument("--data-root", default="data/raw/enginemt")
    prep.add_argument("--questions", default="data/computed/computed_v3.json")
    prep.add_argument("--validation-questions", help="Pre-built engine-disjoint training/validation JSON")
    prep.add_argument("--seed", type=int, default=0)
    launch = commands.add_parser("run")
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--profile", choices=("controlled", "target"), required=True)
    launch.add_argument("--gpu", type=int, required=True, help="Physical nvidia-smi index")
    launch.add_argument("--execute", action="store_true")
    launch.add_argument("--wait-for-gpu", action="store_true",
                        help="Wait for the selected GPU to be idle instead of exiting")
    args = parser.parse_args()
    try:
        (plan if args.command == "plan" else run)(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()

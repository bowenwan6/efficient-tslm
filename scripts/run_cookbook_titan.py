#!/usr/bin/env python3
"""Run the R6–R9 cookbook configurations on a TITAN RTX with FP32 LoRA compute."""

from __future__ import annotations

import argparse
import copy
import socket
import subprocess
from pathlib import Path

from cookbook_forward_gate import read_json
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


def resolve_configs(rung: int, source_rung: int, model: str, validation: Path) -> tuple[Path, dict]:
    source, = CONFIGS.glob(f"r{source_rung}_*.yaml")
    cfgs = configs(rung, source, model, validation)
    for cfg in cfgs.values():
        cfg["model"].update(llm_dtype="float32", bf16_compute=False)
        if cfg["model"]["loss"] == "answer_only":
            cfg["model"]["loss"] = "full"
        cfg["name"] = f"titan_r{rung}"
    return source, cfgs


def preflight(gpu: int) -> None:
    name = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=name", "--format=csv,noheader"],
        text=True,
    ).strip()
    if name != "NVIDIA TITAN RTX":
        raise ValueError(f"Expected NVIDIA TITAN RTX on GPU {gpu}; found {name}")


def measure_profiles(top: Path, rung: int, source_rung: int, model: str, validation: Path, gpu: int) -> dict:
    folder = top / f"r{rung}"
    folder.mkdir(exist_ok=True)
    source, cfgs = resolve_configs(rung, source_rung, model, validation)
    path = folder / "result.json"
    settings = {"rung": rung, "config_rung": source_rung, "source": str(source),
                "llm_dtype": cfgs["quality"]["model"]["llm_dtype"],
                "loss": cfgs["quality"]["model"]["loss"], "bf16_lora_compute": False,
                "allocator": ALLOCATOR if rung == 9 else None, "gpu": gpu}
    record = read_json(path) if path.exists() else dict(settings)
    if any(record.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Existing R{rung} output uses different experiment settings")
    if "smoke" not in record:
        smoke = copy.deepcopy(cfgs["controlled"])
        smoke["train"].update(max_steps=2, log_every=1, probe_samples=0)
        print(f"R{rung} smoke on TITAN RTX", flush=True)
        record["smoke"] = profile(folder / "smoke", smoke, rung, [gpu])
        save(path, record)
    if record["smoke"]["status"] == "pass":
        for kind in PROFILES:
            if kind not in record:
                print(f"R{rung} {kind} profile", flush=True)
                record[kind] = profile(folder / kind, cfgs[kind], rung, [gpu])
                save(path, record)
    statuses = {k: record[k]["status"] for k in ("smoke", *PROFILES) if k in record}
    print(f"R{rung} profiles {statuses}", flush=True)
    return record


def measure_quality(top: Path, record: dict, model: str, validation: Path, gpu: int) -> None:
    rung = record["rung"]
    folder = top / f"r{rung}"
    if "quality" in record:
        return
    if record.get("controlled", {}).get("status") != "pass":
        record["quality"] = {"status": "skipped", "reason": "Controlled training profile did not pass"}
    else:
        _, cfgs = resolve_configs(rung, record["config_rung"], model, validation)
        print(f"R{rung} one-epoch quality run", flush=True)
        record["quality"] = quality(folder, cfgs["quality"], rung, [gpu], {})
    save(folder / "result.json", record)
    print(f"R{rung} quality {record['quality']['status']}", flush=True)


def summarize(top: Path, records: dict[int, dict]) -> None:
    for rung, current in records.items():
        parent = current.get("config_rung") if rung == 9 else rung - 1
        previous = records.get(parent, {})
        if all(row.get("quality", {}).get("status") == "pass" for row in (current, previous)):
            if "vs_parent" not in current:
                current["vs_parent"] = compare(previous["quality"], current["quality"])
    save(top / "results.json", {"host": socket.gethostname(), "hardware": "NVIDIA TITAN RTX",
                               "rungs": [records[k] for k in sorted(records)]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    preflight(args.gpu)
    top = args.out.resolve()
    top.mkdir(parents=True, exist_ok=True)
    options = args.model, args.validation.resolve(), args.gpu
    records = {}
    for rung in (6, 7, 8):
        records[rung] = measure_profiles(top, rung, rung, *options)
        summarize(top, records)
    for record in records.values():
        measure_quality(top, record, *options)
        summarize(top, records)
    viable = [k for k, record in records.items()
              if record.get("controlled", {}).get("status") == "pass" and record["quality"]["status"] == "pass"]
    if viable:
        records[9] = measure_profiles(top, 9, max(viable), *options)
        summarize(top, records)
        measure_quality(top, records[9], *options)
    else:
        records[9] = {"rung": 9, "status": "skipped", "reason": "No earlier rung completed training and evaluation"}
    summarize(top, records)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Memory and speed of the cookbook rungs (docs/cookbook/README.md, step 4), one row per run folder.

    python scripts/analysis/rung_table.py runs/*_r0_fixed_tslm runs/*_r1_sdpa ...

Give the folders in rung order, only rungs that were kept before this one plus the one being
tried. Each row is compared with the row before it (the rung it was added to). Keep rule, fixed
before the runs: a rung that passed its gradient check (step 4a) and trained without error stays
if it lowers peak reserved memory by at least 0.25 GiB, or raises samples/s by at least 5% without
raising peak memory by more than 0.25 GiB. A run that did not finish has no summary.json and is
printed as "failed" (drop it).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MEMORY_GIB = 0.25
SPEED_GAIN = 0.05


def read(folder: Path) -> dict:
    name = json.loads((folder / "config.json").read_text())["config"]["name"]
    summary = folder / "summary.json"
    if not summary.exists():
        return {"run": name, "failed": True}
    s = json.loads(summary.read_text())
    rows = list(csv.DictReader((folder / "train_log.csv").open()))
    last = rows[-1]
    return {"run": name, "failed": False, "steps": s["steps"], "peak_gib": s["peak_reserved_gib"],
            "samples_per_s": float(last["samples_per_s"]), "loss": float(last["loss"])}


def keep(prev: dict, cur: dict) -> str:
    if cur["failed"]:
        return "failed: drop"
    if prev is None or prev["failed"]:
        return "reference"
    if cur["peak_gib"] is None or prev["peak_gib"] is None:
        return "no GPU memory recorded"
    saved = prev["peak_gib"] - cur["peak_gib"]
    faster = cur["samples_per_s"] / prev["samples_per_s"] - 1
    if saved >= MEMORY_GIB:
        return f"keep (saves {saved:.2f} GiB)"
    if faster >= SPEED_GAIN and saved > -MEMORY_GIB:
        return f"keep ({faster:+.0%} samples/s)"
    return "drop (no gain)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    args = ap.parse_args()
    print("| Rung | Steps | Peak reserved (GiB) | Samples/s | Last logged loss | Decision |")
    print("|---|---:|---:|---:|---:|---|")
    prev = None
    for folder in args.folders:
        cur = read(folder)
        if cur["failed"]:
            print(f"| {cur['run']} | | | | | {keep(prev, cur)} |")
            continue
        print(f"| {cur['run']} | {cur['steps']} | {cur['peak_gib']} | {cur['samples_per_s']:.2f} | {cur['loss']:.4f} | {keep(prev, cur)} |")
        prev = cur


if __name__ == "__main__":
    main()

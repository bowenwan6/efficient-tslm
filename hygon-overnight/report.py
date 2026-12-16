"""Print a Markdown summary for a complete or partial overnight run."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print("# Hygon overnight reverse ablation\n")
    print("| Job | Status |")
    print("|---|---|")
    jobs = sorted(args.run.glob("gpu-*"))
    for job in jobs:
        status = job / "exit.txt"
        state = "complete" if (job / "complete").exists() else (
            f"stopped ({status.read_text().strip()})" if status.exists() else "pending or running")
        print(f"| {job.name} | {state} |")
    print("\n## Inference on one 600-step window\n")
    print("| Job | Arm | Batch | Median ms | P95 ms | Requests/s | Peak allocated GiB |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for job in jobs:
        for timing in sorted((job / "full").glob("*/batch*-max4.json")):
            m = load(timing)
            print(f"| {job.name} | {timing.parent.name} | {m['batch']} | "
                  f"{m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['requests_per_s']:.2f} | "
                  f"{m['peak_allocated_gib']:.2f} |")
    print("\n## Accuracy and time-series following\n")
    print("| Job | Arm | Own | Far | Swap | Accuracy gate |")
    print("|---|---|---:|---:|---:|---|")
    for job in jobs:
        gate = job / "full/accuracy-gates.json"
        gates = load(gate) if gate.exists() else {"reference": None, "comparisons": {}}
        for quality in sorted((job / "full").glob("*/quality.json")):
            result = load(quality)
            arm = quality.parent.name
            verdict = "reference" if arm == gates["reference"] else gates["comparisons"].get(arm, {}).get("verdict", "pending")
            values = [result[k]["pooled"][field] for k, field in (
                ("own", "accuracy"), ("far", "follows_new_series"), ("swap", "follows_new_series"))]
            print(f"| {job.name} | {arm} | {values[0]:.1%} | {values[1]:.1%} | {values[2]:.1%} | {verdict} |")


if __name__ == "__main__":
    main()

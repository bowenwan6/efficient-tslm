"""Summary of a torch.profiler Chrome trace: GPU busy time, time per training phase, kernel mix.

    python -m efficient_tslm.profiling.trace runs/<run>/profile/trace.json.gz --steps 10

The busy time is the union of kernel and memcpy intervals on the GPU, so overlapping streams
are not counted twice. Phases are the record_function ranges of scripts/train.py and
EfficientSoftPrompt (CPU time on the host thread; the profiler also mirrors each range on the
GPU timeline, reported as its GPU span).
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

PHASES = ("fetch", "forward", "assemble_inputs", "llm_forward", "loss", "backward", "optimizer")


def _kernel_kind(name: str, cat: str) -> str:
    n = name.lower()
    if "fmha" in n or "attention" in n or "flash" in n:
        return "attention"
    if any(x in n for x in ("gemm", "xmma", "cutlass", "s16816", "nvjet", "sm90", "sm80")):
        return "matmul"
    if cat == "gpu_memcpy" or "copy" in n or "cast" in n:
        return "copy_cast"
    if "reduce" in n or "norm" in n or "softmax" in n:
        return "reduce_norm_softmax"
    if "elementwise" in n or "vectorized" in n:
        return "elementwise"
    return "other"


def summarize_trace(path: str | Path, steps: int) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    spans = [e for e in events if e.get("ph") == "X" and "dur" in e]
    kernels = [e for e in spans if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        return {"steps": steps, "kernels": 0}

    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    busy, (start, end) = 0.0, intervals[0]
    for s, e in intervals[1:]:
        if s > end:
            busy += end - start
            start, end = s, e
        else:
            end = max(end, e)
    busy += end - start
    # The merged interval ends at the latest finish, even across overlapping streams.
    window = end - intervals[0][0]

    cpu, gpu = defaultdict(float), defaultdict(float)
    for e in spans:
        if e.get("cat") == "user_annotation":
            cpu[e["name"]] += e["dur"]
        elif e.get("cat") == "gpu_user_annotation":
            gpu[e["name"]] += e["dur"]
    kinds = defaultdict(float)
    for e in kernels:
        kinds[_kernel_kind(e["name"], e.get("cat", ""))] += e["dur"]
    total = sum(kinds.values())

    def per_step_ms(us: float) -> float:
        return round(us / 1e3 / steps, 2)

    return {
        "steps": steps,
        "window_ms_per_step": per_step_ms(window),
        "gpu_busy_ms_per_step": per_step_ms(busy),
        "gpu_busy_share": round(busy / window, 3),
        "kernels_per_step": round(len(kernels) / steps),
        "cpu_ms_per_step": {k: per_step_ms(cpu[k]) for k in PHASES if k in cpu},
        "gpu_span_ms_per_step": {k: per_step_ms(gpu[k]) for k in PHASES if k in gpu},
        "kernel_time_share": {k: round(v / total, 3) for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--steps", type=int, required=True)
    args = ap.parse_args()
    print(json.dumps(summarize_trace(args.trace, args.steps), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Technique 4 checks G1-G3 and the go/no-go gate for the channel arm, from the outputs of
scripts/sparse_runs/gate.sh (the pytest log, the kernel CSV and the step CSV).

    python scripts/sparse_gate.py --pytest-log <work>/logs/g0_pytest.log \\
        --kernel-dir <work>/results/kernel --steps-dir <work>/results/steps --out <work>/results/gate.json

Rules, fixed in the plan before any GPU data (scripts/sparse_runs/README.md):

* G1: the three GPU tests in tests/test_sparse.py ran and passed (bf16 output error <= 2e-2 and
  every gradient's max error <= 2% of the largest reference gradient, asserted inside the tests),
  and the whole suite has no failure or error. Needs ``pytest -rA``, which lists passed tests.
* G2: FlexAttention with the channel mask, forward + backward, >= 5x faster than SDPA at the
  longest input (50,196 tokens).
* G3: a whole training step at the longest input >= 1.8x faster than the dense arm, with peak
  memory <= 105% of the dense arm.
* Gate (go for the channel arm of G5): G1 passes, the kernel is >= 3x faster than SDPA at the
  longest input, and nothing ran out of memory there (kernel or steps).

Exit status 0 when the gate passes, 1 when it fails, 2 when an input is missing. Uses only the
standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

G1_TESTS = 3  # the kernel at about 2.0k and 5.6k tokens, and one training step
G2_LINE, G3_LINE, G3_MEMORY, GATE_LINE = 5.0, 1.8, 1.05, 3.0


def newest(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern))
    return files[-1] if files else None


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pytest_verdict(text: str) -> dict:
    """Counts from pytest's last line, the G1 tests listed as PASSED, and GPU tests skipped."""
    lines = text.strip().splitlines()
    last = lines[-1] if lines else ""
    counts = {kind: int(n) for n, kind in re.findall(r"(\d+) (passed|failed|errors?|skipped)", last)}
    failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    # the three GPU tests of tests/test_sparse.py; the gate's own tests (tests/test_sparse_gate.py) also
    # have "test_g1_" in their names and do not count
    g1 = [line.split()[1] for line in lines if line.startswith("PASSED") and "tests/test_sparse.py::test_g1_" in line]
    skipped = [line for line in lines if line.startswith("SKIPPED") and "check G1" in line]
    ok = bool(counts.get("passed")) and not failed and not skipped and len(g1) == G1_TESTS
    return {"pass": ok, "counts": counts, "g1_tests_passed": g1, "gpu_tests_skipped": skipped}


def verdicts(pytest_text: str, kernel: list[dict], steps: list[dict], expect_steps: int) -> dict:
    g1 = pytest_verdict(pytest_text)

    longest = max(int(r["history_steps_per_cycle"]) for r in kernel)
    at = {r["variant"]: r for r in kernel if int(r["history_steps_per_cycle"]) == longest}
    channel_kernel = at.get("flex_channel", {})
    speedup = channel_kernel.get("speedup_fwd_bwd_vs_sdpa")
    kernel_x = float(speedup) if speedup else None
    errors = {f"{r['variant']}@{r['tokens']}": float(r["max_abs_err"]) for r in kernel if r.get("max_abs_err")}

    arms = {r["run"]: r for r in steps if r["input"] == f"emt_history_S{longest}"}
    dense, channel = arms.get("dense", {}), arms.get("channel", {})
    step_x = memory = None
    if dense.get("status") == channel.get("status") == "ok":
        step_x = float(dense["step_ms"]) / float(channel["step_ms"])
        if float(dense["peak_allocated_gib"]) > 0:  # measured on a GPU only
            memory = float(channel["peak_allocated_gib"]) / float(dense["peak_allocated_gib"])
    not_ok = [f"kernel {v}: {r['status']}" for v, r in at.items() if r["status"] != "ok"]
    not_ok += [f"steps {a}: {r['status']}" for a, r in arms.items() if r["status"] != "ok"]
    if not arms:
        not_ok.append(f"steps: no rows for emt_history_S{longest}")

    gate = (g1["pass"] and kernel_x is not None and kernel_x >= GATE_LINE and not not_ok
            and longest == expect_steps)
    return {
        "longest_input": {"history_steps": longest, "tokens": int(channel_kernel.get("tokens") or 0),
                          "expected_history_steps": expect_steps},
        "G1": {**g1, "kernel_max_abs_err": errors},
        "G2": {"pass": kernel_x is not None and kernel_x >= G2_LINE, "fwd_bwd_speedup": kernel_x, "line": G2_LINE},
        "G3": {"pass": step_x is not None and step_x >= G3_LINE and memory is not None and memory <= G3_MEMORY,
               "step_speedup": step_x, "memory_vs_dense": memory,
               "lines": {"speedup": G3_LINE, "memory": G3_MEMORY},
               "compiled_graphs": {a: r.get("compiled_graphs") for a, r in arms.items()}},
        "not_ok_at_longest": not_ok,
        "gate": {"pass": gate, "kernel_line": GATE_LINE},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pytest-log", type=Path, required=True)
    ap.add_argument("--kernel-dir", type=Path, required=True)
    ap.add_argument("--steps-dir", type=Path, required=True)
    ap.add_argument("--expect-steps", type=int, default=600, help="history steps per cycle of the longest input")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    kernel_csv = newest(args.kernel_dir, "*_sparse_kernel.csv")
    steps_csv = newest(args.steps_dir, "*_steps.csv")
    missing = [name for name, found in (("pytest log", args.pytest_log.exists()), ("kernel CSV", kernel_csv),
                                        ("steps CSV", steps_csv)) if not found]
    if missing:
        print(f"missing: {', '.join(missing)}")
        sys.exit(2)

    result = verdicts(args.pytest_log.read_text(errors="replace"), read_rows(kernel_csv), read_rows(steps_csv),
                      args.expect_steps)
    result["files"] = {"pytest": str(args.pytest_log), "kernel": str(kernel_csv), "steps": str(steps_csv)}
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    sys.exit(0 if result["gate"]["pass"] else 1)


if __name__ == "__main__":
    main()

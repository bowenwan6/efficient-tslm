"""scripts/sparse_gate.py (the Technique 4 gate) on made-up logs and CSVs, and the run scripts' syntax."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "sparse_gate.py"

PASSING_PYTEST = """\
PASSED tests/test_sparse.py::test_g1_compiled_kernel_in_bf16[2k]
PASSED tests/test_sparse.py::test_g1_compiled_kernel_in_bf16[5k]
PASSED tests/test_sparse.py::test_g1_training_step_on_cuda
======================== 86 passed in 512.30s ========================
"""


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def kernel_rows(speedup_at_600: float, status_at_600: str = "ok") -> list[dict]:
    rows = []
    for steps, tokens in ((60, 5646), (600, 50196)):
        for variant in ("sdpa", "flex_causal", "flex_channel"):
            last = steps == 600 and variant == "flex_channel"
            rows.append({"history_steps_per_cycle": steps, "variant": variant, "tokens": tokens,
                         "status": status_at_600 if last else "ok",
                         "speedup_fwd_bwd_vs_sdpa": speedup_at_600 if last else 1.0,
                         "max_abs_err": "" if steps == 600 else 0.004})
    return rows


def step_rows(dense_ms: float, channel_ms: float, dense_gib: float = 10.0, channel_gib: float = 9.8) -> list[dict]:
    rows = []
    for steps in (60, 600):
        for arm, ms, gib in (("dense", dense_ms, dense_gib), ("channel", channel_ms, channel_gib)):
            rows.append({"run": arm, "input": f"emt_history_S{steps}", "status": "ok", "step_ms": ms,
                         "peak_allocated_gib": gib, "compiled_graphs": 1 if arm == "channel" else 0})
    return rows


def run_gate(tmp_path: Path, pytest_text: str, kernel: list[dict], steps: list[dict]) -> tuple[int, dict]:
    (tmp_path / "pytest.log").write_text(pytest_text)
    write_csv(tmp_path / "kernel" / "20261207-100000_sparse_kernel.csv", kernel)
    write_csv(tmp_path / "steps" / "20261207-100500_sp_lora_p4_history_channel_steps.csv", steps)
    out = tmp_path / "gate.json"
    proc = subprocess.run([sys.executable, str(GATE), "--pytest-log", str(tmp_path / "pytest.log"),
                           "--kernel-dir", str(tmp_path / "kernel"), "--steps-dir", str(tmp_path / "steps"),
                           "--out", str(out)], capture_output=True, text=True)
    return proc.returncode, json.loads(out.read_text())


def test_everything_passes(tmp_path):
    rc, v = run_gate(tmp_path, PASSING_PYTEST, kernel_rows(6.0), step_rows(4500.0, 2000.0))
    assert rc == 0
    assert v["G1"]["pass"] and v["G2"]["pass"] and v["G3"]["pass"] and v["gate"]["pass"]
    assert v["longest_input"] == {"history_steps": 600, "tokens": 50196, "expected_history_steps": 600}
    assert v["G3"]["step_speedup"] == pytest.approx(2.25)


def test_gate_passes_between_the_gate_line_and_the_g2_line(tmp_path):
    rc, v = run_gate(tmp_path, PASSING_PYTEST, kernel_rows(3.5), step_rows(4500.0, 3000.0))
    assert rc == 0 and v["gate"]["pass"]
    assert not v["G2"]["pass"] and not v["G3"]["pass"]  # 3.5x < 5x; 1.5x < 1.8x


def test_kernel_below_three_fails_the_gate(tmp_path):
    rc, v = run_gate(tmp_path, PASSING_PYTEST, kernel_rows(2.9), step_rows(4500.0, 2000.0))
    assert rc == 1 and not v["gate"]["pass"]


def test_more_memory_than_105_percent_fails_g3_only(tmp_path):
    rc, v = run_gate(tmp_path, PASSING_PYTEST, kernel_rows(6.0), step_rows(4500.0, 2000.0, 10.0, 10.6))
    assert rc == 0 and not v["G3"]["pass"] and v["G3"]["memory_vs_dense"] == pytest.approx(1.06)


def test_out_of_memory_at_the_longest_input_fails_the_gate(tmp_path):
    rc, v = run_gate(tmp_path, PASSING_PYTEST, kernel_rows(6.0, status_at_600="oom"), step_rows(4500.0, 2000.0))
    assert rc == 1 and v["not_ok_at_longest"] == ["kernel flex_channel: oom"]


@pytest.mark.parametrize("text", [
    PASSING_PYTEST.replace("86 passed", "85 passed, 1 failed"),
    PASSING_PYTEST.replace("PASSED tests/test_sparse.py::test_g1_training_step_on_cuda\n", ""),
    "SKIPPED [2] tests/test_sparse.py:349: needs a GPU (check G1)\n" + PASSING_PYTEST,
])
def test_g1_needs_all_three_gpu_tests_and_no_failure(tmp_path, text):
    rc, v = run_gate(tmp_path, text, kernel_rows(6.0), step_rows(4500.0, 2000.0))
    assert rc == 1 and not v["G1"]["pass"] and not v["gate"]["pass"]


def test_the_gates_own_g1_named_tests_do_not_count_as_gpu_tests(tmp_path):
    own = "".join(f"PASSED tests/test_sparse_gate.py::test_g1_needs_all_three_gpu_tests_and_no_failure[text{i}]\n" for i in range(3))
    rc, v = run_gate(tmp_path, own + PASSING_PYTEST, kernel_rows(6.0), step_rows(4500.0, 2000.0))
    assert rc == 0 and v["G1"]["pass"] and len(v["G1"]["g1_tests_passed"]) == 3
    rc, v = run_gate(tmp_path, own + PASSING_PYTEST.replace("PASSED tests/test_sparse.py::test_g1_training_step_on_cuda\n", ""),
                     kernel_rows(6.0), step_rows(4500.0, 2000.0))
    assert rc == 1 and not v["G1"]["pass"]


def test_missing_inputs_exit_2(tmp_path):
    proc = subprocess.run([sys.executable, str(GATE), "--pytest-log", str(tmp_path / "none.log"),
                           "--kernel-dir", str(tmp_path), "--steps-dir", str(tmp_path)], capture_output=True, text=True)
    assert proc.returncode == 2 and "missing" in proc.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", sorted((ROOT / "scripts" / "sparse_runs").glob("*.sh")), ids=lambda p: p.name)
def test_run_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0

import copy
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

root = Path(__file__).resolve().parent
out = root.parent
repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from run3090 import CHANGES

arms = ("no_encoder_gc", "no_gc", "no_bf16", "full_logits", "no_sdpa")
base = yaml.safe_load((out / "dense/input.yaml").read_text())
assert [base["train"][k] for k in ("seed", "batch_size", "grad_accum", "max_steps")] == [0, 1, 8, 300]
for name in (*arms, "no_tiles"):
    assert len(CHANGES[name]) == 1
    assert all(key in base["model"] and base["model"][key] != value for key, value in CHANGES[name].items())
if "--plan" in sys.argv:
    print("Reusing dense and no_tiles. Then:", ", ".join(arms))
    sys.exit(0)


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(text)
    tmp.replace(path)


def capture_smi(gpu, query):
    return subprocess.check_output(["nvidia-smi", "-i", gpu, query, "--format=csv,noheader,nounits"], text=True).strip()


def wait_for_gpu(gpu):
    deadline = time.monotonic() + 8 * 3600
    while time.monotonic() < deadline:
        if not capture_smi(gpu, "--query-compute-apps=pid") and int(capture_smi(gpu, "--query-gpu=memory.used")) <= 256:
            return
        time.sleep(15)
    raise RuntimeError(f"GPU {gpu} did not become idle")


def read_row(path, expected_order=None):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["step"]) for row in rows] == list(range(20, 301, 20)), "Incomplete run"
    assert int(rows[-1]["samples"]) == 2400
    for row in rows:
        assert all(math.isfinite(float(row[key])) for key in ("loss", "grad_norm", "peak_reserved_gib", "samples_per_s")), "Non-finite metrics"
    assert float(rows[-1]["token_change"]) > 0.05, "Inactive encoder"
    order = [(row["step"], row["order_hash"]) for row in rows]
    assert expected_order is None or order == expected_order, "Different sample order"
    return (float(rows[-1]["peak_reserved_gib"]), float(rows[-1]["samples_per_s"])), order


def run_arm(name, removed, gpu, env, order):
    wait_for_gpu(gpu)
    print(f"{time.strftime('%F %T')} starting {name}", flush=True)
    directory = root / name
    directory.mkdir(exist_ok=False)
    cfg = copy.deepcopy(base)
    cfg["name"] = name
    for arm in removed:
        cfg["model"].update(CHANGES[arm])
    config = directory / "input.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = directory / "train.log"
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, "-u", "scripts/train.py", "--config", str(config), "--out", str(directory)], cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        oom = "out of memory" in log.read_text().lower()
        return None, "OOM" if oom else f"failed (exit {result.returncode})"
    try:
        summary, = directory.glob("*/summary.json")
        metrics, _ = read_row(summary.parent / "train_log.csv", order)
        return metrics, "pass"
    except (ValueError, AssertionError, OSError) as error:
        return None, f"invalid ({error or 'incomplete artifacts'})"


def main():
    report = root / "results.md"
    atomic_write(report, "# RTX 3090 overnight reverse ablations\n\nWaiting for dense/r6 and no_tiles to pass validation.\n")
    deadline = time.monotonic() + 2 * 3600
    gate = out / "record-exit.txt"
    print("Waiting for the existing paired benchmark", flush=True)
    while time.monotonic() < deadline and not (gate.exists() and gate.read_text().strip()):
        time.sleep(10)
    if not gate.exists() or gate.read_text().strip() != "0":
        raise RuntimeError("Existing pair did not pass. See record.log and controller.log.")
    gpu = (out / "gpu.txt").read_text().strip()
    env = os.environ.copy()
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=capture_smi(gpu, "--query-gpu=uuid"), HF_HUB_OFFLINE="1", ETSLM_DEVICE="cuda", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(root / "cache"), HF_HOME=str(root / "cache/hf"))
    baseline, order = read_row(out / "dense/train_log.csv")
    no_tiles, _ = read_row(out / "no_tiles/train_log.csv", order)
    results = {"r6": (baseline, "reference"), "no_tiles": (no_tiles, "pass")}

    def improves(metrics):
        memory, speed = metrics
        return baseline[0] - memory >= 0.25 - 1e-8 or (speed / baseline[1] >= 1.05 and memory - baseline[0] <= 0.25 + 1e-8)

    def section():
        lines = ["## Overnight reverse ablation", "", f"RTX 3090 GPU {gpu}. All valid arms ran 300 steps with seed 0, microbatch 1, accumulation 8, and matching sample order.", "", "| Arm | Peak reserved GiB | Samples/s | Status |", "|---|---:|---:|---|"]
        for name, (metrics, status) in results.items():
            if metrics is None:
                lines.append(f"| {name} | — | — | {status} |")
            else:
                memory, speed = metrics
                lines.append(f"| {name} | {memory:.2f} | {speed:.2f} | {status} |")
        return "\n".join(lines) + "\n"

    def save_partial():
        atomic_write(report, "# RTX 3090 overnight results\n\n" + section())

    save_partial()
    for name in arms:
        results[name] = run_arm(name, (name,), gpu, env, order)
        print(name, results[name], flush=True)
        save_partial()

    selected = [name for name, (metrics, status) in results.items() if status == "pass" and improves(metrics)]
    notes = "Single-arm candidates meeting the resource threshold: " + (", ".join(selected) or "none") + "."
    if len(selected) > 1:
        results["combined"] = run_arm("combined", selected, gpu, env, order)
        value, status = results["combined"]
        notes += " The combined run " + ("met the same resource threshold." if status == "pass" and improves(value) else "did not meet the same resource threshold.")
    notes += " Numerical parity, accuracy, and time-series evaluations remain pending.\n"
    result_section = section() + "\n" + notes
    atomic_write(report, "# RTX 3090 overnight results\n\n" + result_section)
    for record in (out / "3090-reverse-ablation.md", repo / "docs/cookbook/3090-reverse-ablation.md"):
        content = record.read_text()
        if "## Overnight reverse ablation" not in content:
            atomic_write(record, content.rstrip() + "\n\n" + result_section)
    print("Saved", report, flush=True)


if __name__ == "__main__":
    main()

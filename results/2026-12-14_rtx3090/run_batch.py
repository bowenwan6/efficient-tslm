import copy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

root = Path(__file__).resolve().parent
state_file = root / "state.json"


def state(**fields):
    tmp = state_file.with_suffix(".new")
    tmp.write_text(json.dumps(fields) + "\n")
    tmp.replace(state_file)


def rows_for(directory):
    logs = list(directory.glob("*/train_log.csv"))
    return list(csv.DictReader(logs[0].read_text().splitlines())) if logs else []


def show_progress():
    info = json.loads(state_file.read_text()) if state_file.exists() else {}
    print("RTX 3090 | microbatch capacity and throughput\n")
    print(info.get("message", "Waiting for the launcher"))
    if "directory" in info:
        rows = rows_for(root / info["directory"])
        last = next((row for row in reversed(rows) if row.get("step", "").isdigit() and row.get("samples_per_s")), {})
        step, total = int(last.get("step", 0)), info["steps"]
        filled = min(30, step * 30 // total)
        print(f"[{'#' * filled}{'-' * (30 - filled)}] {step}/{total} steps   {last.get('samples_per_s', '—')} samples/s")
    report = root / "results.md"
    if report.exists():
        print("\n" + report.read_text())
    print("\nCtrl+C closes this display. Training continues in tmux.")


def smi(gpu, query):
    return subprocess.check_output(["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits"], text=True).strip()


def wait_for_card(candidates, reason):
    state(message=reason)
    print(reason, flush=True)
    deadline = time.monotonic() + 4 * 3600
    while time.monotonic() < deadline:
        for gpu in candidates:
            if int(smi(gpu, "--query-gpu=memory.used")) <= 256 and not smi(gpu, "--query-compute-apps=pid"):
                return gpu
        time.sleep(15)
    raise RuntimeError("No eligible idle RTX 3090 became available")


def run_arm(repo, base, gpu, env, arm, batch, phase):
    wait_for_card((gpu,), f"Checking GPU {gpu} before {phase} {arm}")
    steps, log_every = (20, 5) if phase == "smoke" else (300, 20)
    directory = root / f"{phase}-b{batch}-{arm}"
    directory.mkdir(exist_ok=False)
    cfg = copy.deepcopy(base)
    cfg["name"] = directory.name
    cfg["train"].update(batch_size=batch, grad_accum=8 // batch, max_steps=steps, log_every=log_every)
    if arm == "no_tiles":
        cfg["model"]["tiled_mlp_chunk"] = None
    config = directory / "input.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    state(message=f"GPU {gpu} · microbatch {batch} · {phase} · {arm}", directory=directory.name, steps=steps)
    log = directory / "train.log"
    with log.open("w") as stream:
        code = subprocess.run([sys.executable, "-u", "scripts/train.py", "--config", str(config), "--out", str(directory)], cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    if code and "out of memory" in log.read_text().lower():
        return None
    if code:
        raise RuntimeError(f"{directory.name} exited {code}; see {log}")
    rows = rows_for(directory)
    assert [int(r["step"]) for r in rows] == list(range(log_every, steps + 1, log_every))
    assert int(rows[-1]["samples"]) == steps * 8
    assert all(math.isfinite(float(row[k])) for row in rows for k in ("loss", "grad_norm", "peak_reserved_gib", "samples_per_s"))
    assert float(rows[-1]["token_change"]) > 0.05
    summary, = directory.glob("*/summary.json")
    assert (summary.parent / "checkpoint.pt").stat().st_size > 0
    order = [(r["step"], r["order_hash"]) for r in rows]
    return float(rows[-1]["peak_reserved_gib"]), float(rows[-1]["samples_per_s"]), order


def experiment(repo, base):
    arms = ("r6", "no_tiles")
    gpu = wait_for_card((0, 3, 1), "Waiting for an idle GPU (0, 3, or 1). GPU 2 is reserved for the running ablation.")
    env = os.environ.copy()
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=smi(gpu, "--query-gpu=uuid"), HF_HUB_OFFLINE="1", ETSLM_DEVICE="cuda", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(root / "cache"), HF_HOME=str(root / "cache/hf"))
    report = root / "results.md"
    lines = [f"# Microbatch capacity and throughput · GPU {gpu}", "", "Seed 0 and effective batch 8. The 300-step comparison uses the same microbatch for both arms.", "", "| Microbatch | Phase | Arm | Peak reserved GiB | Samples/s |", "|---:|---|---|---:|---:|"]
    with report.open("w") as file:
        print("\n".join(lines), file=file)

    def record(batch, phase, arm, result):
        metrics = f"{result[0]:.2f} | {result[1]:.2f}" if result else "OOM | —"
        with report.open("a") as file:
            print(f"| {batch} | {phase} | {arm} | {metrics} |", file=file)

    for batch in (8, 4, 2):
        for phase in ("smoke", "bench"):
            pair = []
            for arm in arms:
                result = run_arm(repo, base, gpu, env, arm, batch, phase)
                record(batch, phase, arm, result)
                pair.append(result)
            if any(result is None for result in pair):
                break
            assert pair[0][2] == pair[1][2], "Sample order differs between arms"
        else:
            difference = (pair[1][1] / pair[0][1] - 1) * 100
            with report.open("a") as file:
                print(f"\nAt microbatch {batch}, removing tiling changed peak reserved memory by {pair[1][0]-pair[0][0]:+.2f} GiB and throughput by {difference:+.1f}%. Both 300-step arms saw the same samples in the same order.", file=file)
            state(message=f"Finished on GPU {gpu} at microbatch {batch}. See results.md.")
            return
    raise RuntimeError("No shared microbatch among 8, 4, and 2 passed")


if "--progress" in sys.argv:
    show_progress()
else:
    repo = Path(sys.argv[1]).resolve()
    base = yaml.safe_load((root.parent / "dense/input.yaml").read_text())
    assert base["model"]["tiled_mlp_chunk"] == 128
    if "--plan" in sys.argv:
        print("Pair r6 and no_tiles on one idle GPU; smoke 20 and compare 300; microbatch 8, with matched fallback 4 or 2 on OOM.")
    else:
        try:
            experiment(repo, base)
        except Exception as error:
            state(message=f"Stopped: {error}. See batch.log.")
            raise

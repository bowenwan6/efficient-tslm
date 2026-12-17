"""Run R6 epochs 7–12 on validation and test the selected checkpoint on Modal."""

import csv
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

SNAPSHOT = Path("/tmp/r6-a10-handoff/r6-a10-seed0-v3")
HERE = Path(__file__).resolve().parent
RUNS = range(7, 13)
app = modal.App("r6-a10-checkpoint-acceptance")
MOUNT = Path("/r6")
HANDOFF = SNAPSHOT.parent / "eval-handoff"
volume = modal.Volume.from_name("r6-a10-eval")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .add_local_dir(str(HANDOFF / "source"), remote_path="/opt/tslm", copy=True)
    .run_commands(
        "python -m pip install /opt/tslm transformers==4.57.3 peft==0.18.0 huggingface_hub==0.36.0"
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"})
    .add_local_file(str(HERE / "benchmark_lora_merge.py"), "/opt/benchmark_lora_merge.py")
    .add_local_file(str(HANDOFF / "inputs/validation.json"), "/inputs/validation.json")
    .add_local_file(str(HERE / "r6_validation_worker.py"), "/opt/r6_validation_worker.py")
)
image = image.add_local_file(str(SNAPSHOT / "run-config.json"), "/epochs/run-config.json")
for epoch in RUNS:
    for extension in ("pt", "json"):
        name = f"epoch-{epoch:02d}.{extension}"
        image = image.add_local_file(str(SNAPSHOT / name), f"/epochs/{name}")
official_image = image.add_local_file(
    "/tmp/r6-a10-handoff/eval-handoff/inputs/computed_v3.json", "/inputs/computed_v3.json"
)


@app.function(image=image, gpu="A10", cpu=2, memory=16384, timeout=1800,
              max_containers=4, volumes={str(MOUNT): volume})
def evaluate(epoch: int, run_id: str):
    output = MOUNT / run_id / f"epoch-{epoch:02d}"
    try:
        subprocess.run(
            [sys.executable, "-u", "/opt/r6_validation_worker.py", str(epoch), str(output)],
            cwd="/opt/tslm", check=True,
        )
    finally:
        volume.commit()
    return epoch


def pair_differences(before, after, condition):
    def items(records):
        return {
            (r["index"], r["window"], r["reference"], r["own_reference"]): int(r["prediction"] == r["reference"])
            for r in records if r["condition"] == condition
            and (condition == "own" or r["reference"] != r["own_reference"])
        }
    a, b = items(before), items(after)
    if a.keys() != b.keys() or not a:
        raise ValueError(f"Different or empty validation pairs for {condition}")
    by_window = {}
    for key in a:
        by_window.setdefault(key[1], []).append(b[key] - a[key])
    clusters = [(sum(values), len(values)) for values in by_window.values()]
    rng = random.Random(0)
    resamples = []
    for _ in range(4000):
        draw = rng.choices(clusters, k=len(clusters))
        resamples.append(sum(num for num, _ in draw) / sum(n for _, n in draw))
    resamples.sort()
    return {
        "delta": sum(b[k] - a[k] for k in a) / len(a),
        "low": resamples[100], "high": resamples[3900], "questions": len(a), "windows": len(clusters),
    }


@app.function(image=official_image, gpu="A10", cpu=2, memory=16384, timeout=2100, volumes={str(MOUNT): volume})
def official(epoch: int, run_id: str, selection: dict):
    if selection["epoch"] != epoch or epoch not in (11, 12):
        raise ValueError("Expected the validation-selected finalist.")
    run = MOUNT / run_id
    (run / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    volume.commit()
    out = run / f"official-epoch-{epoch:02d}"
    try:
        subprocess.run(
            [
                sys.executable, "-u", "/opt/benchmark_lora_merge.py", "--extra-perturbations",
                "--checkpoint", f"/epochs/epoch-{epoch:02d}.pt", "--config", "/epochs/run-config.json",
                "--questions", "/inputs/computed_v3.json", "--model", "/r6/model",
                "--data-root", "/r6/raw", "--out", str(out),
            ],
            cwd="/opt/tslm", check=True,
        )
    finally:
        volume.commit()
    return (out / "summary.csv").read_text()


@app.function(cpu=0.25, memory=1024, timeout=5400, volumes={str(MOUNT): volume})
def coordinate(run_id: str, saved_run: str):
    pending = {epoch: evaluate.spawn(epoch, run_id) for epoch in range(9, 13)}
    for requested_epoch, call in pending.items():
        if call.get() != requested_epoch:
            raise RuntimeError(f"Epoch {requested_epoch} did not finish")
    volume.reload()
    saved = MOUNT / saved_run
    run = MOUNT / run_id
    rows = [
        json.loads(((saved if epoch < 9 else run) / f"epoch-{epoch:02d}" / "validation.json").read_text())
        for epoch in RUNS
    ]
    for epoch in (11, 12):
        record = rows[epoch - RUNS.start]
        with (run / f"epoch-{epoch:02d}/predictions.jsonl").open() as stream:
            record["predictions"] = [json.loads(line) for line in stream]
    comparisons = {
        condition: pair_differences(rows[4]["predictions"], rows[5]["predictions"], condition)
        for condition in ("own", "far", "swap")
    }
    diagnostics = {
        epoch: json.loads((saved / "attention" / f"epoch-{epoch}-attention.json").read_text())
        for epoch in (11, 12)
    }
    # Keep the minimum-loss finalist by default. Choose 12 only if its Far gain is supported
    # and the paired lower bounds clear the 3 pp noninferiority margin for Own and Swap.
    own, far, swap = (comparisons[key] for key in ("own", "far", "swap"))
    prefer_12 = own["low"] >= -.03 and swap["low"] >= -.03 and far["low"] > 0
    selected = 12 if prefer_12 else 11
    selection = {
        "epoch": selected,
        "prior_results": saved_run,
        "rule": "Prefer epoch 12 if Far improves and paired Own and Swap losses are within 3 points; otherwise use the minimum-loss finalist, epoch 11.",
        "pairs_12_minus_11": comparisons,
        "validation": [{k: v for k, v in r.items() if k != "predictions"} for r in rows],
        "diagnostics": {epoch: {key: row[key] for key in ("n", "A1", "A2", "initial_reference")}
                        for epoch, row in diagnostics.items()},
    }
    print(f"Selected epoch {selected} on validation: {json.dumps(comparisons)}", flush=True)
    test_csv = official.remote(selected, run_id, selection)
    assert len(list(csv.DictReader(test_csv.splitlines()))) == 4
    print(f"Completed {run_id}\n{test_csv}", flush=True)


@app.local_entrypoint()
def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"results/r6-acceptance-{stamp}"
    task = coordinate.spawn(run_id, "results/r6-acceptance-20261217-141459")
    print(f"Results directory: {run_id}; coordinator: {task.object_id}", flush=True)
    task.get()

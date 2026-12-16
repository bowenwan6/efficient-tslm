import copy
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

root = Path(__file__).resolve().parent
state_path = root / "state.json"
steps = 3474
arms = ("r6", "no_tiles")


def update(message, **details):
    tmp = state_path.with_suffix(".new")
    tmp.write_text(json.dumps(dict(message=message, **details)) + "\n")
    tmp.replace(state_path)
    print(message, flush=True)


def progress():
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    print("RTX 3090 | 1-epoch Accuracy and time-series evaluation\n")
    print(state.get("message", "Waiting for the launcher"))
    if "run" in state:
        run = root / state["run"]
        if state["phase"] == "train":
            files = list(run.glob("*/train_log.csv"))
            rows = list(csv.DictReader(files[0].read_text().splitlines())) if files else []
            last = next((row for row in reversed(rows) if row.get("step", "").isdigit()), {})
            done = min(steps, int(last.get("step", 0)))
            filled = done * 30 // steps
            print(f"[{'#' * filled}{'-' * (30 - filled)}] {done}/{steps} steps   {last.get('samples_per_s', '—')} samples/s")
        else:
            log = run / f"{state['phase']}.log"
            matches = re.findall(r"^\s*(own|far|swap|near|scale|lower):\s+(\d+)/(\d+)", log.read_text() if log.exists() else "", re.M)
            if matches:
                condition, done, total = matches[-1]
                filled = min(30, int(done) * 30 // max(1, int(total)))
                print(f"{condition} [{'#' * filled}{'-' * (30 - filled)}] {done}/{total} questions")
    report = root / "results.md"
    if report.exists():
        print("\n" + report.read_text())


def smi(gpu, query):
    return subprocess.check_output(["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits"], text=True).strip()


def idle_gpu(candidates, deadline):
    while time.monotonic() < deadline:
        for gpu in candidates():
            if int(smi(gpu, "--query-gpu=memory.used")) <= 256 and not smi(gpu, "--query-compute-apps=pid"):
                return gpu
        time.sleep(15)
    raise RuntimeError("No idle RTX 3090 available within the budget")


def invoke(command, repo, env, log):
    with log.open("w") as output:
        code = subprocess.run([sys.executable, "-u", *command], cwd=repo, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"Exit {code}; see {log}")


def train(repo, env, gpu, deadline, base, arm, seed):
    idle_gpu(lambda: (gpu,), deadline)
    name = f"seed{seed}-{arm}"
    run = root / name
    run.mkdir(exist_ok=False)
    cfg = copy.deepcopy(base)
    cfg["name"] = name
    cfg["train"].update(batch_size=8, grad_accum=1, seed=seed, epochs=1, log_every=20, save_initial=False, save_every=0)
    cfg["train"].pop("max_steps", None)
    cfg["train"].pop("max_minutes", None)
    if arm == "no_tiles":
        cfg["model"]["tiled_mlp_chunk"] = None
    config = run / "input.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    update(f"GPU {gpu} · seed {seed} · {arm} · training", run=name, phase="train")
    invoke(["scripts/train.py", "--config", str(config), "--out", str(run)], repo, env, run / "train.log")
    summary, = run.glob("*/summary.json")
    with (summary.parent / "train_log.csv").open() as file:
        rows = list(csv.DictReader(file))
    expected = [*range(20, steps, 20), steps]
    assert [int(r["step"]) for r in rows] == expected, "Incomplete epoch"
    assert int(rows[-1]["samples"]) == 8 * steps
    assert all(math.isfinite(float(r[k])) for r in rows for k in ("loss", "grad_norm"))
    assert float(rows[-1]["token_change"]) > .05
    assert (summary.parent / "checkpoint.pt").stat().st_size
    return run, summary.parent / "checkpoint.pt", [r["order_hash"] for r in rows]


def evaluate(repo, env, gpu, deadline, trained, conditions, phase):
    idle_gpu(lambda: (gpu,), deadline)
    run, checkpoint, _ = trained
    output = run / phase
    update(f"GPU {gpu} · {run.name} · evaluating {', '.join(conditions)}", run=run.name, phase=phase)
    invoke(["scripts/evaluate_computed.py", "--config", str(run / "input.yaml"), "--checkpoint", str(checkpoint), "--conditions", *conditions, "--batch-size", "8", "--out", str(output)], repo, env, run / f"{phase}.log")
    metrics = json.loads((output / "metrics.json").read_text())["summary"]
    return output, {key: metrics[key]["pooled"] for key in conditions}


def main(repo):
    out = root.parent
    base = yaml.safe_load((out / "dense/input.yaml").read_text())
    assert base["model"]["tiled_mlp_chunk"] == 128
    assert json.loads((out / "batch-size/state.json").read_text())["message"].endswith("at microbatch 8. See results.md.")
    assert (out / "batch-size/exit.txt").read_text().strip() == "0"
    launch_deadline = time.monotonic() + 5 * 3600
    update("Waiting for an idle RTX 3090. GPU 2 stays reserved until the prior ablation exits.")

    def candidates():
        allowed = (3, 0, 1)
        return (*allowed, 2) if (out / "overnight/exit.txt").exists() else allowed

    gpu = idle_gpu(candidates, launch_deadline)
    started = time.monotonic()
    deadline = started + 6 * 3600
    env = os.environ.copy()
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=smi(gpu, "--query-gpu=uuid"), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", ETSLM_DEVICE="cuda", XDG_CACHE_HOME=str(root / "cache"), HF_HOME=str(root / "cache/hf"))
    report = root / "results.md"
    report.write_text(f"# RTX 3090 one-epoch MLP tiling quality comparison\n\nGPU {gpu}, microbatch 8, 3,474 optimizer steps per arm. Same seed, samples, and training schedule within each pair.\n\n| Seed | Arm | Own accuracy | Far follows | Swap follows |\n|---:|---|---:|---:|---:|\n")
    first_pair = None
    verdicts = []
    for seed in (0, 1):
        if seed and deadline - time.monotonic() < (time.monotonic() - started) * 1.15:
            with report.open("a") as file:
                print("\nSeed 1 was deferred because a complete repeat was unlikely to fit the remaining budget.", file=file)
            break
        trained = [train(repo, env, gpu, deadline, base, arm, seed) for arm in arms]
        assert trained[0][2] == trained[1][2], "Training sample order differs"
        evaluations = [evaluate(repo, env, gpu, deadline, run, ("own", "far", "swap"), "eval") for run in trained]
        a, b = [item[0] for item in evaluations]
        invoke(["scripts/analysis/standin_computed.py", "compare", "--section", "cookbook", "--out", str(a), "--against", str(b)], repo, dict(env, CUDA_VISIBLE_DEVICES=""), root / f"seed{seed}-comparison.log")
        comparison = json.loads((b / "comparison_with_A.json").read_text())
        with report.open("a") as file:
            for arm, (_, m) in zip(arms, evaluations):
                print(f"| {seed} | {arm} | {m['own']['accuracy']:.3f} | {m['far']['follows_new_series']:.3f} | {m['swap']['follows_new_series']:.3f} |", file=file)
        verdicts.append(f"Seed {seed} cookbook accuracy verdict: {comparison['verdict']}.")
        (root / "verdicts.txt").write_text("\n".join(verdicts) + "\n")
        if seed == 0:
            first_pair = trained
    with report.open("a") as file:
        file.write("\n" + "\n\n".join(verdicts) + "\n")
    if len(verdicts) == 2 and deadline - time.monotonic() >= 40 * 60:
        supplemental = [evaluate(repo, env, gpu, deadline, run, ("near", "scale", "lower"), "extra") for run in first_pair]
        with report.open("a") as file:
            print("\nSeed 0 supplemental perturbations\n\n| Arm | Near follows | Scale follows | Lower follows |\n|---|---:|---:|---:|", file=file)
            for arm, (_, m) in zip(arms, supplemental):
                print(f"| {arm} | {m['near']['follows_new_series']:.3f} | {m['scale']['follows_new_series']:.3f} | {m['lower']['follows_new_series']:.3f} |", file=file)
    update(f"Finished on GPU {gpu}. See results.md and per-arm metrics.")


if "--progress" in sys.argv:
    progress()
elif "--plan" in sys.argv:
    repo = Path(sys.argv[1])
    for name in ("scripts/train.py", "scripts/evaluate_computed.py", "scripts/analysis/standin_computed.py", "data/computed/computed_v3.json"):
        assert (repo / name).is_file(), name
    print("Paired 1-epoch r6 and no_tiles at batch 8, seed 0 then seed 1 as budget allows. Own/far/swap plus optional extra perturbations.")
else:
    try:
        main(Path(sys.argv[1]).resolve())
    except Exception as error:
        update(f"Stopped: {error or 'verification failed'}. See quality.log.")
        raise

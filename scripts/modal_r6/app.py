"""Modal entry points for CPU staging and single-A10 R6 training."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import modal

REPO = Path("/workspace")
STAGE = Path("/handoff")
STORE = Path("/r6")
MODEL_ID = "unsloth/Llama-3.2-1B"
MODEL_REVISION = "9535bd9b1d1dea6acafbdc4813b728796aeb28da"

app = modal.App("efficient-tslm-r6-a10")
volume = modal.Volume.from_name("efficient-tslm-r6-a10", create_if_missing=True)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.36.0", "h5py>=3.10")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.57.3", "peft==0.18.0", "accelerate>=1.0", "numpy>=1.26", "h5py>=3.10",
        "pywavelets", "pyyaml", "pandas", "tqdm", "huggingface_hub==0.36.0", "requests", "nltk",
        "rouge-score", "scikit-learn", "matplotlib", "einops", "einops-exts",
    )
    .env({
        "PYTHONPATH": "/workspace/src:/workspace/third_party/opentslm:/workspace/third_party/open_flamingo",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
    })
)
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    HANDOFF = ROOT.with_name("L4-R6-handoff")
    cpu_image = cpu_image.add_local_dir(HANDOFF, remote_path=str(STAGE))
    gpu_image = (
        gpu_image.add_local_dir(ROOT / "src", remote_path="/workspace/src")
        .add_local_dir(ROOT / "third_party", remote_path="/workspace/third_party")
        .add_local_file(Path(__file__).with_name("runner.py"), remote_path="/workspace/runner.py")
    )


def sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify_inputs(bundle):
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if sha256(bundle / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    config = json.loads((bundle / "3090-r6-seed0-config.json").read_text())["config"]
    required_r6 = {
        "attn": "sdpa", "loss": "answer_only", "bf16_compute": True,
        "gradient_checkpointing": True, "encoder_checkpointing": True,
        "tiled_mlp_chunk": 128, "level_bypass": True, "liger": False,
    }
    for key, expected in required_r6.items():
        if config["model"].get(key) != expected:
            raise ValueError(f"The confirmed R6 configuration requires model.{key}={expected}.")
    if (config["train"]["batch_size"], config["train"]["grad_accum"]) != (8, 1):
        raise ValueError("The confirmed R6 configuration requires microbatch 8 and accumulation 1.")
    full = json.loads((bundle / "computed_v3.json").read_text())
    dev = json.loads((bundle / "validation.json").read_text())
    manifest = json.loads((bundle / "prior-validation.manifest.json").read_text())
    if manifest["source_sha256"] != sha256(bundle / "computed_v3.json"):
        raise ValueError("The dev split refers to a different official bank.")
    if (len(full["train"]), len(full["test"]), len(dev["train"]), len(dev["test"])) != (27796, 3362, 21515, 2084):
        raise ValueError("Unexpected question counts.")
    train, validation, test = ({q["window"] for q in rows} for rows in (dev["train"], dev["test"], full["test"]))
    if train & validation or train & test or validation & test or full["bank"] != dev["bank"]:
        raise ValueError("Split/window overlap or unmatched bank.")
    for first, last, _, side in full["report"]["engine_blocks"]["ranges"]:
        if side == "train":
            if any(first <= x <= last for x in train) and any(first <= x <= last for x in validation):
                raise ValueError(f"Engine block {first}–{last} overlaps train and dev")


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600, volumes={str(STORE): volume}, max_containers=1)
def stage_inputs():
    import h5py
    from huggingface_hub import hf_hub_download, snapshot_download

    verify_inputs(STAGE)
    bundle = STORE / "input"
    bundle.mkdir(parents=True, exist_ok=True)
    for source in STAGE.iterdir():
        if source.is_file():
            shutil.copy2(source, bundle / source.name)
    raw = STORE / "raw"
    dataset_revision = "ea2051a15512212976c22c1a075ec549c7d48eef"
    signals = Path(hf_hub_download("pandalin98/EngineMT-QA", "time_series_data.h5", repo_type="dataset",
                                  revision=dataset_revision, local_dir=raw))
    if signals.stat().st_size != 18838039816:
        raise ValueError(f"Unexpected HDF5 size: {signals.stat().st_size}")
    with h5py.File(signals, "r") as f:
        print("EngineMT HDF5 keys:", list(f.keys()))
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=STORE / "model",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    if not (STORE / "model/model.safetensors").is_file():
        raise FileNotFoundError("Missing the pinned model weights.")
    stamp = {"model": MODEL_ID, "revision": MODEL_REVISION, "dataset_revision": dataset_revision,
             "inputs_sha256": sha256(bundle / "SHA256SUMS")}
    temp = STORE / ".ready.partial"
    temp.write_text(json.dumps(stamp))
    temp.replace(STORE / "ready.json")
    volume.commit()
    return stamp


def run_dir(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Invalid run name.")
    return STORE / "runs" / name


def resolved_config():
    if not (STORE / "ready.json").is_file():
        raise RuntimeError("Run CPU staging before requesting a GPU.")
    bundle = STORE / "input"
    cfg = json.loads((bundle / "3090-r6-seed0-config.json").read_text())["config"]
    cfg["model"]["llm_id"] = str(STORE / "model")
    cfg["data"].update(root=str(STORE / "raw"), questions=str(bundle / "validation.json"),
                       split=str(bundle / "clean_v1.json"))
    # The 3090 artifact is a profiler config. The runner owns the training horizon and time limit.
    for key in ("epochs", "max_steps", "max_minutes", "save_every", "log_every", "num_workers", "probe_samples"):
        cfg["train"].pop(key, None)
    cfg["inputs"] = json.loads((STORE / "ready.json").read_text())
    return cfg


@app.function(image=gpu_image, gpu="A10", cpu=4, memory=16384, timeout=23 * 3600,
              volumes={str(STORE): volume}, max_containers=1)
def train_gpu(name, schedule_epochs, target_epochs, budget_minutes, smoke_steps, validation_limit, stop_stable_after):
    import sys

    sys.path.insert(0, str(REPO))
    from runner import train

    return train(resolved_config(), run_dir(name), schedule_epochs=schedule_epochs,
                 target_epochs=target_epochs, budget_minutes=budget_minutes, smoke_steps=smoke_steps,
                 validation_limit=validation_limit, stop_stable_after=stop_stable_after, commit=volume.commit)


@app.function(image=gpu_image, gpu="A10", cpu=4, memory=16384, timeout=3600,
              volumes={str(STORE): volume}, max_containers=1)
def test_gpu(name, epoch):
    import sys

    sys.path.insert(0, str(REPO))
    from runner import formal_evaluation, require_a10

    require_a10()
    run = run_dir(name)
    config = json.loads((run / "run-config.json").read_text())["config"]
    formal_evaluation(config, run, epoch, STORE / "input/computed_v3.json", run / "formal-test", volume.commit)


@app.function(image=cpu_image, cpu=0.125, memory=256, timeout=24 * 3600,
              volumes={str(STORE): volume}, max_containers=1)
def pipeline(name, budget_minutes):
    """Use one A10 at a time and start long training only after the short benchmark passes."""
    if not (STORE / "ready.json").is_file():
        print(f"CPU staging: {stage_inputs.remote()}", flush=True)
        volume.reload()
    smoke = None
    if (run_dir(name) / "resume.pt").exists():
        print(f"Resuming {name} from its saved training state.", flush=True)
    else:
        smoke = train_gpu.remote(f"{name}-smoke", 15, 10, 20, 300, 0, 0)
        print(f"A10 benchmark: {smoke}", flush=True)
        if smoke["steps"] != 300 or not smoke.get("samples_s", 0) > 0:
            raise RuntimeError("A10 benchmark did not complete 300 steps. Long training was not started.")
    result = train_gpu.remote(name, 15, 15, budget_minutes, 0, 0, 10)
    print(f"Training allocation finished: {result}", flush=True)
    volume.reload()
    summary = run_dir(name) / "convergence.json"
    convergence = json.loads(summary.read_text()) if summary.exists() else {}
    evaluated = convergence.get("epochs_evaluated", 0)
    if evaluated >= 10 and (convergence["stable"] or evaluated == 15):
        epoch = convergence["best_validation_loss_epoch"]
        print(f"Starting formal evaluation at dev-selected epoch {epoch}. Stable: {convergence['stable']}", flush=True)
        test_gpu.remote(name, epoch)
    return {"smoke": smoke, "training": result, "convergence": convergence}


@app.local_entrypoint()
def main(action: str = "check", name: str = "", budget_minutes: int = 0,
         schedule_epochs: int = 10, target_epochs: int = 10, steps: int = 20,
         epoch: int = 0, validation_limit: int = 0, stop_stable_after: int = 0):
    if action == "check":
        verify_inputs(HANDOFF)
        print("Local v3 bank, archived R6 config and held-out engine split verified.")
    elif action == "stage":
        print(stage_inputs.remote())
    elif action in {"smoke", "train"}:
        smoke = steps if action == "smoke" else 0
        minutes = budget_minutes or (20 if smoke else 0)
        if not name or not 2 <= minutes <= 1320 or not 1 <= target_epochs <= schedule_epochs:
            raise ValueError("Supply a run name, a 2–1320 minute budget, and a valid epoch target.")
        if action == "smoke" and not 1 <= steps <= 300:
            raise ValueError("Use 1–300 steps for a short test.")
        call = train_gpu.spawn(name, schedule_epochs, target_epochs, minutes, smoke, validation_limit, stop_stable_after)
        print(f"Function call: {call.object_id}", flush=True)
        print(call.get())
    elif action == "test" and name and epoch > 0:
        test_gpu.remote(name, epoch)
    elif action == "pipeline" and name and len(name) <= 57 and 2 <= budget_minutes <= 1260:
        call = pipeline.spawn(name, budget_minutes)
        print(f"Pipeline function call: {call.object_id}", flush=True)
        print(call.get())
    else:
        raise ValueError("Choose check, stage, smoke, train, test, or pipeline with the required arguments.")

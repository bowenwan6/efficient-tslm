"""Single GPU reverse ablations against cookbook r6. Run from repository root."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from efficient_tslm.config import load_config  # noqa: E402

BASE = "configs/train/cookbook/"
CHANGES = {
    "dense": {}, "no_sdpa": {"attn": "eager"}, "full_logits": {"loss": "full"},
    "no_gc": {"gradient_checkpointing": False}, "no_bf16": {"bf16_compute": False},
    "no_encoder_gc": {"encoder_checkpointing": False}, "no_tiles": {"tiled_mlp_chunk": None},
    "liger": {"liger": True}, "fused": {"loss": "fused"}, "allocator": {},
    "sparse": {"attn": "flex_channel", "sparse": {"mask": "channel", "block": 128, "pad_multiple": 128}},
}


def config(arm, batch, base="r6_tiled_mlp"):
    cfg = load_config(BASE + base + ".yaml")
    cfg["model"].update(CHANGES[arm])
    cfg["name"] = f"{base}_{arm}_b{batch}"
    cfg["train"].update(batch_size=batch, grad_accum=8 // batch, seed=0, save_initial=False)
    if os.getenv("LLM"):
        cfg["model"]["llm_id"] = os.environ["LLM"]
    return cfg


def check_device():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one assigned GPU.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 unavailable.")
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["plan", "parity", "smoke", "bench", "epoch", "final"])
    ap.add_argument("arm", choices=CHANGES, default="dense", nargs="?")
    ap.add_argument("--batch", type=int, choices=[1, 2, 4, 8], default=1)
    ap.add_argument("--base", default="r6_tiled_mlp", choices=[p.stem for p in Path(BASE).glob("r[0-9]_*.yaml")])
    args = ap.parse_args()
    arm, mode = args.arm, args.mode
    cfg = config(arm, args.batch, args.base)
    model = cfg["model"]
    if arm == "allocator":
        os.environ.pop("PYTORCH_ALLOC_CONF", None)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    elif any(os.getenv(k) for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")):
        ap.error("Unset allocator overrides before running a control.")
    if mode == "plan":
        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    if mode == "parity" and arm == "sparse":
        ap.error("Sparse changes connectivity. Use the masked reference tests and paired evaluation.")
    if mode in ("smoke", "bench"):
        cfg["train"].update(max_steps=20 if mode == "smoke" else 300, log_every=5 if mode == "smoke" else 20)
    if mode in ("epoch", "final"):
        cfg["train"]["epochs"] = 1 if mode == "epoch" else 10
    check_device()
    root = Path("runs/reverse")
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{mode}_{cfg['name']}_", dir=root))
    print(out, flush=True)
    path = out / "input.yaml"
    path.write_text(yaml.safe_dump(cfg))
    (out / "allocator.txt").write_text(os.getenv("PYTORCH_CUDA_ALLOC_CONF", "default"))

    def run(script, *args):
        cmd = [sys.executable, "scripts/" + script + ".py", *map(str, args)]
        with (out / (script + ".log")).open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

    if mode == "parity":
        ref = config("dense", args.batch, args.base)["model"]
        if arm == "dense":
            ref = config("dense", args.batch, "r0_fixed_tslm")["model"]
        parity = {"name": "pair", "inputs": {"channels": 33}, "model": {},
                  "runs": [dict(ref, name="ref"), dict(model, name=arm)]}
        path.write_text(yaml.safe_dump(parity))
        run("check_grads", "--config", path, "--length", 600, "--out", out)
        files = list(out.glob("*_grads.csv"))
        if not files:
            raise SystemExit("BLOCKED: missing parity result. Inspect check_grads.log.")
        row = next(csv.DictReader(files[0].read_text().splitlines()))
        strict = arm in ("full_logits", "no_gc", "no_tiles", "no_encoder_gc", "allocator")
        loss, grad = (0.0001, 0.01) if strict else (0.005, 0.05)
        ok = float(row["loss_rel_diff"]) <= loss and all(
            float(row[k + "_rel_l2"]) <= grad for k in ("encoder", "projector", "lora"))
        print(row)
        if not ok:
            raise SystemExit("BLOCKED: parity outside tolerance")
        return
    run("train", "--config", path, "--out", out)
    folder = next(out.glob("*/summary.json")).parent
    rows = list(csv.DictReader((folder / "train_log.csv").read_text().splitlines()))
    if not all(math.isfinite(float(r[k])) for k in ("loss", "grad_norm") for r in rows):
        raise SystemExit("BLOCKED: non-finite training values")
    print(rows[-1])
    if mode == "bench" and not (int(rows[-1]["step"]) == 300 and float(rows[-1]["token_change"]) > 0.05):
        raise SystemExit("BLOCKED: incomplete or inactive encoder")
    if mode in ("epoch", "final"):
        run("evaluate_computed", "--config", path, "--checkpoint", folder / "checkpoint.pt",
            "--conditions", "own", "far", "--batch-size", args.batch, "--out", folder / "computed_eval")
        print(json.loads((folder / "computed_eval/metrics.json").read_text())["summary"])


if __name__ == "__main__":
    main()

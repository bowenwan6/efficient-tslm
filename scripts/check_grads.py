#!/usr/bin/env python
"""Loss and gradients of one training step for every run of a memory config, same weights and input.

    python scripts/check_grads.py --config configs/memory/t1_parity.yaml --length 1200

For each run: seed, build, one forward and backward on the same synthetic input, keep the
gradients of the encoder, projector and LoRA weights. Prints, for each run against the first
run and against the run before it, the loss difference and per-group relative L2 error and
cosine similarity of the gradients. Writes a CSV next to the memory results.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from efficient_tslm.config import deep_merge, load_config
from efficient_tslm.data.synthetic import enginemt_like_sample
from efficient_tslm.models import build_model
from efficient_tslm.utils import append_csv, default_device, seed_everything, timestamp


def one_step(model_cfg: dict, length: int, channels: int, device: str) -> tuple[float, dict]:
    seed_everything(0)
    model = build_model(model_cfg, device)
    model.train()
    batch = [enginemt_like_sample(length, model.get_eos_token(), channels, model.patch_size)]
    loss = model.compute_loss(batch)
    loss.backward()
    groups = {"encoder": model.encoder, "projector": model.projector}
    grads = {name: torch.cat([p.grad.float().flatten().cpu() for p in mod.parameters() if p.grad is not None])
             for name, mod in groups.items()}
    if model.lora_enabled:
        grads["lora"] = torch.cat([p.grad.float().flatten().cpu() for p in model.get_lora_parameters()])
    value = float(loss.detach())
    del model, loss
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return value, grads


def compare(a: tuple[float, dict], b: tuple[float, dict]) -> dict:
    out = {"loss_rel_diff": abs(b[0] - a[0]) / abs(a[0])}
    for name in a[1]:
        ga, gb = a[1][name], b[1][name]
        out[f"{name}_rel_l2"] = float((gb - ga).norm() / ga.norm())
        out[f"{name}_cos"] = float(torch.nn.functional.cosine_similarity(ga.double(), gb.double(), dim=0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--length", type=int, default=1200)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="results/memory")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    channels = int(cfg.get("inputs", {}).get("channels", 33))
    device = default_device()
    csv_path = Path(args.out) / f"{timestamp()}_{cfg['name']}_grads.csv"
    results: list[tuple[str, tuple[float, dict]]] = []
    for run in cfg["runs"]:
        model_cfg = deep_merge(cfg["model"], {k: v for k, v in run.items() if k not in ("name", "measure", "model")})
        try:
            results.append((run["name"], one_step(model_cfg, args.length, channels, device)))
        except Exception as exc:
            print(f"{run['name']}: skipped ({str(exc)[:120]})")
    ref_name, ref = results[0]
    for i, (name, res) in enumerate(results):
        for other_name, other in ([(ref_name, ref)] if i else []) + ([results[i - 1]] if i > 1 else []):
            row = {"run": name, "compared_with": other_name, "loss": res[0], "reference_loss": other[0], **compare(other, res)}
            append_csv(csv_path, row)
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"results: {csv_path}")


if __name__ == "__main__":
    main()

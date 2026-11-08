#!/usr/bin/env python
"""Peak memory and step time of OpenTSLM-SoftPrompt training steps (Technique 1).

Each run in the config fixes one model setting; every input shape is measured with it, from
small to large, and a run stops at its first out-of-memory input. One CSV row per measurement.

    python scripts/memory_sweep.py --config configs/memory/paper_table11.yaml
    python scripts/memory_sweep.py --config configs/memory/t1_sweep.yaml --set measure.steps=5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch

from efficient_tslm.config import deep_merge, load_config
from efficient_tslm.data.synthetic import enginemt_like_sample, simulation_sample
from efficient_tslm.models import build_model
from efficient_tslm.profiling import count_tokens, run_steps
from efficient_tslm.utils import (
    append_csv,
    default_device,
    env_info,
    seed_everything,
    timestamp,
    write_json,
)

BUILD_KEYS = ("llm_id", "attn", "patch_size", "max_patches", "lora", "liger", "tiled_mlp_chunk",
              "encoder_checkpointing", "bf16_compute")


def make_inputs(spec: dict, eos: str, patch_size: int, seed: int) -> list[tuple[str, list[dict]]]:
    kind = spec["kind"]
    if kind == "simulation":
        return [
            (f"sim_N{n}_L{spec['length']}", [simulation_sample(n, spec["length"], eos, patch_size, seed)])
            for n in spec["num_series"]
        ]
    if kind == "enginemt_like":
        return [
            (f"emt_C{spec.get('channels', 33)}_L{length}",
             [enginemt_like_sample(length, eos, spec.get("channels", 33), patch_size, seed=seed)])
            for length in spec["lengths"]
        ]
    raise ValueError(f"unknown input kind {kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. measure.steps=5")
    ap.add_argument("--out", default="results/memory")
    ap.add_argument("--only", nargs="*", default=None, help="run names to keep")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = default_device()
    stamp = timestamp()
    out_dir = Path(args.out)
    csv_path = out_dir / f"{stamp}_{cfg['name']}.csv"
    write_json(out_dir / f"{stamp}_{cfg['name']}.env.json", {"env": env_info(), "config": cfg})
    print(json.dumps(env_info(), indent=1))

    model, built_with = None, None
    for run in cfg["runs"]:
        if args.only and run["name"] not in args.only:
            continue
        model_cfg = deep_merge(cfg["model"], {k: v for k, v in run.items() if k not in ("name", "measure", "model")})
        model_cfg = deep_merge(model_cfg, run.get("model", {}))
        measure = deep_merge(cfg.get("measure", {}), run.get("measure", {}))
        seed_everything(int(measure.get("seed", 0)))

        build_key = json.dumps({k: model_cfg.get(k) for k in BUILD_KEYS}, sort_keys=True)
        if build_key != built_with:
            del model
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            try:
                model = build_model(model_cfg, device)
            except Exception as exc:  # e.g. a kernel patch that does not fit this model
                print(f"{run['name']}: build failed: {exc}", flush=True)
                append_csv(csv_path.with_suffix(".errors.csv"), {"run": run["name"], "error": str(exc)[:300]})
                model, built_with = None, None
                continue
            built_with = build_key
        model.set_loss_mode(model_cfg.get("loss", "full"))
        model.set_gradient_checkpointing(bool(model_cfg.get("gradient_checkpointing", False)))
        model.train()

        if measure.get("optimizer", "trainable") == "encoder_projector":  # what OpenTSLM's script optimizes
            params = list(model.encoder.parameters()) + list(model.projector.parameters())
        else:
            params = [p for g in model.parameter_groups() for p in g["params"]]
        optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.1)

        inputs = make_inputs(cfg["inputs"], model.get_eos_token(), model.patch_size, int(measure.get("seed", 0)))
        for input_name, batch in inputs:
            tokens = count_tokens(model, batch)
            stats = run_steps(model, batch, optimizer, int(measure.get("warmup", 3)), int(measure.get("steps", 10)))
            tps = tokens["total_tokens"] / (stats.step_ms / 1000) if stats.status == "ok" and stats.step_ms > 0 else ""
            row = {
                "config": cfg["name"], "run": run["name"], "input": input_name,
                "attn": model_cfg.get("attn", "eager"),
                "gradient_checkpointing": bool(model_cfg.get("gradient_checkpointing", False)),
                "loss_mode": model_cfg.get("loss", "full"),
                "lora": bool((model_cfg.get("lora") or {}).get("enabled", True)),
                "patch_size": model.patch_size,
                "bf16_compute": bool(model_cfg.get("bf16_compute", False)),
                "encoder_checkpointing": bool(model_cfg.get("encoder_checkpointing", False)),
                "tiled_mlp_chunk": model_cfg.get("tiled_mlp_chunk") or "",
                "liger": bool(model_cfg.get("liger", False)),
                "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
                **tokens, **stats.as_dict(),
                "tokens_per_s": round(tps, 1) if tps != "" else "",
                "warmup": measure.get("warmup", 3), "steps": measure.get("steps", 10),
            }
            append_csv(csv_path, row)
            print(f"{run['name']:28s} {input_name:16s} tokens={tokens['total_tokens']:6d} "
                  f"{stats.status:5s} reserved={stats.peak_reserved_gib:7.2f} GiB "
                  f"alloc={stats.peak_allocated_gib:7.2f} GiB step={stats.step_ms} ms", flush=True)
            if stats.status != "ok" and cfg.get("stop_after_failure", True):
                break
        del optimizer
    print(f"results: {csv_path}")


if __name__ == "__main__":
    main()

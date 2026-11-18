#!/usr/bin/env python
"""Merge a checkpoint's LoRA adapters into the base LLM and save it as a Hugging Face folder.

    python scripts/merge_lora.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --out runs/<run>/merged

The folder holds the language model only (bf16 safetensors, config, tokenizer): what SGLang
serves and what llm-compressor quantizes. The encoder and projector stay in checkpoint.pt;
they turn a time series into input embeddings before the language model sees it.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    model = build_model(cfg["model"], default_device())
    model.load_from_file(args.checkpoint)
    llm = model.llm.merge_and_unload() if hasattr(model.llm, "merge_and_unload") else model.llm
    llm = llm.to(torch.bfloat16)
    llm.config.use_cache = True  # training switched it off for gradient checkpointing

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(out, safe_serialization=True)
    model.tokenizer.save_pretrained(out)
    write_json(out / "merge_info.json", {
        "base": cfg["model"]["llm_id"],
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": sha256(Path(args.checkpoint)),
        "dtype": "bfloat16",
        "env": env_info(),
    })
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Answer the clean test split and score each stage.

    python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --per-stage 300

Closed questions (stages 2-3): accuracy and macro-F1. Open questions (stages 1, 4): BLEU-4 and
ROUGE-L. Writes predictions.jsonl and metrics.json next to the checkpoint (or under --out).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import STAGES, EngineMTQADataset, read_split_pairs
from efficient_tslm.eval import closed_metrics, open_metrics
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="omit to score the untrained model")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--per-stage", type=int, default=300, help="0 = the whole clean test set")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--open-max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    data = cfg["data"]
    out = Path(args.out or (Path(args.checkpoint).parent if args.checkpoint else "runs/eval"))
    device = default_device()

    model = build_model(cfg["model"], device)
    if args.checkpoint:
        model.load_from_file(args.checkpoint)
    model.set_gradient_checkpointing(False)
    model.eval()

    split = json.loads(Path(data["split"]).read_text())
    pairs = read_split_pairs(data["root"], split, "test")
    pairs = [p for p in pairs if p.answer.strip()]  # some released answers are empty
    by_stage = defaultdict(list)
    for p in pairs:
        by_stage[p.stage].append(p)
    rng = random.Random(0)
    chosen = []
    for stage in sorted(by_stage):
        group = by_stage[stage]
        chosen += group if not args.per_stage or len(group) <= args.per_stage else rng.sample(group, args.per_stage)

    use_signal = bool(data.get("use_signal", True))
    ds = EngineMTQADataset(
        chosen, Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal, denoise=data.get("denoise"), eos_token="",
    )
    records = []
    for attribute in ("close", "open"):
        idx = [i for i, p in enumerate(chosen) if p.attribute == attribute]
        max_new = 8 if attribute == "close" else args.open_max_new_tokens
        for start in range(0, len(idx), args.batch_size):
            batch = [ds[i] for i in idx[start : start + args.batch_size]]
            with torch.inference_mode():
                preds = model.generate_left_padded(batch, max_new_tokens=max_new)
            for s, pred in zip(batch, preds):
                records.append({"row": s["row"], "stage": s["stage"], "attribute": s["attribute"],
                                "reference": s["reference"], "prediction": pred.strip()})
            print(f"{attribute}: {min(start + args.batch_size, len(idx))}/{len(idx)}", flush=True)

    metrics = {}
    for stage in sorted({r["stage"] for r in records}):
        rs = [r for r in records if r["stage"] == stage]
        preds, refs = [r["prediction"] for r in rs], [r["reference"] for r in rs]
        fn = closed_metrics if rs[0]["attribute"] == "close" else open_metrics
        metrics[f"stage{stage}_{STAGES.get(stage, '')}"] = fn(preds, refs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    write_json(out / "metrics.json", {"metrics": metrics, "checkpoint": args.checkpoint,
                                      "per_stage": args.per_stage, "env": env_info()})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

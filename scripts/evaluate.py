#!/usr/bin/env python
"""Answer the clean test split and score each stage.

    python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --per-stage 300

Closed questions (stages 2-3): accuracy and macro-F1. Open questions (stages 1, 4): BLEU-4 and
ROUGE-L. Writes predictions.jsonl and metrics.json next to the checkpoint (or under --out).
Each prediction line also carries its own score (``correct`` or ``rougeL``), so two runs can be
compared question by question (scripts/compare_runs.py).

Closed and open questions can be sampled separately, e.g. every closed question and 1,000 open
ones per stage: ``--closed-per-stage 0 --open-per-stage 1000``.

``--signal-from`` tests whether the answers depend on the signal: ``other`` gives each question
the signal of a different engine record of the same stage (series and the per-channel mean/std
text), ``other_series`` swaps the series only and keeps the question's own mean/std text. The
predictions keep the question's ids, so they pair with a normal run (use ``--out``).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from rouge_score import rouge_scorer

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import STAGES, EngineMTQADataset, read_split_pairs
from efficient_tslm.eval import closed_metrics, open_metrics
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json


def donor_indices(chosen: list, seed: int = 0) -> list[int]:
    """For each question, the index of a question of the same stage from a different jsonl line."""
    rng = random.Random(seed)
    donors = list(range(len(chosen)))
    first_by_stage: dict[int, dict[int, int]] = defaultdict(dict)
    for i, p in enumerate(chosen):
        first_by_stage[p.stage].setdefault(p.row, i)
    for stage, first in first_by_stage.items():
        rows = list(first)
        rng.shuffle(rows)
        following = {row: rows[(k + 1) % len(rows)] for k, row in enumerate(rows)}
        for i, p in enumerate(chosen):
            if p.stage == stage:
                donors[i] = first[following[p.row]]
    return donors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="omit to score the untrained model")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--per-stage", type=int, default=300, help="0 = the whole clean test set")
    ap.add_argument("--closed-per-stage", type=int, default=None, help="overrides --per-stage for stages 2-3")
    ap.add_argument("--open-per-stage", type=int, default=None, help="overrides --per-stage for stages 1 and 4")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--closed-batch-size", type=int, default=None, help="default: --batch-size")
    ap.add_argument("--open-max-new-tokens", type=int, default=96)
    ap.add_argument("--signal-from", choices=["own", "other", "other_series"], default="own")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    per_stage = {
        "close": args.per_stage if args.closed_per_stage is None else args.closed_per_stage,
        "open": args.per_stage if args.open_per_stage is None else args.open_per_stage,
    }
    batch_size = {"close": args.closed_batch_size or args.batch_size, "open": args.batch_size}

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
        n = per_stage["close" if group[0].attribute == "close" else "open"]
        chosen += group if not n or len(group) <= n else rng.sample(group, n)

    use_signal = bool(data.get("use_signal", True))
    ds = EngineMTQADataset(
        chosen, Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal, denoise=data.get("denoise"), eos_token="",
    )
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    donors = donor_indices(chosen) if args.signal_from != "own" and use_signal else None

    def sample_at(i: int) -> dict:
        sample = ds[i]
        if donors is not None:
            donor = ds[donors[i]]
            sample["time_series"] = donor["time_series"]
            if args.signal_from == "other":
                sample["time_series_text"] = donor["time_series_text"]
        return sample

    records = []
    for attribute in ("close", "open"):
        idx = [i for i, p in enumerate(chosen) if p.attribute == attribute]
        max_new = 8 if attribute == "close" else args.open_max_new_tokens
        size = batch_size[attribute]
        for start in range(0, len(idx), size):
            batch = [sample_at(i) for i in idx[start : start + size]]
            with torch.inference_mode():
                preds = model.generate_left_padded(batch, max_new_tokens=max_new)
            for s, pred in zip(batch, preds):
                pred = pred.strip()
                record = {"row": s["row"], "stage": s["stage"], "attribute": s["attribute"],
                          "reference": s["reference"], "prediction": pred}
                if attribute == "close":
                    record["correct"] = parse_options(pred) == parse_options(s["reference"])
                else:
                    record["rougeL"] = scorer.score(s["reference"], pred)["rougeL"].fmeasure
                records.append(record)
            print(f"{attribute}: {min(start + size, len(idx))}/{len(idx)}", flush=True)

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
                                      "per_stage": per_stage, "signal_from": args.signal_from,
                                      "env": env_info()})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Answer the clean test split and score each stage.

    python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --per-stage 300

Closed questions (stages 2-3): accuracy and macro-F1. Open questions (stages 1, 4): BLEU-4 and
ROUGE-L. Writes predictions.jsonl and metrics.json next to the checkpoint (or under --out).
Each prediction line also carries its own score (``correct`` or ``rougeL``), so two runs can be
compared question by question (scripts/compare_runs.py). ``index`` is the question's position in
the evaluation order and identifies it across runs; ``ids`` are the windows it reads.

Closed and open questions can be sampled separately, e.g. every closed question and 1,000 open
ones per stage: ``--closed-per-stage 0 --open-per-stage 1000``.

``--signal-from`` tests whether the answers depend on the signal: ``other`` gives each question
the signal of a different engine record of the same stage (series and the per-channel mean/std
text), ``other_series`` swaps the series only and keeps the question's own mean/std text, and
``other_text`` swaps the mean/std text only and keeps the question's own series. The
predictions keep the question's ids, so they pair with a normal run (use ``--out``).

``--token-bits N`` quantizes what enters the language model to N bits: the time-series tokens
only (``--token-quant series``), or the text embeddings as well with their own scale
(``separate``) or one scale for both (``shared``). If the answers do not depend on the series,
quantizing its tokens costs nothing, whatever the bit width.

A model trained with the channel mask (``sparse:`` in its config, Technique 4) answers under the
mask, one question at a time (``generate_sparse``; ``--batch-size`` then only sets how often
progress is printed). ``--dense-inference`` turns the mask off, so the same weights answer with
dense attention, in batches.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from rouge_score import rouge_scorer

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import STAGES, dataset_from_config, read_split_pairs
from efficient_tslm.eval import closed_metrics, open_metrics
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.eval.select import choose_test_pairs, donor_indices
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json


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
    ap.add_argument("--signal-from", choices=["own", "other", "other_series", "other_text"], default="own")
    ap.add_argument("--token-bits", type=int, default=None, help="quantize the tokens entering the LLM to this many bits")
    ap.add_argument("--token-quant", choices=["series", "separate", "shared"], default="series",
                    help="series: time-series tokens only; separate/shared: text embeddings too, with their own or one scale")
    ap.add_argument("--calibration-samples", type=int, default=64)
    ap.add_argument("--dense-inference", action="store_true",
                    help="a model trained with the channel mask answers with dense attention")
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
    sparse_mask = getattr(model, "sparse_mask", None)
    if sparse_mask and args.dense_inference:
        model.set_sparse_attention(None)
        sparse_mask = None
    print(f"attention: {cfg['model'].get('attn', 'eager')}, mask: {sparse_mask or 'none'}", flush=True)

    def answer(batch: list[dict], max_new: int) -> list[str]:
        if sparse_mask:  # the channel mask is built per question
            return [model.generate_sparse(s, max_new_tokens=max_new) for s in batch]
        return model.generate_left_padded(batch, max_new_tokens=max_new)

    split = json.loads(Path(data["split"]).read_text())
    pairs = read_split_pairs(data["root"], split, "test")
    chosen = choose_test_pairs(pairs, per_stage["close"], per_stage["open"], stages=data.get("stages"))

    use_signal = bool(data.get("use_signal", True))
    ds = dataset_from_config(chosen, data)
    quantization = None
    if args.token_bits is not None and use_signal:
        # ranges from the first questions of this evaluation, fixed for the whole run
        calib = [ds[i] for i in range(min(args.calibration_samples, len(ds)))]
        series_range = model.series_token_range([calib[i : i + 16] for i in range(0, len(calib), 16)])
        quantization = model.set_token_quantization(args.token_bits, args.token_quant, series_range)
        print(f"token quantization: {quantization}", flush=True)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    donors = donor_indices(chosen) if args.signal_from != "own" and use_signal else None

    def sample_at(i: int) -> dict:
        sample = ds[i]
        if donors is not None:
            donor = ds[donors[i]]
            if args.signal_from != "other_text":
                sample["time_series"] = donor["time_series"]
            if args.signal_from in ("other", "other_text"):
                sample["time_series_text"] = donor["time_series_text"]
        return sample

    records = []
    for attribute in ("close", "open"):
        idx = [i for i, p in enumerate(chosen) if p.attribute == attribute]
        max_new = 8 if attribute == "close" else args.open_max_new_tokens
        size = batch_size[attribute]
        for start in range(0, len(idx), size):
            ids = idx[start : start + size]
            batch = [sample_at(i) for i in ids]
            with torch.inference_mode():
                preds = answer(batch, max_new)
            for i, s, pred in zip(ids, batch, preds):
                pred = pred.strip()
                record = {"index": i, "ids": list(chosen[i].ids), "row": s["row"], "stage": s["stage"], "attribute": s["attribute"],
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
                                      "per_stage": per_stage, "stages": data.get("stages"), "signal_from": args.signal_from, "token_quantization": quantization,
                                      "attention": {"attn": cfg["model"].get("attn", "eager"), "sparse_mask": sparse_mask,
                                                    "dense_inference": args.dense_inference,
                                                    "history_steps_per_cycle": data.get("history_steps_per_cycle")},
                                      "env": env_info()})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Score a model on the computed questions: its own series, a swapped series, one channel changed.

    python scripts/evaluate_computed.py --config configs/train/sp_computed_qa.yaml \\
        --checkpoint runs/<run>/checkpoint.pt [--question-only runs/<control>/computed_eval/metrics.json]

Writes predictions.jsonl and metrics.json (per-type accuracy, how often the answer follows the
new series, and the verdict by configs/eval/computed_rules.yaml) next to the checkpoint.
``--attention`` adds the attention checks of eval/attention.py.

Technique 3, accuracy only (the rounding is simulated, weights stay in their dtype):
``--weight-bits`` merges the LoRA adapters and rounds the language model's decoder weights, with
one scale per output row or per ``--weight-group-size`` inputs; ``--token-bits`` quantizes the
tokens entering the language model as in scripts/evaluate.py, with ranges from the first
``--calibration-samples`` test questions.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import dataset_from_config
from efficient_tslm.eval.attention import (
    accuracy,
    attention_report,
    attention_shares,
    masked_predictions,
)
from efficient_tslm.eval.computed import (
    CONDITIONS,
    condition_samples,
    load_rules,
    run_conditions,
    summarize,
    verdict,
)
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, seed_everything, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None, help="score a random subset of this many test questions")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--question-only", default=None, help="metrics.json of the question-only control, for rule R1")
    masks = ap.add_mutually_exclusive_group()
    masks.add_argument("--attention", action="store_true",
                    help="also run the attention checks (A1, A2, sink, layers) against the model before training")
    masks.add_argument("--asked-mask", action="store_true",
                       help="score the cookbook unmasked and asked-channel-masked first-token answers")
    ap.add_argument("--initial", default=None,
                    help="the model as training started (default: checkpoint_init.pt next to the checkpoint; "
                         "without one the model is rebuilt with the training seed)")
    ap.add_argument("--weight-bits", type=int, default=None,
                    help="merge LoRA and round the language model's decoder weights to this many bits")
    ap.add_argument("--weight-group-size", type=int, default=None, help="inputs per weight scale (default: a whole row)")
    ap.add_argument("--token-bits", type=int, default=None, help="quantize the tokens entering the LLM to this many bits")
    ap.add_argument("--token-quant", choices=["series", "separate", "shared"], default="series",
                    help="as in scripts/evaluate.py: time-series tokens only, or text embeddings too")
    ap.add_argument("--calibration-samples", type=int, default=64, help="test questions that set the token ranges")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if (args.attention or args.asked_mask) and cfg["model"].get("sparse"):
        # the attention checks run every layer with dense (eager) attention and their own masks, so
        # on a model trained with the channel mask they would measure a different model
        ap.error("Attention mask diagnostics require a dense model")
    dataset = dataset_from_config([], cfg["data"])
    indices = list(range(len(dataset)))
    if args.limit and args.limit < len(indices):
        indices = sorted(random.Random(0).sample(indices, args.limit))
    jobs, initial = [], None
    if args.attention and dataset.use_signal:
        # the model as built, before any training; measured first and freed, one model in memory at a time
        jobs = condition_samples(dataset, indices, "own")
        seed_everything(int(cfg["train"].get("seed", 0)))   # as scripts/train.py, if there is no initial checkpoint
        model = build_model(cfg["model"], default_device())
        initial_path = Path(args.initial) if args.initial else Path(args.checkpoint).parent / "checkpoint_init.pt"
        if initial_path.exists():
            model.load_from_file(str(initial_path))
            print(f"untrained model: {initial_path}", flush=True)
        model.set_gradient_checkpointing(False)
        model.eval()
        initial = attention_shares(model, jobs, dataset.questions, args.batch_size)
        del model
    model = build_model(cfg["model"], default_device())
    model.load_from_file(args.checkpoint)
    model.set_gradient_checkpointing(False)
    model.eval()
    quantization = {}
    if args.weight_bits is not None:
        quantization["weights"] = model.quantize_llm_weights(args.weight_bits, args.weight_group_size)
    if args.token_bits is not None and dataset.use_signal:
        # ranges from the first test questions, fixed for the whole run (as scripts/evaluate.py)
        calib = [dataset.sample(i) for i in indices[: args.calibration_samples]]
        with torch.no_grad():
            series_range = model.series_token_range([calib[i : i + 16] for i in range(0, len(calib), 16)])
        quantization["tokens"] = model.set_token_quantization(args.token_bits, args.token_quant, series_range)
    if quantization:
        print(f"quantization: {quantization}", flush=True)
    records = run_conditions(model, dataset, args.conditions, args.batch_size, args.limit, log=lambda m: print(m, flush=True))
    summary = summarize(records)
    control = json.loads(Path(args.question_only).read_text())["summary"] if args.question_only else None
    attention = None
    if initial is not None:
        attention = attention_report(model, initial, jobs, dataset.questions, load_rules(), args.batch_size, log=lambda m: print(m, flush=True))
    rows = attention.pop("per_question") if attention else []
    asked_mask = None
    if args.asked_mask:
        jobs = condition_samples(dataset, indices, "own")
        print(f"asked-channel masking on {len(jobs)} questions", flush=True)
        unmasked = masked_predictions(model, jobs, dataset.questions, batch_size=args.batch_size)
        masked = masked_predictions(model, jobs, dataset.questions, "asked_series", batch_size=args.batch_size)
        asked_mask = {"unmasked": accuracy(unmasked), "asked_series_masked": accuracy(masked)}
        rows = [{"index": a["index"], "type": a["type"], "correct": a["prediction"] == a["reference"],
                 "correct_asked_series_masked": b["prediction"] == b["reference"]}
                for a, b in zip(unmasked, masked, strict=True)]
    result = {"summary": summary, "rules": verdict(summary, control, attention), "attention": attention,
              "checkpoint": args.checkpoint, "use_signal": dataset.use_signal, "quantization": quantization or None,
              "env": env_info()}
    if asked_mask is not None:
        result["asked_mask"] = asked_mask
    out = Path(args.out or Path(args.checkpoint).parent / "computed_eval")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    if rows:
        with (out / "attention_rows.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    write_json(out / "metrics.json", result)
    print(json.dumps({"summary": summary, "rules": result["rules"]}, indent=1))


if __name__ == "__main__":
    main()

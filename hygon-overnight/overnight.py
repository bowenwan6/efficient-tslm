"""Paired inference experiments on a fixed Fix 1 checkpoint."""
import argparse
import copy
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.computed import answer, load_computed, window_features
from efficient_tslm.data.enginemt import dataset_from_config, read_split_pairs
from efficient_tslm.eval.computed import run_conditions, summarize
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.models import build_model


JOBS = ("sdpa", "tiling", "merge", "batch", "sparse", "quality", "ts", "combined")
PAIRS = {
    "sdpa": ("dense", "eager"),
    "tiling": ("dense", "tiles128"),
    "merge": ("dense", "merged"),
    "batch": ("dense",),
    "sparse": ("dense", "sparse"),
    "quality": ("dense", "eager", "tiles128", "merged"),
    "ts": ("dense", "merged"),
    "combined": ("eager", "merged"),
}
OVERRIDES = {
    "eager": {"attn": "eager"},
    "tiles128": {"tiled_mlp_chunk": 128},
    "sparse": {"attn": "flex_channel", "sparse": {"mask": "channel", "block": 128, "pad_multiple": 128}},
}


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def make_model(cfg, checkpoint, variant):
    settings = dict(cfg, attn="sdpa", tiled_mlp_chunk=None, liger=False,
                    gradient_checkpointing=False, encoder_checkpointing=False)
    settings.update(OVERRIDES.get(variant, {}))
    model = build_model(settings, "cuda")
    model.load_from_file(checkpoint)
    model.eval()
    if variant == "merged":
        if not hasattr(model.llm, "merge_and_unload"):
            raise ValueError("This checkpoint has no mergeable LoRA adapter.")
        model.llm = model.llm.merge_and_unload(safe_merge=True)
        model.llm.eval()
    model.llm.config.use_cache = True
    return model


def predict(model, samples, max_tokens):
    if model.sparse_mask:
        return [model.generate_sparse(sample, max_new_tokens=max_tokens) for sample in samples]
    return model.generate_left_padded(samples, max_new_tokens=max_tokens)


def measure(model, samples, batch_size, repeats, output):
    # Preloads raw samples. Measured calls still include encoder, projector and generation.
    groups = [samples[i:i + batch_size] for i in range(0, len(samples) - batch_size + 1, batch_size)]
    if not groups:
        raise ValueError("Too few timing samples for this batch size.")
    rows = []
    for max_tokens in (1, 4):
        for batch in groups[:3]:
            predict(model, batch, max_tokens)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        for repeat in range(repeats):
            for batch in groups:
                start = time.perf_counter()
                predict(model, batch, max_tokens)
                torch.cuda.synchronize()
                rows.append({"batch": batch_size, "max_new_tokens": max_tokens,
                             "repeat": repeat, "ms": (time.perf_counter() - start) * 1000})
        timings = [row["ms"] for row in rows if row["max_new_tokens"] == max_tokens]
        record = {"batch": batch_size, "max_new_tokens": max_tokens,
                  "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
                  "requests_per_s": len(timings) * batch_size * 1000 / sum(timings),
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30}
        print(json.dumps(record), flush=True)
        dump(output / f"batch{batch_size}-max{max_tokens}.json", record)
        dump(output / f"batch{batch_size}-raw.json", rows)


def draw_indices(dataset, count):
    return sorted(random.Random(0).sample(range(len(dataset)), min(len(dataset), count)))


def history_samples(data, count, steps):
    split = json.loads(Path("/inputs/split.json").read_text())
    histories = [pair for pair in read_split_pairs(data["root"], split, "test")
                 if len(pair.ids) > 1]
    dataset = dataset_from_config(histories, dict(data, task="qa", stats_text=False,
                                                 history_steps_per_cycle=steps))
    return [dataset[i] for i in draw_indices(dataset, count)]


def accuracy_gate(reference, candidate):
    own = lambda records: {r["index"]: r for r in records if r["condition"] == "own"}
    a, b = own(reference), own(candidate)
    if a.keys() != b.keys() or any(a[i]["reference"] != b[i]["reference"] for i in a):
        raise ValueError("Quality arms do not share the same own questions and labels.")
    delta = np.array([int(a[i]["prediction"] == a[i]["reference"]) -
                      int(b[i]["prediction"] == b[i]["reference"]) for i in a])
    rng = np.random.default_rng(0)
    intervals = [float(delta[rng.integers(len(delta), size=len(delta))].mean()) for _ in range(10000)]
    low, high = np.quantile(intervals, [.025, .975]).tolist()
    margin = .03
    return {"loss": float(delta.mean()), "low": low, "high": high, "margin": margin,
            "verdict": "no loss" if high <= margin else "loss" if low > margin else "unclear"}


def diagnostics(model, dataset, indices, output):
    rows = []
    for position, index in enumerate(indices, start=1):
        q, sample = dataset.questions[index], dataset.sample(index)
        series = sample["time_series"]
        asked = q["channels"]
        other = sorted(set(range(series.shape[0])) - set(asked))
        random_channels = random.Random(index).sample(other, len(asked))
        target, random_mask = series.clone(), series.clone()
        target[asked], random_mask[random_channels] = 0, 0
        variants = [("own", series, sample["reference"]),
                    ("target_zero", target, sample["reference"]),
                    ("random_zero", random_mask, sample["reference"])]
        if q["type"] == "change":
            reversed_series = series.flip(-1)
            label = answer(q, window_features(reversed_series.T.numpy()), dataset.bank)
            if label and label != sample["reference"]:
                variants.append(("reverse_changed", reversed_series, label))
        predictions = predict(model, [dict(sample, time_series=x) for _, x, _ in variants], 4)
        for (name, _, label), prediction in zip(variants, predictions):
            rows.append({"index": index, "condition": name, "reference": label,
                         "prediction": "".join(sorted(parse_options(prediction)))})
        if position % 100 == 0:
            print(f"TS controls {position}/{len(indices)}", flush=True)
    dump(output / "ts-predictions.json", rows)
    stats = {}
    for condition in ("own", "target_zero", "random_zero", "reverse_changed"):
        group = [r for r in rows if r["condition"] == condition]
        stats[condition] = {"n": len(group), "correct_rate": (
            sum(r["prediction"] == r["reference"] for r in group) / len(group) if group else None)}
    dump(output / "ts-summary.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, choices=JOBS)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timed", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.cuda.init()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("Expected exactly one HIP device.")
    cfg = load_config(args.config)
    cfg = cfg.get("config", cfg)
    if not cfg["model"].get("level_bypass"):
        raise ValueError("Expected the trained Fix 1 level-bypass config.")
    cfg["data"].update(root="/inputs/data", questions="/inputs/questions.json", use_signal=True)
    cfg["model"]["llm_id"] = "/inputs/model"
    dataset = load_computed(cfg["data"], "test")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = "/inputs/checkpoint.pt"
    print(f"{args.job}: {torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    dump(args.output / "provenance.json", {
        "job": args.job, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip,
        "config": cfg, "arms": PAIRS[args.job], "smoke": args.smoke,
    })
    timed, repeats = (8, 1) if args.smoke else (args.timed, args.repeats)
    indices = draw_indices(dataset, timed)
    short = [dataset.sample(i) for i in indices]
    records_by_variant = {}
    long_inputs = {}
    if args.job in ("batch", "sparse", "combined"):
        for steps in (180, 600):
            count = 8 if args.smoke else min(timed, 64)
            long_inputs[steps] = history_samples(cfg["data"], count, steps)
    for variant in PAIRS[args.job]:
        path = args.output / variant
        path.mkdir()
        print(f"Loading {variant}", flush=True)
        model = make_model(copy.deepcopy(cfg["model"]), checkpoint, variant)
        batches = (1, 4, 8) if args.job == "batch" else (1,)
        for size in batches:
            measure(model, short, size, repeats, path)
        for steps, samples in long_inputs.items():
            long_path = path / f"history-{steps}"
            long_path.mkdir()
            for size in batches:
                measure(model, samples, size, repeats, long_path)
        if args.job in ("quality", "sparse", "combined"):
            if not args.smoke and variant == "sparse":
                print("Sparse quality is an inference-only screening of the dense checkpoint.", flush=True)
            records = run_conditions(model, dataset, ("own", "far", "swap"),
                                     batch_size=8, limit=8 if args.smoke else None,
                                     log=lambda m: print(f"{variant} {m}", flush=True))
            dump(path / "predictions.json", records)
            dump(path / "quality.json", summarize(records))
            records_by_variant[variant] = records
        if args.job == "ts":
            diagnostics(model, dataset, draw_indices(dataset, 8 if args.smoke else 1024), path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if not args.smoke and records_by_variant:
        reference, *variants = records_by_variant
        dump(args.output / "accuracy-gates.json", {"reference": reference, "comparisons": {
            variant: accuracy_gate(records_by_variant[reference], records_by_variant[variant])
            for variant in variants
        }})
    print(f"Completed {args.job}", flush=True)


if __name__ == "__main__":
    main()

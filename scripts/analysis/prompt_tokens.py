#!/usr/bin/env python
"""How long is a prompt, and how much of it is text? Tokenizer only, no model.

    python scripts/analysis/prompt_tokens.py --llm unsloth/Llama-3.2-1B [--remote] [--samples 200]

Counts, for test questions of each stage, the text tokens of the prompt with and without the
per-channel statistics text, and the time-series tokens at the given samples per token. The
released model tokenizes every prompt piece separately, each with its own BOS, and that is what
is counted here.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from efficient_tslm.data.enginemt import (
    NUM_CHANNELS,
    WINDOW_STEPS,
    EngineMTQADataset,
    WindowReader,
    read_split_pairs,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--split", default="data/splits/clean_v1.json")
    ap.add_argument("--samples", type=int, default=200, help="questions per stage")
    ap.add_argument("--patch-sizes", type=int, nargs="+", default=[60, 4])
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.llm)
    pairs = read_split_pairs(args.root, json.loads(Path(args.split).read_text()), "test")
    rng = random.Random(0)
    report = {"llm": args.llm, "series_tokens": {str(p): NUM_CHANNELS * WINDOW_STEPS // p for p in args.patch_sizes}, "stages": {}}
    for stage in sorted({p.stage for p in pairs}):
        chosen = rng.sample([p for p in pairs if p.stage == stage], args.samples)
        entry = {}
        for name, stats_text in (("with_statistics_text", True), ("without_statistics_text", False)):
            ds = EngineMTQADataset(chosen, "unused", stats_text=stats_text, normalize="none")
            if args.remote:
                from efficient_tslm.data.remote import RemoteWindowReader

                ds.reader = RemoteWindowReader()
            else:
                ds.reader = WindowReader(Path(args.root) / "time_series_data.h5")
            counts = []
            for i in range(len(ds)):
                sample = ds[i]
                pieces = [sample["pre_prompt"], *sample["time_series_text"], sample["post_prompt"]]
                counts.append(sum(len(ids) for ids in tok(pieces)["input_ids"]))
            entry[name] = {"median": statistics.median(counts), "max": max(counts)}
        entry["text_tokens_saved"] = entry["with_statistics_text"]["median"] - entry["without_statistics_text"]["median"]
        report["stages"][str(stage)] = entry
        print(f"stage {stage}: text tokens {entry['with_statistics_text']['median']:.0f} with statistics, "
              f"{entry['without_statistics_text']['median']:.0f} without", flush=True)
    for p, n in report["series_tokens"].items():
        print(f"{p} samples per token: {n} time-series tokens per input")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

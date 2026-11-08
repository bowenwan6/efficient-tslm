#!/usr/bin/env python
"""Build a clean EngineMT-QA split (no window in both train and test) and print its stats.

Only the two QA files are needed, not the HDF5 signals.

    python scripts/make_clean_split.py --data data/raw/enginemt                      # default
    python scripts/make_clean_split.py --strategy filter_test --out data/splits/filtered_v1.json

Line indices refer to the pooled list: train_qa.jsonl lines first, then test_qa.jsonl lines.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from efficient_tslm.data.enginemt import REVISION, read_pairs, read_rows
from efficient_tslm.data.splits import (
    clean_test_rows,
    component_split,
    overlapping_windows,
    stage_counts,
    verbatim_duplicates,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/raw/enginemt")
    ap.add_argument("--out", default="data/splits/clean_v1.json")
    ap.add_argument("--strategy", choices=["components", "filter_test"], default="components")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    train_rows, test_rows = read_rows(data / "train_qa.jsonl"), read_rows(data / "test_qa.jsonl")
    train_pairs, test_pairs = read_pairs(data / "train_qa.jsonl"), read_pairs(data / "test_qa.jsonl")
    n_train = len(train_rows)
    rows = train_rows + test_rows
    # pooled pairs: test lines are numbered after the training lines
    pairs = train_pairs + [replace(p, row=p.row + n_train) for p in test_pairs]

    if args.strategy == "components":
        per_row = Counter(p.row for p in pairs)
        train_idx, test_idx = component_split(rows, [per_row[i] for i in range(len(rows))], args.test_frac, args.seed)
    else:
        kept, _ = clean_test_rows(train_rows, test_rows)
        train_idx, test_idx = list(range(n_train)), [n_train + i for i in kept]

    train_set, test_set = set(train_idx), set(test_idx)
    stats = {
        "released_train_pairs": len(train_pairs),
        "released_test_pairs": len(test_pairs),
        "released_test_verbatim_duplicates": verbatim_duplicates(train_pairs, test_pairs),
        "released_test_windows_also_in_train": overlapping_windows(train_rows, test_rows),
        "windows_used": len({w for ids in rows for w in ids}),
        "train_pairs": sum(p.row in train_set for p in pairs),
        "train_pairs_by_stage": stage_counts([p for p in pairs if p.row in train_set]),
        "test_pairs": sum(p.row in test_set for p in pairs),
        "test_pairs_by_stage": stage_counts([p for p in pairs if p.row in test_set]),
        "test_windows_also_in_train": overlapping_windows([rows[i] for i in train_idx], [rows[i] for i in test_idx]),
    }
    assert stats["test_windows_also_in_train"] == 0
    header = {
        "name": Path(args.out).stem,
        "dataset_revision": REVISION,
        "strategy": args.strategy,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "indexing": "pooled lines: train_qa.jsonl first, then test_qa.jsonl",
        "num_train_lines": n_train,
        "stats": stats,
    }
    # readable header, one line per index list
    text = json.dumps(header, indent=2)[:-2]
    text += f',\n  "train_rows": {json.dumps(train_idx)},\n  "test_rows": {json.dumps(test_idx)}\n}}\n'
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Write the questions whose answers are computed from the series (data/computed.py).

    python scripts/make_computed_questions.py --out data/computed/computed_v1.json

Uses the single-window inputs of the split's train and test sides. Range edges, channel groups and
the sets of channels that are asked about come from the training windows only; each side's answers
are balanced on its own. The report at
the end checks the two properties the questions are for: the answers are balanced, and a classifier
that sees only the question stays near chance on the test side.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from efficient_tslm.data.computed import (
    CHANCE,
    TYPES,
    UNIT_FLAG_CHANNEL,
    add_shifts,
    build_bank,
    engine_blocks,
    is_padded,
    make_questions,
    question_only_features,
    split_blocks,
    window_features,
)
from efficient_tslm.data.enginemt import NUM_CHANNELS, WindowReader, read_split_pairs
from efficient_tslm.utils import write_json


def question_only_accuracy(train: list[dict], test: list[dict]) -> dict[str, float]:
    """Best test accuracy, per type, of two classifiers trained on the question alone."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    out = {}
    for kind in TYPES:
        tr, te = [q for q in train if q["type"] == kind], [q for q in test if q["type"] == kind]
        xtr, xte = question_only_features(tr), question_only_features(te)
        ytr, yte = np.array([q["answer"] for q in tr]), np.array([q["answer"] for q in te])
        scores = [float((m.fit(xtr, ytr).predict(xte) == yte).mean())
                  for m in (LogisticRegression(max_iter=2000), HistGradientBoostingClassifier(max_iter=200, random_state=0))]
        out[kind] = round(max(scores), 4)
    return out


def context_only_accuracy(questions: list[dict], features: dict) -> dict[str, float]:
    """How often a ``level`` answer can be guessed from the other channels alone: a classifier that
    sees which channel is asked and every other channel's window mean, trained on four fifths of
    the windows and scored on the rest, separately for questions with and without a shift."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    qs = [q for q in questions if q["type"] == "level"]
    x = np.zeros((len(qs), 2 * NUM_CHANNELS), dtype=np.float32)
    for i, q in enumerate(qs):
        c = q["channels"][0]
        x[i, :NUM_CHANNELS] = features[q["window"]]["mean"]
        x[i, c] = 0.0
        x[i, NUM_CHANNELS + c] = 1.0
    y = np.array([q["answer"] for q in qs])
    windows = sorted({q["window"] for q in qs})
    held = set(np.random.default_rng(0).permutation(windows)[: len(windows) // 5].tolist())
    test = np.array([q["window"] in held for q in qs])
    shifted = np.array(["shift" in q for q in qs])
    predicted = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x[~test], y[~test]).predict(x[test])
    right = predicted == y[test]
    out = {"unshifted": round(float(right[~shifted[test]].mean()), 4)}
    if shifted.any():
        out["shifted"] = round(float(right[shifted[test]].mean()), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--split", default="data/splits/clean_v1.json")
    ap.add_argument("--out", type=Path, default=Path("data/computed/computed_v1.json"))
    ap.add_argument("--train-per-window", type=int, nargs=3, default=[3, 3, 2], metavar=("LEVEL", "HIGHEST", "CHANGE"))
    ap.add_argument("--split-by", choices=("clean_split", "engine_blocks"), default="clean_split",
                    help="clean_split: the sides of --split (single windows fall on either side at random); "
                         "engine_blocks: whole runs of rows from the same engines go to one side")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--shift-share", type=float, default=0.0,
                    help="share of the level and highest training questions that get one channel shifted")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    split = json.loads(Path(args.split).read_text())
    reader = WindowReader(Path(args.root) / "time_series_data.h5")
    sides = {side: sorted({p.ids[0] for p in read_split_pairs(args.root, split, side) if len(p.ids) == 1}) for side in ("train", "test")}
    blocks_report = None
    if args.split_by == "engine_blocks":
        # the clean split puts single windows on either side at random; regroup them by engine
        flags, padded = {}, 0
        for i in sides["train"] + sides["test"]:
            window = reader.read((i,))
            if is_padded(window):
                padded += 1
                continue
            flags[i] = window[0, UNIT_FLAG_CHANNEL]
        blocks = engine_blocks(flags)
        sides["train"], sides["test"] = split_blocks(blocks, args.test_frac, args.seed)
        test = set(sides["test"])
        blocks_report = {"blocks": len(blocks), "test_blocks": sum(b[0] in test for b in blocks),
                         "zero_padded_windows_left_out": padded,
                         "ranges": [[b[0], b[-1], len(b), "test" if b[0] in test else "train"] for b in blocks]}
    features = {side: {i: window_features(reader.read((i,))) for i in ids} for side, ids in sides.items()}
    bank = build_bank(features["train"])
    train = make_questions(features["train"], bank, dict(zip(TYPES, args.train_per_window)), args.seed)
    if args.shift_share:
        train = add_shifts(train, features["train"], bank, args.shift_share, args.seed + 2)
    test = make_questions(features["test"], bank, dict.fromkeys(TYPES, 1), args.seed + 1)

    report = {"windows": {s: len(f) for s, f in features.items()}, "channel_groups": [[c + 1 for c in g] for g in bank["groups"]],
              "change_channels": [c + 1 for c in bank["change_channels"]], "highest_sets": len(bank["highest_sets"])}
    for side, qs in (("train", train), ("test", test)):
        report[side] = {k: {"questions": sum(q["type"] == k for q in qs),
                            "answers": dict(sorted(Counter(q["answer"] for q in qs if q["type"] == k).items()))} for k in TYPES}
    report["split_by"] = args.split_by
    if blocks_report:
        report["engine_blocks"] = blocks_report
    report["train_shifted"] = {k: sum(q["type"] == k and "shift" in q for q in train) for k in TYPES}
    report["question_only_test_accuracy"] = question_only_accuracy(train, test)
    report["level_from_other_channels_only"] = context_only_accuracy(train, features["train"])
    report["chance"] = {k: round(v, 4) for k, v in CHANCE.items()}
    print(json.dumps(report, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"bank": bank, "train": train, "test": test, "report": report,
                          "split": split["name"] if args.split_by == "clean_split" else f"engine_blocks from {split['name']}",
                          "windows": sides, "seed": args.seed, "shift_share": args.shift_share})
    print(f"wrote {args.out}: {len(train)} training and {len(test)} test questions")


if __name__ == "__main__":
    main()

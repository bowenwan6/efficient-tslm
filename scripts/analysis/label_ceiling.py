#!/usr/bin/env python
"""What decides the labels: the statistics the prompt states, or the waveform?

    python scripts/analysis/label_ceiling.py [--remote] --out results/<date>/analysis/label_ceiling.json

Gradient-boosted classifiers are trained on the clean split's train side and scored on its test
side, per question type, on different views of the same input:

Stage 2 (one 600-step window):
  statistics   per-channel mean and std, four decimals: exactly the numbers in the prompt text
  waveform     the series z-scored per window, averaged in blocks of 10 steps (60 values per channel)
  both         statistics + waveform
  raw          the stored series in blocks of 10 steps (level and shape together)
  length       the number of steps before trailing zero padding

Stage 3 (ten windows, the first 60 steps of each):
  statistics   per-channel mean and std over the 600 concatenated steps (the prompt text)
  trend        per-cycle mean of each channel after z-scoring over the 600 steps: what one token
               per cycle and channel can carry
  trend_raw    the same per-cycle means without the z-scoring

``--holdout`` asks a second question: does what the classifier learns carry over to other parts of
the recording? All inputs of a question type are pooled and scored with five folds, once with
random folds and once with contiguous folds after sorting by window id (neighbouring windows stay
on the same side). A label that is predictable only with random folds is being recognised from
neighbouring windows, not read from the window.

This shows what these views can predict with a simple model. It is not a bound on what a model
could extract from the full series.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from efficient_tslm.data.enginemt import WindowReader, read_split_pairs
from efficient_tslm.eval.paired import question_type
from efficient_tslm.utils import env_info


def fit_score(xtr, ytr, xte, yte) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(xtr, ytr)
    return round(float((clf.predict(xte) == np.asarray(yte)).mean()), 4)


def holdout_scores(x: np.ndarray, y: list[str], first_id: list[int], folds: int = 5, seed: int = 0) -> dict:
    """Mean test accuracy over ``folds`` folds, with random folds and with contiguous folds by window id,
    next to the accuracy of answering each fold with the other folds' most frequent label."""
    y_arr, n = np.asarray(y), len(y)
    order = np.argsort(first_id, kind="stable")
    contiguous = np.empty(n, dtype=int)
    contiguous[order] = np.arange(n) * folds // n
    schemes = {"random": np.random.default_rng(seed).permutation(n) % folds, "contiguous": contiguous}
    out = {}
    for name, fold in schemes.items():
        acc, base = [], []
        for k in range(folds):
            tr, te = fold != k, fold == k
            acc.append(fit_score(x[tr], y_arr[tr], x[te], y_arr[te]))
            base.append(float((y_arr[te] == majority_label(list(y_arr[tr]))).mean()))
        out[name] = round(float(np.mean(acc)), 4)
        out[f"{name}_majority"] = round(float(np.mean(base)), 4)
    return out


def majority_label(answers: list[str]) -> str:
    return Counter(answers).most_common(1)[0][0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--split", default="data/splits/clean_v1.json")
    ap.add_argument("--remote", action="store_true", help="read the windows from the Hub instead of --root")
    ap.add_argument("--holdout", action="store_true", help="also score pooled inputs with random and contiguous folds")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    split = json.loads(Path(args.split).read_text())
    answers = {"train": defaultdict(lambda: defaultdict(list)), "test": defaultdict(lambda: defaultdict(list))}
    for side in ("train", "test"):
        for p in read_split_pairs(args.root, split, side):
            if p.stage in (2, 3) and p.answer.strip():
                answers[side][(p.stage, question_type(p))][p.ids].append(p.answer.strip())

    ids = sorted({i for side in answers.values() for d in side.values() for key in d for i in key})
    if args.remote:
        from efficient_tslm.data.remote import RemoteWindowReader

        windows = RemoteWindowReader().read_many([(i,) for i in ids])
    else:
        reader = WindowReader(Path(args.root) / "time_series_data.h5")
        windows = [reader.read((i,)) for i in ids]
    row = {i: k for k, i in enumerate(ids)}
    mean = np.stack([w.mean(0) for w in windows])
    std = np.stack([w.std(0) for w in windows])
    blocks = np.stack([w.reshape(60, 10, -1).mean(1) for w in windows])        # [W, 60, 33]
    first60 = np.stack([w[:60] for w in windows])                               # [W, 60, 33]
    valid = np.array([int(np.max(np.nonzero(np.abs(w).sum(1) > 0)[0]) + 1) if np.abs(w).sum() > 0 else 0 for w in windows])
    del windows

    z = (blocks - mean[:, None]) / np.where(std[:, None] > 1e-8, std[:, None], 1.0)
    stage2 = {
        "statistics": np.concatenate([np.round(mean, 4), np.round(std, 4)], 1),
        "waveform": z.reshape(len(z), -1),
        "raw": blocks.reshape(len(blocks), -1),
        "length": valid[:, None].astype(np.float32),
    }
    stage2["both"] = np.concatenate([stage2["statistics"], stage2["waveform"]], 1)

    def stage3_features(key: tuple[int, ...]) -> dict:
        x = np.concatenate([first60[row[i]] for i in key])                      # [600, 33]
        m, s = x.mean(0), x.std(0)
        per_cycle = x.reshape(10, 60, -1).mean(1)
        return {"statistics": np.concatenate([np.round(m, 4), np.round(s, 4)]),
                "trend": ((per_cycle - m) / np.where(s > 1e-8, s, 1.0)).ravel(), "trend_raw": per_cycle.ravel()}

    report = {"stage2": {}, "stage3": {}, "windows": len(ids),
              "windows_with_trailing_zeros": round(float((valid < 600).mean()), 4)}
    for (stage, qt), train in sorted(answers["train"].items()):
        test = answers["test"][(stage, qt)]
        conflicts = sum(len(set(v)) > 1 for d in (train, test) for v in d.values()) / (len(train) + len(test))
        ktr, kte = list(train), list(test)
        ytr, yte = [majority_label(train[k]) for k in ktr], [majority_label(test[k]) for k in kte]
        entry = {"train_inputs": len(ktr), "test_inputs": len(kte), "inputs_with_conflicting_answers": round(conflicts, 4),
                 "majority": round(Counter(yte).most_common(1)[0][1] / len(yte), 4)}
        if stage == 2:
            itr, ite = [row[k[0]] for k in ktr], [row[k[0]] for k in kte]
            for name in ("length", "statistics", "waveform", "both", "raw"):
                entry[name] = fit_score(stage2[name][itr], ytr, stage2[name][ite], yte)
        else:
            ftr, fte = [stage3_features(k) for k in ktr], [stage3_features(k) for k in kte]
            for name in ("statistics", "trend", "trend_raw"):
                entry[name] = fit_score(np.stack([f[name] for f in ftr]), ytr, np.stack([f[name] for f in fte]), yte)
        if args.holdout:
            keys, labels = ktr + kte, ytr + yte
            if stage == 2:
                x = stage2["statistics"][[row[k[0]] for k in keys]]
            else:
                x = np.stack([stage3_features(k)["trend_raw"] for k in keys])
            entry["holdout"] = holdout_scores(x, labels, [k[0] for k in keys])
        report[f"stage{stage}"][qt] = entry
        print(f"stage {stage} {qt:22s}", {k: v for k, v in entry.items() if k not in ("train_inputs", "test_inputs")}, flush=True)

    report["env"] = env_info()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Accuracy intervals for the report: across seeds (t interval) and across questions (bootstrap).

Reads only files committed under results/, so it needs no GPU and no checkpoint:

    python scripts/analysis/accuracy_intervals.py --out results/2026-12-17_accuracy_intervals

Two different questions, two different signs:
- seeds.csv: one optimization added to r0. Change = arm minus r0, so positive is better.
  The interval covers the randomness of training.
- questions.csv: one pair of models, one seed. Loss = reference minus model, so positive is worse.
  The interval covers the choice of test questions, not the randomness of training.
"""

import argparse
import csv
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2] / "results"
SEEDS = ROOT / "2026-12-16_hygon_six_hour" / "quality-by-seed.csv"
HYGON = ROOT / "2026-12-16_hygon_six_hour" / "run-results.tar.gz"
FOLLOWUP = ROOT / "2026-12-17_hygon_followup" / "run-results-and-logs.tar.gz"
LADDER = ROOT / "2026-12-15_cookbook_ladder" / "run-records.tar.gz"
MARGIN = 3.0  # points, configs/eval/computed_rules.yaml, section "cookbook"

# name, (archive, end of the member path) of the reference, the same for the model
PAIRS = [
    (
        "r6 against r0 (RTX 3090)",
        (LADDER, "r0-r1-reused/quality/parent/eval/predictions.jsonl"),
        (LADDER, "a4000-r6-cross-device/quality/eval/predictions.jsonl"),
    ),
    (
        "r0 + channel mask against r0 (Hygon)",
        (HYGON, "baseline/seed-0/eval/predictions.jsonl"),
        (FOLLOWUP, "hpml-hygon-single-extra/20261217-002408/sparse/eval/predictions.jsonl"),
    ),
]


def across_seeds(path):
    """Paired t interval of the Own accuracy change, over the seeds an arm shares with r0."""
    own = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            own[row["arm"]][int(row["seed"])] = 100 * float(row["own_accuracy"])
    r0 = own.pop("baseline")
    rows = []
    for arm, values in own.items():
        seeds = sorted(set(values) & set(r0))
        diff = np.array([values[s] - r0[s] for s in seeds])
        half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        low, high = diff.mean() - half, diff.mean() + half
        rows.append(
            {
                "added_to_r0": arm,
                "seeds": len(diff),
                "change": round(diff.mean(), 2),
                "low": round(low, 2),
                "high": round(high, 2),
                "loss_above_margin_excluded": bool(low > -MARGIN),
            }
        )
    return rows


def own_predictions(archive, suffix):
    with tarfile.open(archive) as tar:
        names = [n for n in tar.getnames() if n.endswith(suffix)]
        if len(names) != 1:
            raise SystemExit(f"{archive.name}: expected one file ending in {suffix}, got {names}")
        lines = io.TextIOWrapper(tar.extractfile(names[0]), encoding="utf-8")
        rows = [json.loads(line) for line in lines if line.strip()]
    return {r["index"]: r for r in rows if r["condition"] == "own"}


def across_questions(reference, model, samples, seed):
    """Paired bootstrap interval of the Own accuracy loss, over matched questions."""
    a, b = own_predictions(*reference), own_predictions(*model)
    if a.keys() != b.keys() or any(a[i]["reference"] != b[i]["reference"] for i in a):
        raise SystemExit("the two models did not answer the same questions")
    index = sorted(a)
    kind = np.array([a[i]["type"] for i in index])
    right_a = np.array([a[i]["prediction"] == a[i]["reference"] for i in index], float)
    right_b = np.array([b[i]["prediction"] == b[i]["reference"] for i in index], float)
    rows = []
    for name in ["all", *sorted(set(kind))]:
        keep = np.ones(len(kind), bool) if name == "all" else kind == name
        loss = 100 * (right_a - right_b)[keep]
        rng = np.random.default_rng(seed)
        means = [loss[rng.integers(0, len(loss), len(loss))].mean() for _ in range(samples)]
        low, high = np.percentile(means, [2.5, 97.5])
        verdict = "no loss" if high <= MARGIN else "loss" if low > MARGIN else "unclear"
        rows.append(
            {
                "questions": name,
                "n": int(keep.sum()),
                "reference": round(100 * right_a[keep].mean(), 2),
                "model": round(100 * right_b[keep].mean(), 2),
                "loss": round(loss.mean(), 2),
                "low": round(low, 2),
                "high": round(high, 2),
                # the rule was set for all questions together, not for each type
                "verdict": verdict if name == "all" else "",
            }
        )
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name)
    for row in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "seeds.csv", across_seeds(SEEDS))
    rows = []
    for name, reference, model in PAIRS:
        for row in across_questions(reference, model, args.samples, args.seed):
            rows.append({"pair": name, **row})
    write(args.out / "questions.csv", rows)


if __name__ == "__main__":
    main()

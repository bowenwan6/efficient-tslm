#!/usr/bin/env python
"""Has a training run converged? The rule of the 8-epoch runs (configs/eval/computed_rules.yaml,
long_runs): L_k is the mean logged loss over the k-th tenth of the run's steps; the run has
converged if L_5 - L_10 <= 0.02 (its loss fell by at most 0.02 over the last six tenths).

    python scripts/analysis/loss_tenths.py runs/<run>
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

DELTA = 0.02


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    rows = [(int(r["step"]), float(r["loss"])) for r in csv.DictReader((args.run / "train_log.csv").open())]
    last = rows[-1][0]
    tenths = []
    for k in range(10):
        part = [loss for step, loss in rows if k * last / 10 < step <= (k + 1) * last / 10]
        tenths.append(sum(part) / len(part) if part else float("nan"))
    print("L1..L10:", " ".join(f"{x:.4f}" for x in tenths))
    gap = tenths[4] - tenths[9]
    print(f"L5 - L10 = {gap:.4f}: {'converged' if gap <= DELTA else 'not converged'} (rule: <= {DELTA})")


if __name__ == "__main__":
    main()

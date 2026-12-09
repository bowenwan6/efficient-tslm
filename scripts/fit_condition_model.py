#!/usr/bin/env python
"""Fit the operating-condition model (models/bypass.py) on the training windows of a question file.

    python scripts/fit_condition_model.py --questions data/computed/computed_v3.json \\
        --out data/computed/condition_model.pt

The model predicts every channel from the four operating-condition channels (altitude, Mach
number, throttle angle, inlet temperature), one time step at a time. Only the windows on the
training side of the question file are used for the fit and for its scaling. The report gives,
per channel, how much of the level of a window (its mean) the condition explains, on the
training windows and on the test windows the fit never saw.

EngineMT-QA has no health-state or cycle labels, so the fit cannot be limited to healthy cycles
as is usual for N-CMAPSS; the residual therefore holds the degradation only as far as it differs
from the average training engine at the same flight condition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from efficient_tslm.data.enginemt import WindowReader
from efficient_tslm.models.bypass import CONDITION_CHANNELS, ConditionModel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--questions", default="data/computed/computed_v3.json")
    ap.add_argument("--out", type=Path, default=Path("data/computed/condition_model.pt"))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stored = json.loads(Path(args.questions).read_text())
    reader = WindowReader(Path(args.root) / "time_series_data.h5")
    windows = {side: np.stack([reader.read((i,)) for i in stored["windows"][side]]) for side in ("train", "test")}
    model = ConditionModel.fit(windows["train"], hidden=args.hidden, steps=args.steps, seed=args.seed)
    explained = {side: [round(float(v), 4) for v in model.explained(w)] for side, w in windows.items()}
    report = {
        "fitted_on": {"side": "train", "windows": len(windows["train"]), "split": stored.get("split")},
        "condition_channels": [c + 1 for c in CONDITION_CHANNELS],
        "window_mean_r2": explained,
        "note": "R^2 of each channel's window mean given the four condition channels; channel numbers are 1-based",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out, report=report)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    for c, (a, b) in enumerate(zip(explained["train"], explained["test"])):
        print(f"channel {c + 1:2d}: R2 train {a:.3f}  test {b:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

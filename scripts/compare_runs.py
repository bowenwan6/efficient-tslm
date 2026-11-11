#!/usr/bin/env python
"""Check that two training setups learn the same thing, with pass rules fixed before the runs.

    # loss curves on the same samples in the same order (train_log.csv written every step)
    python scripts/compare_runs.py curves --ref runs/<released> --runs runs/<t1> runs/<t1_bf16>

    # accuracy question by question (predictions.jsonl from scripts/evaluate.py)
    python scripts/compare_runs.py accuracy --ref runs/<released> --run runs/<t1>

    # answers from another engine against the same model's answers in PyTorch
    python scripts/compare_runs.py agreement --ref runs/<run>/predictions.jsonl --other <sglang>.jsonl

Each command prints a verdict and writes it as JSON (``--out``). Logic checks are strict; numeric
checks have the tolerances below.

curves (each run against --ref):
  * strict: the same order hash at every logged step, every loss finite;
  * the trailing mean over ``--window`` steps, from ``--start`` on, is within 5% of the
    reference at 90% or more of the steps and never more than 10% away;
  * the mean loss over the last 100 steps is within 3%.

accuracy (--run against --ref, paired over the same questions, 10,000 bootstrap resamples):
  * closed questions: accuracy difference within 1 point, 95% interval within 2 points;
  * open questions: ROUGE-L difference within 0.01, 95% interval within 0.02.

agreement (another engine against PyTorch, same weights):
  * strict: an answer for every question, none empty;
  * closed questions: the same option in 95% or more, accuracy within 2 points;
  * open questions: mean ROUGE-L against the reference within 0.03.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

CURVE_SHARE, CURVE_INNER, CURVE_OUTER, CURVE_TAIL = 0.90, 0.05, 0.10, 0.03
ACC_POINT, ACC_CI = 0.01, 0.02
ROUGE_POINT, ROUGE_CI = 0.01, 0.02
AGREE_SAME, AGREE_ACC, AGREE_ROUGE = 0.95, 0.02, 0.03


def _read_log(run: Path) -> list[dict]:
    with (run / "train_log.csv").open() as f:
        return list(csv.DictReader(f))


def _trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def compare_curves(ref: Path, runs: list[Path], window: int, start: int) -> dict:
    ref_rows = _read_log(ref)
    ref_by_step = {int(r["step"]): r for r in ref_rows}
    out = {"reference": str(ref), "rules": {"share": CURVE_SHARE, "inner": CURVE_INNER,
                                            "outer": CURVE_OUTER, "tail": CURVE_TAIL,
                                            "window": window, "start": start}, "runs": {}}
    for run in runs:
        rows = _read_log(run)
        steps = [int(r["step"]) for r in rows if int(r["step"]) in ref_by_step]
        same_order = all(
            ref_by_step[s]["order_hash"] == r["order_hash"]
            for s, r in zip(steps, [r for r in rows if int(r["step"]) in ref_by_step])
        )
        a = np.array([float(ref_by_step[s]["loss"]) for s in steps])
        b = np.array([float(r["loss"]) for r in rows if int(r["step"]) in ref_by_step])
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        sa, sb = _trailing_mean(a, window), _trailing_mean(b, window)
        keep = np.array(steps) >= start
        rel = np.abs(sb - sa) / np.maximum(np.abs(sa), 1e-12)
        rel_kept = rel[keep]
        tail = min(100, len(a))
        tail_rel = abs(b[-tail:].mean() - a[-tail:].mean()) / max(abs(a[-tail:].mean()), 1e-12)
        share = float((rel_kept <= CURVE_INNER).mean()) if len(rel_kept) else float("nan")
        checks = {
            "same_order": same_order,
            "finite": finite,
            "share_within_inner": share,
            "max_rel_diff": float(rel_kept.max()) if len(rel_kept) else float("nan"),
            "tail_rel_diff": float(tail_rel),
        }
        passed = (same_order and finite and share >= CURVE_SHARE
                  and checks["max_rel_diff"] <= CURVE_OUTER and tail_rel <= CURVE_TAIL)
        out["runs"][str(run)] = {"steps_compared": len(steps), "checks": checks,
                                 "verdict": "PASS" if passed else "FAIL"}
    return out


def _read_predictions(path: Path) -> dict[int, dict]:
    """Records by question index (their line number when the file has no ``index`` field)."""
    if path.is_dir():
        path = path / "predictions.jsonl"
    rows = [json.loads(line) for line in path.open()]
    out = {int(r.get("index", line)): r for line, r in enumerate(rows)}
    if len(out) != len(rows):
        raise SystemExit(f"{path}: duplicate question index")
    return out


def _same_question(a: dict, b: dict) -> bool:
    return (a["row"], a["stage"], a["reference"]) == (b["row"], b["stage"], b["reference"])


def _paired_bootstrap(diff: np.ndarray, resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def compare_accuracy(ref: Path, run: Path) -> dict:
    a, b = _read_predictions(ref), _read_predictions(run)
    keys = sorted(k for k in set(a) & set(b) if _same_question(a[k], b[k]))
    out = {"reference": str(ref), "run": str(run), "only_in_reference": len(set(a) - set(keys)),
           "only_in_run": len(set(b) - set(keys)), "groups": {}}
    groups = {
        "closed": ([k for k in keys if a[k]["attribute"] == "close"], "correct", ACC_POINT, ACC_CI),
        "open": ([k for k in keys if a[k]["attribute"] == "open"], "rougeL", ROUGE_POINT, ROUGE_CI),
    }
    passed = out["only_in_reference"] == 0 and out["only_in_run"] == 0
    for name, (ks, field, point_tol, ci_tol) in groups.items():
        if not ks:
            continue
        x = np.array([float(a[k][field]) for k in ks])
        y = np.array([float(b[k][field]) for k in ks])
        mean, lo, hi = _paired_bootstrap(y - x)
        ok = abs(mean) <= point_tol and lo >= -ci_tol and hi <= ci_tol
        passed &= ok
        per_stage = {
            str(s): {"n": int(sum(a[k]["stage"] == s for k in ks)),
                     "reference": float(np.mean([float(a[k][field]) for k in ks if a[k]["stage"] == s])),
                     "run": float(np.mean([float(b[k][field]) for k in ks if a[k]["stage"] == s]))}
            for s in sorted({a[k]["stage"] for k in ks})
        }
        out["groups"][name] = {"metric": field, "n": len(ks), "reference": float(x.mean()),
                               "run": float(y.mean()), "difference": mean, "ci95": [lo, hi],
                               "tolerance": {"point": point_tol, "ci": ci_tol},
                               "per_stage": per_stage, "verdict": "PASS" if ok else "FAIL"}
    out["verdict"] = "PASS" if passed else "FAIL"
    return out


def compare_agreement(ref: Path, other: Path) -> dict:
    from rouge_score import rouge_scorer

    from efficient_tslm.eval.metrics import parse_options

    a = _read_predictions(ref)
    b = {int(r["index"]): r for r in map(json.loads, other.open())}
    keys = [k for k in b if k in a and _same_question(a[k], b[k])]
    missing = [k for k in b if k not in keys]
    empty = sum(not str(b[k].get("prediction", "")).strip() for k in keys)
    errors = sum(bool(b[k].get("error")) for k in keys)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    closed = [k for k in keys if a[k]["attribute"] == "close"]
    open_ = [k for k in keys if a[k]["attribute"] == "open"]
    out = {"reference": str(ref), "other": str(other), "n": len(keys), "not_in_reference": len(missing),
           "errors": errors, "empty": empty}
    strict_ok = not missing and errors == 0 and empty == 0
    ok = strict_ok
    if closed:
        same = np.mean([parse_options(a[k]["prediction"]) == parse_options(b[k]["prediction"]) for k in closed])
        acc_a = np.mean([parse_options(a[k]["prediction"]) == parse_options(a[k]["reference"]) for k in closed])
        acc_b = np.mean([parse_options(b[k]["prediction"]) == parse_options(a[k]["reference"]) for k in closed])
        c_ok = same >= AGREE_SAME and abs(acc_b - acc_a) <= AGREE_ACC
        ok &= c_ok
        out["closed"] = {"n": len(closed), "same_option": float(same), "accuracy_reference": float(acc_a),
                         "accuracy_other": float(acc_b), "verdict": "PASS" if c_ok else "FAIL"}
    if open_:
        ra = np.mean([scorer.score(a[k]["reference"], a[k]["prediction"])["rougeL"].fmeasure for k in open_])
        rb = np.mean([scorer.score(a[k]["reference"], b[k]["prediction"])["rougeL"].fmeasure for k in open_])
        exact = np.mean([a[k]["prediction"].strip() == b[k]["prediction"].strip() for k in open_])
        o_ok = abs(rb - ra) <= AGREE_ROUGE
        ok &= o_ok
        out["open"] = {"n": len(open_), "rougeL_reference": float(ra), "rougeL_other": float(rb),
                       "identical_text": float(exact), "verdict": "PASS" if o_ok else "FAIL"}
    out["strict_checks"] = "PASS" if strict_ok else "FAIL"
    out["verdict"] = "PASS" if ok else "FAIL"
    return out


def _plot_curves(result: dict, ref: Path, runs: list[Path], window: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    for run in [ref, *runs]:
        rows = _read_log(run)
        steps = np.array([int(r["step"]) for r in rows])
        loss = np.array([float(r["loss"]) for r in rows])
        ax.plot(steps, _trailing_mean(loss, window), label=run.name, linewidth=1.2)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(f"loss, trailing mean of {window}")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--runs", type=Path, nargs="+", required=True)
    c.add_argument("--window", type=int, default=50)
    c.add_argument("--start", type=int, default=100)
    c.add_argument("--out", type=Path, default=None)
    c.add_argument("--plot", type=Path, default=None)
    a = sub.add_parser("accuracy")
    a.add_argument("--ref", type=Path, required=True)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--out", type=Path, default=None)
    g = sub.add_parser("agreement")
    g.add_argument("--ref", type=Path, required=True)
    g.add_argument("--other", type=Path, required=True)
    g.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.cmd == "curves":
        result = compare_curves(args.ref, args.runs, args.window, args.start)
        if args.plot:
            _plot_curves(result, args.ref, args.runs, args.window, args.plot)
    elif args.cmd == "accuracy":
        result = compare_accuracy(args.ref, args.run)
    else:
        result = compare_agreement(args.ref, args.other)

    text = json.dumps(result, indent=2, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

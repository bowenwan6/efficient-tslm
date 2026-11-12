#!/usr/bin/env python
"""Does a model's answer depend on the signal? Paired report of one evaluation against its controls.

    python scripts/analysis/signal_report.py --run results/2026-11-10_h200/train/starter_p60 \
        --control question_only=results/2026-11-10_h200/train/question_only --qa data/raw/enginemt

Controls are other evaluations of the same questions: the folders inside ``--run`` that hold
predictions (written by ``evaluate.py --signal-from ... --out <run>/<name>``) and any ``--control``.
For every stage the report gives the score, the difference normal minus control with a 95%
interval, and the share of answers that changed. Intervals resample groups of questions that
share a signal (efficient_tslm.eval.paired). For the series-swap controls it also says how
often the donor record has a different reference answer to the same question, i.e. how often a
model that read the signal should have changed its answer. Closed stages are broken down by
question type, with the rate of the most frequent option.

Needs the two question files (``make qa``, 57 MB), not the signals.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from efficient_tslm.data.enginemt import read_split_pairs
from efficient_tslm.eval.paired import cluster_bootstrap, question_type, signal_groups
from efficient_tslm.eval.select import choose_test_pairs, donor_indices, positions_of_records
from efficient_tslm.utils import read_jsonl

SWAPS = ("signal_other", "signal_other_series", "swap_series")


def score(record: dict) -> float:
    return float(record["correct"] if "correct" in record else record["rougeL"])


def rounded(triple) -> list[float]:
    return [round(x, 4) for x in triple]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--control", action="append", default=[], help="name=folder, may be repeated")
    ap.add_argument("--qa", default="data/raw/enginemt", help="folder with train_qa.jsonl and test_qa.jsonl")
    ap.add_argument("--split", default="data/splits/clean_v1.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    metrics = json.loads((args.run / "metrics.json").read_text())
    per_stage = metrics["per_stage"]
    asked = choose_test_pairs(
        read_split_pairs(args.qa, json.loads(Path(args.split).read_text()), "test"),
        int(per_stage["close"]), int(per_stage["open"]), stages=metrics.get("stages"),
    )
    normal = read_jsonl(args.run / "predictions.jsonl")
    positions = positions_of_records(normal, asked)
    pairs = [asked[i] for i in positions]
    groups = signal_groups(pairs)

    controls = {d.name: d for d in sorted(args.run.iterdir()) if d.is_dir() and (
        (d / "predictions.jsonl").exists() or (d / "predictions.jsonl.gz").exists())}
    controls.update(dict(item.split("=", 1) for item in args.control))
    loaded = {}
    for name, folder in controls.items():
        records = read_jsonl(Path(folder) / "predictions.jsonl")
        if positions_of_records(records, asked) != positions:
            raise SystemExit(f"{name}: not the same questions in the same order as {args.run}")
        loaded[name] = records

    # donor of each question, as evaluate.py --signal-from picks it
    donors = donor_indices(asked)
    answers = defaultdict(dict)
    for p in asked:
        answers[(p.stage, question_type(p))][p.ids] = p.answer.strip()

    report = {"run": args.run.name, "questions": len(normal), "stages": {}, "question_types": {}}
    for stage in sorted({p.stage for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p.stage == stage]
        g = [groups[i] for i in idx]
        entry = {
            "metric": "accuracy" if "correct" in normal[idx[0]] else "rougeL",
            "questions": len(idx), "independent_groups": len(set(g)),
            "normal": rounded(cluster_bootstrap([score(normal[i]) for i in idx], g)), "controls": {},
        }
        for name, records in loaded.items():
            c = {
                "score": round(sum(score(records[i]) for i in idx) / len(idx), 4),
                "normal_minus_control": rounded(cluster_bootstrap([score(normal[i]) - score(records[i]) for i in idx], g)),
                "answers_changed": rounded(cluster_bootstrap(
                    [normal[i]["prediction"] != records[i]["prediction"] for i in idx], g)),
            }
            if name in SWAPS and "correct" in normal[idx[0]]:
                differs = []
                for i in idx:
                    donor = asked[donors[positions[i]]]
                    key = (stage, question_type(pairs[i]))
                    if donor.ids in answers[key]:
                        differs.append(answers[key][donor.ids] != pairs[i].answer.strip())
                c["donor_has_other_answer"] = round(sum(differs) / len(differs), 4) if differs else None
            entry["controls"][name] = c
        report["stages"][str(stage)] = entry

    by_type = defaultdict(list)
    for i, p in enumerate(pairs):
        if p.attribute == "close":
            by_type[f"{p.stage} {question_type(p)}"].append(i)
    for name, idx in sorted(by_type.items()):
        refs = Counter(pairs[i].answer.strip() for i in idx)
        entry = {"questions": len(idx), "most_frequent_option": round(refs.most_common(1)[0][1] / len(idx), 4),
                 "normal": round(sum(score(normal[i]) for i in idx) / len(idx), 4), "controls": {}}
        for cname, records in loaded.items():
            entry["controls"][cname] = {
                "score": round(sum(score(records[i]) for i in idx) / len(idx), 4),
                "answers_changed": round(sum(normal[i]["prediction"] != records[i]["prediction"] for i in idx) / len(idx), 4),
            }
        report["question_types"][name] = entry

    text = json.dumps(report, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    for stage, e in report["stages"].items():
        print(f"stage {stage} ({e['metric']}, {e['questions']} questions, {e['independent_groups']} groups): normal {e['normal'][0]:.4f}")
        for name, c in e["controls"].items():
            d, lo, hi = c["normal_minus_control"]
            print(f"   vs {name:22s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  answers changed {c['answers_changed'][0]:.3f}"
                  + (f"  donor differs {c['donor_has_other_answer']:.3f}" if c.get("donor_has_other_answer") is not None else ""))
    for name, e in report["question_types"].items():
        print(f"{name:28s} n {e['questions']:5d}  most frequent {e['most_frequent_option']:.3f}  normal {e['normal']:.3f}  "
              + "  ".join(f"{c} {v['score']:.3f} (chg {v['answers_changed']:.3f})" for c, v in e["controls"].items()))


if __name__ == "__main__":
    main()

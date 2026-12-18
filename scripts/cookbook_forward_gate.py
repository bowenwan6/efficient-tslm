#!/usr/bin/env python3
"""Read a forward-ablation plan and its evidence, writing gate.json."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from cookbook_forward import ARMS, ROOT, load_config, write_json

MEMORY = 0.25
SPEED = 0.05
ACCURACY_LOSS = 0.03
FAR_LOSS = 0.05
CHANCE_MARGIN = 0.05


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def decision(status: str, reason: str, **evidence) -> dict:
    return {"status": status, "reason": reason, **evidence}


def numerical(folder: Path, optimization: str) -> dict:
    path = folder / "parity.csv"
    if not path.exists():
        return decision("pending", "Missing the parent/candidate gradient comparison")
    loss_limit, grad_limit = (0.005, 0.05) if optimization in {"sdpa", "bf16_lora", "liger"} else (0.0001, 0.01)
    with path.open() as stream:
        matches = [r for r in csv.DictReader(stream)
                   if r["run"] == "candidate" and r["compared_with"] == "parent"]
    if len(matches) != 1:
        return decision("fail", "The parity run did not produce exactly one candidate-vs-parent row")
    row = matches[0]
    loss = float(row["loss_rel_diff"])
    maximum = max(float(row[f"{key}_rel_l2"]) for key in ("encoder", "projector", "lora"))
    groups = [float(row[f"{key}_rel_l2"]) for key in ("encoder", "projector", "lora")]
    passed = all(math.isfinite(v) and v >= 0 for v in [loss, *groups])
    passed = passed and loss <= loss_limit and maximum <= grad_limit
    detail = f"loss change {loss:.5g} (limit {loss_limit:g}), largest gradient change {maximum:.5g} (limit {grad_limit:g})"
    return decision("pass" if passed else "fail", detail,
                    loss_limit=loss_limit, gradient_limit=grad_limit, row=row)


def performance(folder: Path) -> dict:
    path = folder / "controlled/performance.json"
    if not path.exists():
        return decision("pending", "Missing controlled profiling")
    controlled = read_json(path)
    target_path = folder / "target/performance.json"
    target = read_json(target_path) if target_path.exists() else {}
    parent, candidate = (controlled.get(arm, {}) for arm in ARMS)
    evidence = {"controlled": controlled, "target": target or None}
    if not parent or not candidate:
        return decision("pending", "Controlled profiling is incomplete", **evidence)
    if candidate["status"] != "pass":
        status = candidate["status"]
        verdict = "fail" if status in {"oom", "nonfinite", "token_change_failed"} else "unclear"
        return decision(verdict, f"Candidate controlled profiling: {status}", **evidence)
    if parent["status"] != "pass":
        return decision("unclear", "Parent did not finish at the shared micro-batch", **evidence)
    if parent["order_hash"] != candidate["order_hash"]:
        return decision("unclear", "Controlled batch order differs", **evidence)
    saved = parent["peak_reserved_gib"] - candidate["peak_reserved_gib"]
    faster = candidate["samples_per_s"] / parent["samples_per_s"] - 1
    rescue = (target.get("micro_batch") == 8
              and target.get("parent", {}).get("status") == "oom"
              and target.get("candidate", {}).get("status") == "pass")
    useful = saved >= MEMORY - 1e-9 or (faster >= SPEED - 1e-9 and saved >= -MEMORY - 1e-9)
    evidence.update(saved_gib=saved, throughput_gain=faster, target_oom_rescue=rescue)
    detail = f"Controlled VRAM saved {saved:+.2f} GiB and throughput gain {faster:+.1%}"
    return decision("pass" if useful else "fail", detail, **evidence)


def prediction_keys(path: Path) -> dict:
    out = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            cond = row["condition"]
            if cond not in {"own", "far"}:
                continue
            key = cond, row["index"]
            if key in out:
                raise ValueError(f"Duplicate prediction for {key}")
            out[key] = tuple(row[k] for k in ("window", "type", "own_reference", "reference"))
    return out


def quality(folder: Path) -> dict:
    top = folder / "quality"
    eval_dirs = [top / arm / "eval" for arm in ARMS]
    summaries = [list((top / arm).glob("*/summary.json")) for arm in ARMS]
    if any(len(files) != 1 for files in summaries) or any(
            not (d / name).is_file() for d in eval_dirs for name in ("metrics.json", "predictions.jsonl")):
        return decision("pending", "Waiting for both matched one-epoch runs and own/far predictions")
    summaries = [p[0] for p in summaries]
    train_reports = [read_json(p) for p in summaries]
    for arm, path, report in zip(ARMS, summaries, train_reports):
        expected = load_config(top / f"{arm}.yaml")
        actual = read_json(path.with_name("config.json"))["config"]
        actual.pop("name", None)
        expected.pop("name", None)
        if actual != expected or report["steps"] != report["schedule_steps"] or report["steps"] <= 0:
            return decision("unclear", f"{arm} training settings or budget do not match the quality plan")
    if any(train_reports[0][key] != train_reports[1][key] for key in ("order_hash", "steps", "samples")):
        return decision("unclear", "Quality runs saw different training data order or budget")
    metrics = [read_json(d / "metrics.json") for d in eval_dirs]
    for path, metric in zip(summaries, metrics):
        if (ROOT / metric["checkpoint"]).resolve() != path.with_name("checkpoint.pt").resolve():
            return decision("unclear", "Evaluation checkpoint does not match the associated training run")
    expected_cfg = load_config(top / "parent.yaml")
    expected_n = len(read_json(ROOT / expected_cfg["data"]["questions"])["test"])
    keys_a, keys_b = [prediction_keys(d / "predictions.jsonl") for d in eval_dirs]
    if keys_a != keys_b or sum(k[0] == "own" for k in keys_a) != expected_n:
        return decision("unclear", "Evaluation did not use identical and complete held-out predictions")
    if not any(k[0] == "far" and v[2] != v[3] for k, v in keys_a.items()):
        return decision("unclear", "The far evaluation has no questions with changed labels")

    from efficient_tslm.eval.computed import compare_quantized

    paired = compare_quantized(*eval_dirs, section="cookbook")
    write_json(top / "comparison_with_parent.json", paired)
    own = [m["summary"]["own"]["pooled"] for m in metrics]
    far = paired["far_shift_follow"]
    # Both effects are candidate minus parent; bound the worst credible loss.
    def noninferior(effect: dict, margin: float) -> str:
        if effect["high"] < -margin:
            return "fail"
        return "pass" if effect["low"] >= -margin else "unclear"

    accuracy = noninferior(paired["accuracy"], ACCURACY_LOSS)
    signal = noninferior(far, FAR_LOSS)
    below_floor = any(score["accuracy"] <= score["chance"] + CHANCE_MARGIN for score in own)
    if below_floor:
        accuracy = "unclear" if accuracy != "fail" else accuracy
        signal = "unclear" if signal != "fail" else signal
    status = "fail" if "fail" in (accuracy, signal) else "unclear" if "unclear" in (accuracy, signal) else "pass"
    def describe(metric: str, effect: dict, margin: float, result: str) -> str:
        return (
            f"{metric}: {result}, candidate minus parent {effect['B_minus_A']:+.1%}, paired 95% CI "
            f"[{effect['low']:+.1%}, {effect['high']:+.1%}], margin {-margin:+.1%}"
        )

    detail = ", ".join([describe("own", paired["accuracy"], ACCURACY_LOSS, accuracy),
                        describe("far", far, FAR_LOSS, signal)])
    if below_floor:
        detail += ", at least one own score is within 5 points of pooled chance"
    return decision(status, detail, own=own,
                    accuracy=accuracy, ts_reliance=signal, accuracy_loss_margin=ACCURACY_LOSS,
                    far_loss_margin=FAR_LOSS, paired=paired)


def evaluate(folder: Path) -> dict:
    plan = read_json(folder / "plan.json")
    rows = {"numerical": numerical(folder, plan["optimization"]), "performance": performance(folder),
            "quality": quality(folder)}
    statuses = {v["status"] for v in rows.values()}
    verdict = next((s for s in ("fail", "unclear", "pending") if s in statuses), "pass")
    return {"optimization": plan["optimization"], "parent": plan["source_parent"],
            "quality_split": plan["quality_split"], "verdict": verdict,
            "next_parent": str(folder / "controlled" / ("candidate.yaml" if verdict == "pass" else "parent.yaml")),
            "gate": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    result = evaluate(folder)
    write_json(folder / "gate.json", result)
    print(json.dumps({"optimization": result["optimization"], "verdict": result["verdict"],
                      "gate": {k: v["status"] for k, v in result["gate"].items()},
                      "next_parent": result["next_parent"]}, indent=2))


if __name__ == "__main__":
    main()

"""Does a model answer the computed questions (data/computed.py) from the series?

Conditions per test question:

* ``own``    the question's own window;
* ``swap``   another window's series under the same question; the reference is recomputed, so a
             model that reads gives the donor's answer and a model that does not keeps its answer;
* ``near``, ``far``, ``scale``, ``lower``  one channel is changed and nothing else
             (``ComputedQADataset.perturbation``). Near-copies of that channel are left alone, so
             these tell apart reading the asked channel from guessing it from the others.

The thresholds are in configs/eval/computed_rules.yaml.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from efficient_tslm.data.computed import CHANCE, PERTURBATIONS, ComputedQADataset
from efficient_tslm.eval.metrics import parse_options

CONDITIONS = ("own", "swap", *PERTURBATIONS)
RULES_FILE = Path(__file__).resolve().parents[3] / "configs" / "eval" / "computed_rules.yaml"


def load_rules(path: str | Path = RULES_FILE) -> dict:
    return yaml.safe_load(Path(path).read_text())


def donor_windows(dataset: ComputedQADataset, indices: list[int], seed: int = 0) -> dict[int, int]:
    """For each question, the window of another chosen question (a different window)."""
    rng = random.Random(seed)
    windows = sorted({dataset.questions[i]["window"] for i in indices})
    shuffled = windows[:]
    rng.shuffle(shuffled)
    following = {w: shuffled[(k + 1) % len(shuffled)] for k, w in enumerate(shuffled)}
    return {i: following[dataset.questions[i]["window"]] for i in indices}


def condition_samples(dataset: ComputedQADataset, indices: list[int], condition: str, seed: int = 0) -> list[tuple[int, dict]]:
    """(question index, sample) for every question the condition applies to and can be judged on."""
    jobs = []
    donors = donor_windows(dataset, indices, seed) if condition == "swap" else {}
    for i in indices:
        if condition == "own":
            jobs.append((i, dataset.sample(i)))
        elif not dataset.use_signal:
            continue
        elif condition == "swap":
            jobs.append((i, dataset.sample(i, series_from=donors[i])))
        else:
            change = dataset.perturbation(i, condition)
            if change is not None:
                jobs.append((i, dataset.sample(i, change=change)))
    return [(i, s) for i, s in jobs if s["reference"] is not None]  # too close to call on the new series


@torch.inference_mode()
def run_conditions(model, dataset: ComputedQADataset, conditions=CONDITIONS, batch_size: int = 16,
                   limit: int | None = None, seed: int = 0, log=None) -> list[dict]:
    indices = list(range(len(dataset)))
    if limit and limit < len(indices):
        indices = sorted(random.Random(seed).sample(indices, limit))
    records = []
    for condition in conditions:
        jobs = condition_samples(dataset, indices, condition, seed)
        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start : start + batch_size]
            preds = model.generate_left_padded([s for _, s in chunk], max_new_tokens=4)
            for (i, s), pred in zip(chunk, preds):
                letters = parse_options(pred)
                records.append({
                    "index": i, "window": dataset.questions[i]["window"], "type": s["type"], "condition": condition,
                    "own_reference": dataset.questions[i]["answer"], "reference": s["reference"],
                    "prediction": "".join(sorted(letters)), "raw": pred.strip()[:24],
                })
            if log and (start // batch_size) % 20 == 0:
                log(f"{condition}: {min(start + batch_size, len(jobs))}/{len(jobs)}")
    return records


def _own(rs: list[dict]) -> dict:
    chance = sum(CHANCE[r["type"]] for r in rs) / len(rs)
    return {"questions": len(rs), "accuracy": round(sum(r["prediction"] == r["reference"] for r in rs) / len(rs), 4),
            "chance": round(chance, 4)}


def _changed(rs: list[dict]) -> dict:
    changed = [r for r in rs if r["reference"] != r["own_reference"]]
    entry = {"questions": len(rs), "answer_changed": len(changed)}
    if changed:
        entry["follows_new_series"] = round(sum(r["prediction"] == r["reference"] for r in changed) / len(changed), 4)
        entry["keeps_original_answer"] = round(sum(r["prediction"] == r["own_reference"] for r in changed) / len(changed), 4)
    return entry


def summarize(records: list[dict]) -> dict:
    """Per condition: every question type on its own and ``pooled`` over the types."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["condition"], r["type"])].append(r)
        groups[(r["condition"], "pooled")].append(r)
    out: dict = {}
    for (condition, kind), rs in sorted(groups.items()):
        out.setdefault(condition, {})[kind] = _own(rs) if condition == "own" else _changed(rs)
    return out


def verdict(summary: dict, question_only: dict | None = None, attention: dict | None = None, rules: dict | None = None) -> dict:
    """The main verdict (R1, R3, A1, A2, all on the pooled types) and the two checks of the fix.
    A rule whose input is missing counts as not passed."""
    rules = rules or load_rules()
    main, fix = rules["main"], rules["fix"]
    out: dict = {"main": {}, "fix": {}}
    if question_only is not None:
        qo = question_only["own"]["pooled"]
        out["main"]["R1_question_only_at_chance"] = abs(qo["accuracy"] - qo["chance"]) <= main["R1_question_only_band"]
    else:
        out["main"]["R1_question_only_at_chance"] = False
    swap = summary.get("swap", {}).get("pooled", {})
    out["main"]["R3_follows_the_series"] = bool(
        swap.get("answer_changed") and swap["follows_new_series"] >= main["R3_follow_new_series"]
        and swap["keeps_original_answer"] <= main["R3_keep_original"])
    out["main"]["A1_attends_to_series"] = bool(attention and attention["A1"]["pass"])
    out["main"]["A2_answer_needs_series_attention"] = bool(attention and attention["A2"]["pass"])
    out["main"]["pass"] = all(out["main"].values())
    shifted = summary.get(fix["shift_condition"], {}).get("level", {})
    out["fix"]["shift_follow_rate"] = shifted.get("follows_new_series")
    out["fix"]["shift_follows"] = bool(shifted.get("answer_changed") and shifted["follows_new_series"] >= fix["shift_follow"])
    highest = summary.get("own", {}).get("highest", {})
    out["fix"]["highest_accuracy"] = highest.get("accuracy")
    out["fix"]["highest_above_chance"] = bool(highest and highest["accuracy"] >= fix["highest_accuracy"])
    return out

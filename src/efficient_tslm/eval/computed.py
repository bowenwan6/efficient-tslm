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

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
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


@torch.no_grad()
def bypass_token_norms(model, series: torch.Tensor, channel: int, real: torch.Tensor | None = None) -> dict:
    """For each patch of ``channel`` in ``series`` [channels, steps] of a model with the level bypass:
    the norm of the bypass's vector (W·z + c), the norm of the projector's token without it, and
    their ratio. ``real`` [patches] picks the patches (default: those that are not all zero, i.e.
    not padding); it is returned so that a changed series can be measured on the same patches."""
    x = series.to(model.device, torch.float32)
    x = torch.nn.functional.pad(x, (0, -x.shape[1] % model.patch_size))
    with model._compute_context():
        total = model.projector(model.encoder(x)).float()     # the bypass's hook adds W·z + c
        level = model.projector.level(x).float()
    if real is None:
        real = x[channel].reshape(-1, model.patch_size).ne(0).any(-1)
    bypass = level[channel].norm(dim=-1)
    token = (total - level)[channel].norm(dim=-1)
    return {"bypass": bypass[real].cpu(), "token": token[real].cpu(),
            "ratio": (bypass / token.clamp_min(1e-6))[real].cpu(), "real": real}


@torch.inference_mode()
def run_conditions(model, dataset: ComputedQADataset, conditions=CONDITIONS, batch_size: int = 16,
                   limit: int | None = None, seed: int = 0, log=None) -> list[dict]:
    indices = list(range(len(dataset)))
    if limit and limit < len(indices):
        indices = sorted(random.Random(seed).sample(indices, limit))
    records = []
    # a model trained with the channel mask answers under it, one question at a time
    # (generate_sparse); the batched path would prefill with dense attention
    masked = bool(getattr(model, "sparse_mask", None))
    for condition in conditions:
        jobs = condition_samples(dataset, indices, condition, seed)
        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start : start + batch_size]
            if masked:
                preds = [model.generate_sparse(s, max_new_tokens=4) for _, s in chunk]
            else:
                preds = model.generate_left_padded([s for _, s in chunk], max_new_tokens=4)
            for (i, s), pred in zip(chunk, preds):
                letters = parse_options(pred)
                records.append({
                    "index": i, "window": dataset.questions[i]["window"], "type": s["type"], "condition": condition,
                    "asked_channel": dataset.questions[i]["channels"][0] if s["type"] != "highest" else None,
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


def _paired(b: list[float], a: list[float], samples: int = 10000, seed: int = 0) -> dict:
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"questions": len(diff), "A": round(float(np.mean(a)), 4), "B": round(float(np.mean(b)), 4),
            "B_minus_A": round(float(diff.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4)}


def compare_quantized(dir_ref: str | Path, dir_quant: str | Path, rules: dict | None = None,
                      section: str = "quant_runs") -> dict:
    """A quantized evaluation (B) against the unquantized evaluation of the same model (A), paired
    per question: accuracy lost on the questions with their own series (pooled, and per type),
    the share of answers that change, and the change in how often a far shift is followed.
    Verdict on the pooled loss by ``loss_tolerance`` in ``section``. Needs predictions.jsonl only."""
    rule = (rules or load_rules())[section]

    def load(directory):
        return [json.loads(line) for line in (Path(directory) / "predictions.jsonl").open()]

    rec_a, rec_b = load(dir_ref), load(dir_quant)
    own_a = {r["index"]: r for r in rec_a if r["condition"] == "own"}
    own_b = {r["index"]: r for r in rec_b if r["condition"] == "own"}
    common = sorted(set(own_a) & set(own_b))

    def hit(r):
        return float(r["prediction"] == r["reference"])

    acc = _paired([hit(own_b[i]) for i in common], [hit(own_a[i]) for i in common])
    out: dict = {"accuracy": acc, "accuracy_by_type": {
        kind: _paired([hit(own_b[i]) for i in common if own_a[i]["type"] == kind],
                      [hit(own_a[i]) for i in common if own_a[i]["type"] == kind])
        for kind in sorted({own_a[i]["type"] for i in common})}}
    out["answers_changed"] = round(float(np.mean([own_a[i]["prediction"] != own_b[i]["prediction"] for i in common])), 4)

    def follows(records):
        return {r["index"]: float(r["prediction"] == r["reference"]) for r in records
                if r["condition"] == rule["shift_condition"] and r["reference"] != r["own_reference"]}

    far_a, far_b = follows(rec_a), follows(rec_b)
    shared = sorted(set(far_a) & set(far_b))
    out["far_shift_follow"] = _paired([far_b[i] for i in shared], [far_a[i] for i in shared]) if shared else None
    loss = {"point": round(-acc["B_minus_A"], 4) + 0.0, "low": round(-acc["high"], 4) + 0.0,
            "high": round(-acc["low"], 4) + 0.0}   # + 0.0 turns -0.0 into 0.0
    tolerance = rule["loss_tolerance"]
    if loss["high"] <= tolerance:
        verdict_, reason = "no loss", f"the whole interval of the loss is at or below {tolerance}"
    elif loss["low"] > tolerance:
        verdict_, reason = "loss", f"the whole interval of the loss is above {tolerance}"
    else:
        verdict_, reason = "unclear", f"the interval of the loss contains {tolerance}"
    out["loss"], out["verdict"], out["reason"] = loss, verdict_, reason
    return out


def compare_arms(dir_a: str | Path, dir_b: str | Path, rules: dict | None = None, condition_channels: tuple[int, ...] = (),
                 section: str = "residual_experiment") -> dict:
    """Arm B against arm A on the same test questions, paired per question, by the rules in
    ``section`` (thresholds as in ``residual_experiment``). Each directory holds predictions.jsonl, attention_rows.jsonl and
    metrics.json from the same evaluation."""
    rule = (rules or load_rules())[section]

    def load(directory):
        directory = Path(directory)
        records = [json.loads(line) for line in (directory / "predictions.jsonl").open()]
        rows = {r["index"]: r for r in map(json.loads, (directory / "attention_rows.jsonl").open())}
        return records, rows, json.loads((directory / "metrics.json").read_text())

    (rec_a, rows_a, met_a), (rec_b, rows_b, met_b) = load(dir_a), load(dir_b)

    def follows(records, condition):
        return {r["index"]: float(r["prediction"] == r["reference"]) for r in records
                if r["condition"] == condition and r["reference"] != r["own_reference"]}

    out: dict = {}
    far_a, far_b = follows(rec_a, rule["shift_condition"]), follows(rec_b, rule["shift_condition"])
    common = sorted(set(far_a) & set(far_b))
    out["far_shift_follow"] = _paired([far_b[i] for i in common], [far_a[i] for i in common])
    asked = {r["index"]: r.get("asked_channel") for r in rec_a if r["condition"] == rule["shift_condition"]}
    if condition_channels:
        own = [i for i in common if asked.get(i) is not None and asked[i] not in condition_channels]
        if own:
            out["far_shift_follow_not_a_condition_channel"] = _paired([far_b[i] for i in own], [far_a[i] for i in own])
    shared = sorted(set(rows_a) & set(rows_b))

    def drop(rows, i):
        return float(rows[i]["correct"]) - float(rows[i]["correct_asked_series_masked"])

    out["asked_mask_drop"] = _paired([drop(rows_b, i) for i in shared], [drop(rows_a, i) for i in shared])
    out["asked_mask_drop_by_type"] = {
        kind: _paired([drop(rows_b, i) for i in shared if rows_a[i]["type"] == kind], [drop(rows_a, i) for i in shared if rows_a[i]["type"] == kind])
        for kind in sorted({r["type"] for r in rows_a.values()})}
    out["asked_share"] = _paired([rows_b[i]["asked_share"] for i in shared], [rows_a[i]["asked_share"] for i in shared])
    out["accuracy"] = {kind: {"A": met_a["summary"]["own"][kind]["accuracy"], "B": met_b["summary"]["own"][kind]["accuracy"],
                              "chance": met_a["summary"]["own"][kind]["chance"]} for kind in met_a["summary"]["own"]}

    far, mask, share, acc = out["far_shift_follow"], out["asked_mask_drop"], out["asked_share"], out["accuracy"]
    checks = {
        "far_shift_gain": far["B_minus_A"] >= rule["far_follow_gain"] and far["low"] > 0,
        "asked_mask_drop_gain": mask["B_minus_A"] >= rule["asked_mask_drop_gain"] and mask["low"] > 0,
        "asked_share_gain": share["low"] > 0,
        "accuracy_kept": acc["pooled"]["B"] >= acc["pooled"]["A"] - rule["accuracy_guard"],
    }
    learned = max(acc["level"]["A"], acc["level"]["B"]) >= acc["level"]["chance"] + rule["learned_margin"]
    if not learned:
        verdict_ = "unclear"
        reason = "neither arm is clearly above chance on the level questions"
    elif checks["far_shift_gain"] and (checks["asked_mask_drop_gain"] or checks["asked_share_gain"]) and checks["accuracy_kept"]:
        verdict_, reason = "works", "the far-shift gain and at least one of the two reliance read-outs pass, accuracy is kept"
    elif far["high"] < rule["far_follow_gain"]:
        verdict_, reason = "does not work", "the whole interval of the far-shift gain is below the required gain"
    else:
        failed = ", ".join(name for name, ok in checks.items() if not ok)
        verdict_, reason = "unclear", f"neither 'works' nor 'does not work' holds; checks not passed: {failed}"
    out["checks"], out["verdict"], out["reason"] = checks, verdict_, reason
    return out

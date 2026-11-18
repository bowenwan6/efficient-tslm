#!/usr/bin/env python
"""Step 1 of the fusion analysis: which part of the prompt carries the answer, and which one
wins when two parts disagree.

    python scripts/analysis/modality_ablation.py --config configs/train/sp_lora_p60_notext.yaml \
        --checkpoint runs/<run>/checkpoint.pt --closed-per-stage 500 --open-per-stage 300 \
        --out results/<date>/analysis/modality_ablation_<run>

Every test question is scored under each condition by teacher forcing (no generation):
``lp`` is the mean log-probability per token of the reference answer; for closed questions
``opt_lp`` is the log-softmax over the option letters a-e at the readout position, ``pred`` its
argmax and ``correct`` whether it equals the single reference option.

Conditions (``--conditions``, default all that apply to the config):

=================== ==========================================================================
full                the normal prompt
no_series           series tokens hidden by the attention mask (RoPE positions kept)
mean_series         series tokens replaced by their mean over ``--mean-ref`` test inputs
no_stats            "Channel c, mean ..., std ...:" replaced by "Channel c:" (stats_text only)
no_series_stats     both of the above removals
no_question         question text hidden (the "\\nAnswer:" cue stays)
no_series_question  series and question hidden
swap_series         series of a matched donor (same question, disjoint windows)
swap_stats          stats text of the donor, own series (stats_text only): the conflict test
swap_both           series and stats text of the donor
=================== ==========================================================================

For donor conditions (and ``full``) the donor's reference is scored too (``lp_donor``): since
the question is the same, it is the right answer for the donor's signal. ``follow`` =
``lp_donor - lp`` measures how much the model moved towards the donor's answer.

summary.json, per stage: each condition's mean ``lp`` / accuracy and its paired change against
``full`` with 95% intervals over signal groups; the 2x2 interaction
``full - no_A - no_B + no_A_B`` for (series, stats) and (series, question) (positive: the two
parts are needed together, negative: they are redundant); and for the swaps, the change of
``follow`` against ``full`` and, for closed questions whose donor answer differs, how often the
prediction follows the question's own answer or the donor's.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import STAGES, dataset_from_config, read_split_pairs
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.eval.paired import cluster_bootstrap, question_type, signal_groups
from efficient_tslm.eval.select import choose_test_pairs, matched_donors
from efficient_tslm.interp import (
    answer_logprobs,
    assemble,
    forward_hidden,
    knockout,
    option_logprobs,
    replace,
    with_answers,
)
from efficient_tslm.interp.hooks import OPTION_LETTERS
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json

# name -> (segments to knock out, series source, stats source); source: own | donor | mean | bare
CONDITIONS = {
    "full": ((), "own", "own"),
    "no_series": (("series",), "own", "own"),
    "mean_series": ((), "mean", "own"),
    "no_stats": ((), "own", "bare"),
    "no_series_stats": (("series",), "own", "bare"),
    "no_question": (("question",), "own", "own"),
    "no_series_question": (("series", "question"), "own", "own"),
    "swap_series": ((), "donor", "own"),
    "swap_stats": ((), "own", "donor"),
    "swap_both": ((), "donor", "donor"),
}
NEEDS_STATS = {"no_stats", "no_series_stats", "swap_stats", "swap_both"}
INTERACTIONS = {
    "series x stats": ("no_series", "no_stats", "no_series_stats"),
    "series x question": ("no_series", "no_question", "no_series_question"),
}


def bare_labels(sample: dict) -> list[str]:
    return [f"Channel {c + 1}:" for c in range(len(sample["time_series_text"]))]


def mean_series_embeds(model, ds, indices: list[int], batch_size: int) -> dict[bool, torch.Tensor]:
    """Mean input embedding at every series position, separately for one-window and history
    inputs (their patches cover different time spans). Shape [n_series_positions, H]."""
    sums: dict[bool, torch.Tensor] = {}
    counts: dict[bool, int] = defaultdict(int)
    for start in range(0, len(indices), batch_size):
        batch = [ds[i] for i in indices[start : start + batch_size]]
        asm = assemble(model, batch)
        for row in range(len(batch)):
            key = len(ds.pairs[indices[start + row]].ids) > 1
            tokens = asm.embeds[row][asm.where("series")[row]].float()
            sums[key] = sums.get(key, 0) + tokens
            counts[key] += 1
    return {k: v / counts[k] for k, v in sums.items()}


def build_inputs(model, samples, donors, history, means, cond):
    names, series_src, stats_src = CONDITIONS[cond]
    batch = []
    for s, d in zip(samples, donors):
        s = dict(s)
        if series_src == "donor":
            s["time_series"] = d["time_series"]
        if stats_src == "donor":
            s["time_series_text"] = d["time_series_text"]
        elif stats_src == "bare":
            s["time_series_text"] = bare_labels(s)
        batch.append(s)
    asm = assemble(model, batch)
    if series_src == "mean":
        where = asm.where("series")
        values = torch.cat([means[h] for h in history]).to(asm.embeds.device)
        asm = replace(asm, where, values)
    return knockout(asm, names), batch


@torch.inference_mode()
def score(model, asm, answers: list[str], closed: bool):
    full = with_answers(model, asm, answers)
    hidden = forward_hidden(model, full)
    _, lp = answer_logprobs(model, full, hidden)
    opt = option_logprobs(model, full, hidden) if closed else None
    return lp.tolist(), (opt.tolist() if opt is not None else None)


def _paired(base: dict, conds: dict, cond: str, field: str) -> dict | None:
    """Mean per-question change of ``field`` from ``full`` to ``cond``, 95% CI over signal groups."""
    idx = [i for i in base if i in conds.get(cond, {}) and conds[cond][i].get(field) is not None]
    if not idx:
        return None
    diffs = [float(conds[cond][i][field]) - float(base[i][field]) for i in idx]
    mean, lo, hi = cluster_bootstrap(diffs, [base[i]["group"] for i in idx])
    return {"change": mean, "ci95": [lo, hi], "n": len(idx)}


def summarize(records: list[dict], conditions: list[str]) -> dict:
    by = defaultdict(dict)  # (stage) -> cond -> {index: record}
    for r in records:
        by[r["stage"]].setdefault(r["condition"], {})[r["index"]] = r
    out = {}
    for stage, conds in sorted(by.items()):
        base = conds["full"]
        closed = next(iter(base.values()))["attribute"] == "close"
        st: dict = {"attribute": "close" if closed else "open", "conditions": {}, "interactions": {}, "swaps": {}}

        for cond in conditions:
            rs = list(conds.get(cond, {}).values())
            if not rs:
                continue
            entry = {"n": len(rs), "lp": sum(r["lp"] for r in rs) / len(rs)}
            if closed:
                entry["accuracy"] = sum(r["correct"] for r in rs) / len(rs)
            if cond != "full":
                entry["lp_change"] = _paired(base, conds, cond, "lp")
                if closed:
                    entry["accuracy_change"] = _paired(base, conds, cond, "correct")
            st["conditions"][cond] = entry

        for name, (a, b, ab) in INTERACTIONS.items():
            if not all(c in conds for c in (a, b, ab)):
                continue
            idx = [i for i in base if all(i in conds[c] for c in (a, b, ab))]
            vals = [base[i]["lp"] - conds[a][i]["lp"] - conds[b][i]["lp"] + conds[ab][i]["lp"] for i in idx]
            mean, lo, hi = cluster_bootstrap(vals, [base[i]["group"] for i in idx])
            st["interactions"][name] = {
                "lp": {"interaction": mean, "ci95": [lo, hi], "n": len(idx)},
                "effect_of_" + a.removeprefix("no_"): _paired(base, conds, a, "lp"),
                "effect_of_" + b.removeprefix("no_"): _paired(base, conds, b, "lp"),
            }

        for cond in ("swap_series", "swap_stats", "swap_both"):
            if cond not in conds:
                continue
            idx = [i for i in conds[cond] if conds[cond][i].get("lp_donor") is not None
                   and base[i].get("lp_donor") is not None]
            if not idx:
                continue
            shift = [(conds[cond][i]["lp_donor"] - conds[cond][i]["lp"]) - (base[i]["lp_donor"] - base[i]["lp"]) for i in idx]
            mean, lo, hi = cluster_bootstrap(shift, [base[i]["group"] for i in idx])
            entry = {"follow_change": {"change": mean, "ci95": [lo, hi], "n": len(idx)}}
            if closed:
                conflict = [i for i in idx if base[i]["donor_options"] and base[i]["donor_options"] != base[i]["options"]]
                if conflict:
                    n = len(conflict)
                    entry["conflict"] = {
                        "n": n,
                        "own_answer": sum(conds[cond][i]["pred"] in base[i]["options"] for i in conflict) / n,
                        "donor_answer": sum(conds[cond][i]["pred"] in base[i]["donor_options"] for i in conflict) / n,
                        "own_answer_under_full": sum(base[i]["pred"] in base[i]["options"] for i in conflict) / n,
                    }
            st["swaps"][cond] = entry
        out[f"stage{stage}_{STAGES.get(stage, '')}"] = st
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="omit to analyse the untrained model")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--closed-per-stage", type=int, default=500)
    ap.add_argument("--open-per-stage", type=int, default=300)
    ap.add_argument("--conditions", nargs="*", default=None, choices=list(CONDITIONS))
    ap.add_argument("--mean-ref", type=int, default=256, help="test inputs averaged for mean_series")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    data = cfg["data"]
    if not data.get("use_signal", True):
        raise SystemExit("modality ablation needs a model that reads the signal (use_signal: true)")
    has_stats = bool(data.get("stats_text", True))
    conditions = args.conditions or [c for c in CONDITIONS if has_stats or c not in NEEDS_STATS]
    if not has_stats and set(conditions) & NEEDS_STATS:
        raise SystemExit(f"{sorted(set(conditions) & NEEDS_STATS)} need stats_text: true in the config")
    if "full" not in conditions:
        conditions = ["full", *conditions]

    device = default_device()
    model = build_model(cfg["model"], device)
    if args.checkpoint:
        model.load_from_file(args.checkpoint)
    model.set_gradient_checkpointing(False)
    model.eval()

    split = json.loads(Path(data["split"]).read_text())
    pairs = read_split_pairs(data["root"], split, "test")
    chosen = choose_test_pairs(pairs, args.closed_per_stage, args.open_per_stage, seed=args.seed, stages=data.get("stages"))
    ds = dataset_from_config(chosen, data)
    groups = signal_groups(chosen)
    donors = matched_donors(chosen, groups, seed=args.seed)
    print(f"{len(chosen)} questions, {sum(d is not None for d in donors)} with a matched donor", flush=True)

    means = None
    if "mean_series" in conditions:
        ref = list(range(len(chosen)))[:: max(1, len(chosen) // args.mean_ref)][: args.mean_ref]
        with torch.inference_mode():
            means = mean_series_embeds(model, ds, ref, args.batch_size)
        missing = {len(p.ids) > 1 for p in chosen} - set(means)
        if missing:
            raise SystemExit("mean_series: the reference inputs miss one input kind; raise --mean-ref")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for attribute in ("close", "open"):
        idx_all = [i for i, p in enumerate(chosen) if p.attribute == attribute]
        closed = attribute == "close"
        for start in range(0, len(idx_all), args.batch_size):
            idx = idx_all[start : start + args.batch_size]
            samples = [ds[i] for i in idx]
            donor_samples = [ds[donors[i]] if donors[i] is not None else s for i, s in zip(idx, samples)]
            history = [len(chosen[i].ids) > 1 for i in idx]
            own_refs = [s["reference"] for s in samples]
            donor_refs = [ds.pairs[donors[i]].answer.strip() if donors[i] is not None else None for i in idx]
            for cond in conditions:
                uses_donor = CONDITIONS[cond][1] == "donor" or CONDITIONS[cond][2] == "donor"
                rows = [k for k in range(len(idx)) if not uses_donor or donors[idx[k]] is not None]
                if not rows:
                    continue
                asm, _ = build_inputs(model, [samples[k] for k in rows], [donor_samples[k] for k in rows],
                                      [history[k] for k in rows], means, cond)
                lp, opt = score(model, asm, [own_refs[k] for k in rows], closed)
                lp_d = [None] * len(rows)
                if uses_donor or cond == "full":
                    have = [j for j, k in enumerate(rows) if donor_refs[k] is not None]
                    if have:
                        asm_d = asm if len(have) == len(rows) else asm.select(have)
                        got, _ = score(model, asm_d, [donor_refs[rows[j]] for j in have], False)
                        for j, v in zip(have, got):
                            lp_d[j] = v
                for j, k in enumerate(rows):
                    i = idx[k]
                    r = {"index": i, "stage": chosen[i].stage, "attribute": attribute, "qtype": question_type(chosen[i]),
                         "group": groups[i], "condition": cond, "lp": lp[j], "lp_donor": lp_d[j],
                         "donor_index": donors[i]}
                    if closed:
                        pred = OPTION_LETTERS[max(range(len(OPTION_LETTERS)), key=lambda t: opt[j][t])]
                        options = sorted(parse_options(own_refs[k]))
                        r.update(opt_lp=opt[j], pred=pred, options=options,
                                 donor_options=sorted(parse_options(donor_refs[k])) if donor_refs[k] else None,
                                 correct=options == [pred])
                    records.append(r)
            print(f"{attribute}: {min(start + args.batch_size, len(idx_all))}/{len(idx_all)}", flush=True)

    with (out / "records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = summarize(records, conditions)
    write_json(out / "summary.json", {"summary": summary, "conditions": conditions, "checkpoint": args.checkpoint,
                                      "config": args.config, "stats_text": has_stats,
                                      "closed_per_stage": args.closed_per_stage, "open_per_stage": args.open_per_stage,
                                      "env": env_info()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

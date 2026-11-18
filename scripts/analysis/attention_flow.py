#!/usr/bin/env python
"""Where is the time series lost inside the language model? Attention, knockouts and layer probes.

    python scripts/analysis/attention_flow.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --out runs/<run>/flow

Four measurements on test questions, for one checkpoint (omit ``--checkpoint`` for a fresh
encoder and projector on the base language model):

  attention   Share of attention, per layer and head, that the positions predicting the answer
              give to each kind of token: the header, the per-channel text (channel name and, if
              the prompt has it, the statistics), the time-series tokens, the question, earlier
              answer tokens. Also the same share for rows of every kind (who attends to whom),
              and each kind's share of the positions, which is what uniform attention would give.
  knockout    Answers when nothing may attend to the time-series tokens, to the per-channel text,
              or to both: how many answers change, and the accuracy of the multiple-choice stages.
  norms       L2 norm of the input embeddings by kind (time-series tokens against text).
  probes      Linear probes on the hidden states of every layer: each channel's mean and std from
              the mean hidden state over that channel's time-series positions (R^2), and the
              stage-2 answer from the hidden state of the position that predicts it (accuracy,
              one classifier per question type, against that type's most frequent answer and
              against the same probe on the window's 66 statistics).

Attention maps need the eager attention implementation; the script switches it on.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import dataset_from_config, read_split_pairs
from efficient_tslm.eval.flow import (
    CHANNEL_TEXT,
    KINDS,
    SERIES,
    attention_mass,
    forward_with_answer,
    generate_hiding,
    prompt_kinds,
)
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.eval.paired import cluster_bootstrap, question_type, signal_groups
from efficient_tslm.eval.select import choose_test_pairs
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json

KNOCKOUTS = {"none": (), "series": (SERIES,), "channel_text": (CHANNEL_TEXT,), "series_and_channel_text": (SERIES, CHANNEL_TEXT)}


def rounded(x, digits: int = 4):
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    return None if x != x else round(float(x), digits)


def attention_part(model, ds, chosen, per_stage: int) -> tuple[dict, dict]:
    """Attention mass by kind and embedding norms by kind, averaged over questions of each stage."""
    attention, norms = {}, defaultdict(list)
    for stage in sorted({p.stage for p in chosen}):
        idx = [i for i, p in enumerate(chosen) if p.stage == stage][:per_stage]
        answer_to, flow, share = None, None, []
        for i in idx:
            out = forward_with_answer(model, ds[i])
            kinds = out["kinds"]
            per_layer = [attention_mass(a[0], kinds, out["answer_rows"]) for a in out["attentions"]]
            a = torch.stack([x[0] for x in per_layer]).cpu()            # [layers, heads, kinds]
            f = torch.stack([x[1] for x in per_layer]).cpu()            # [layers, kinds, kinds]
            answer_to = a if answer_to is None else answer_to + a
            flow = torch.nan_to_num(f) if flow is None else flow + torch.nan_to_num(f)
            share.append(torch.bincount(kinds, minlength=len(KINDS)).float() / len(kinds))
            token_norm = out["inputs"].float().norm(dim=-1).cpu()
            for k, name in enumerate(KINDS):
                if (kinds == k).any():
                    norms[name].append(float(token_norm[kinds == k].mean()))
        n = len(idx)
        attention[str(stage)] = {
            "questions": n,
            "share_of_positions": dict(zip(KINDS, rounded(torch.stack(share).mean(0).tolist()))),
            # answer rows -> kind, mean over heads: [layers][kinds]
            "answer_to_by_layer": rounded((answer_to / n).mean(1).tolist()),
            # answer rows -> kind for every head: [layers][heads][kinds]
            "answer_to_by_head": rounded((answer_to / n).tolist()),
            # rows of kind i -> kind j, mean over heads: [layers][kinds][kinds]
            "flow_by_layer": rounded((flow / n).tolist()),
        }
        print(f"attention stage {stage}: {n} questions; answer -> series by layer "
              f"{[round(v[SERIES], 3) for v in attention[str(stage)]['answer_to_by_layer']]}", flush=True)
    return attention, {k: round(float(np.mean(v)), 4) for k, v in norms.items()}


def knockout_part(model, ds, chosen, closed: int, opened: int, batch_size: int, open_tokens: int) -> dict:
    report = {}
    for stage in sorted({p.stage for p in chosen}):
        every = [i for i, p in enumerate(chosen) if p.stage == stage]
        is_closed = chosen[every[0]].attribute == "close"
        idx = every[: closed if is_closed else opened]
        if not idx:
            continue
        groups = signal_groups([chosen[i] for i in idx])
        answers = {}
        for name, hide in KNOCKOUTS.items():
            preds = []
            for start in range(0, len(idx), batch_size):
                batch = [ds[i] for i in idx[start:start + batch_size]]
                preds += [p.strip() for p in generate_hiding(model, batch, hide, 8 if is_closed else open_tokens)]
            answers[name] = preds
        entry = {"questions": len(idx), "independent_groups": len(set(groups)), "conditions": {}}
        for name, preds in answers.items():
            c = {"answers_changed": rounded(cluster_bootstrap([a != b for a, b in zip(answers["none"], preds)], groups))}
            if is_closed:
                refs = [parse_options(chosen[i].answer.strip()) for i in idx]
                c["accuracy"] = rounded(cluster_bootstrap([parse_options(p) == r for p, r in zip(preds, refs)], groups))
                c["most_frequent_answer"] = Counter(preds).most_common(1)[0][1] / len(preds)
            entry["conditions"][name] = c
        report[str(stage)] = entry
        print(f"knockout stage {stage}: " + ", ".join(
            f"{k} changed {v['answers_changed'][0]}" for k, v in entry["conditions"].items()), flush=True)
    return report


@torch.no_grad()
def probe_part(model, ds, chosen, windows: int, questions: int, batch_size: int) -> dict:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore")
    backbone, _ = model._backbone_and_head()
    report = {}

    # 1) each channel's mean and std from the hidden states at its time-series positions
    seen, idx = set(), []
    for i, p in enumerate(chosen):
        if p.ids not in seen:
            seen.add(p.ids)
            idx.append(i)
        if len(idx) == windows:
            break
    feats, means, stds = [], [], []
    for i in idx:
        sample = ds[i]
        kinds, channels = prompt_kinds(model, sample)
        embeds, mask = model.pad_and_apply_batch([sample])
        hidden = backbone(inputs_embeds=embeds, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states
        n_channels = int(channels.max()) + 1
        select = torch.stack([(kinds == SERIES) & (channels == c) for c in range(n_channels)]).float()
        select = (select / select.sum(1, keepdim=True)).to(embeds.device)          # [channels, L]
        feats.append(torch.stack([select.to(h.dtype) @ h[0] for h in hidden]).float().cpu().numpy())  # [layers, channels, H]
        raw = ds.reader.read(chosen[i].ids)                                        # [T, channels], values as stored
        means.append(raw.mean(0))
        stds.append(raw.std(0))
    feats = np.stack(feats)                                                        # [W, layers, channels, H]
    targets = {"mean": np.stack(means), "std": np.stack(stds)}
    train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(idx, groups=signal_groups([chosen[i] for i in idx])))
    stats = {"windows": len(idx), "layers": feats.shape[1], "note": "layer 0 is the input embedding"}
    for name, y in targets.items():
        scores = []
        for layer in range(feats.shape[1]):
            x = feats[:, layer]
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            reg.fit(x[train].reshape(-1, x.shape[-1]), y[train].ravel())
            scores.append(round(float(reg.score(x[test].reshape(-1, x.shape[-1]), y[test].ravel())), 4))
        stats[f"r2_{name}_by_layer"] = scores
        print(f"probe channel {name} R^2 by layer: {scores}", flush=True)
    report["channel_statistics_at_series_positions"] = stats

    # 2) the stage-2 answer from the hidden state of the position that predicts it
    idx = [i for i, p in enumerate(chosen) if p.stage == 2][:questions]
    if idx:
        last, window_stats = [], []
        for start in range(0, len(idx), batch_size):
            batch = [ds[i] for i in idx[start:start + batch_size]]
            embeds, mask = model.pad_and_apply_batch(batch)
            hidden = backbone(inputs_embeds=embeds, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states
            pos = (mask.sum(1) - 1).to(embeds.device)
            rows = torch.arange(len(batch), device=embeds.device)
            last.append(torch.stack([h[rows, pos] for h in hidden], dim=1).float().cpu().numpy())   # [B, layers, H]
            for i in idx[start:start + batch_size]:
                raw = ds.reader.read(chosen[i].ids)
                window_stats.append(np.concatenate([raw.mean(0), raw.std(0)]))
        last, window_stats = np.concatenate(last), np.stack(window_stats)
        pairs = [chosen[i] for i in idx]
        labels = np.array([p.answer.strip() for p in pairs])
        types = np.array([question_type(p) for p in pairs])
        train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(idx, groups=signal_groups(pairs)))
        is_train = np.zeros(len(idx), bool)
        is_train[train] = True

        def per_type_accuracy(x: np.ndarray) -> tuple[float, dict]:
            hits, total, by_type = 0, 0, {}
            for qt in sorted(set(types)):
                tr, te = is_train & (types == qt), ~is_train & (types == qt)
                if te.sum() == 0 or len(set(labels[tr])) < 2:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
                clf.fit(x[tr], labels[tr])
                correct = int((clf.predict(x[te]) == labels[te]).sum())
                by_type[qt] = round(correct / int(te.sum()), 3)
                hits, total = hits + correct, total + int(te.sum())
            return round(hits / max(total, 1), 4), by_type

        majority_hits, total = 0, 0
        for qt in sorted(set(types)):
            tr, te = is_train & (types == qt), ~is_train & (types == qt)
            if te.sum() == 0 or len(set(labels[tr])) < 2:
                continue
            top = Counter(labels[tr].tolist()).most_common(1)[0][0]
            majority_hits, total = majority_hits + int((labels[te] == top).sum()), total + int(te.sum())
        by_layer, detail = [], {}
        for layer in range(last.shape[1]):
            acc, by_type = per_type_accuracy(last[:, layer])
            by_layer.append(acc)
            detail[str(layer)] = by_type
        stats_acc, stats_by_type = per_type_accuracy(window_stats)
        report["stage2_answer_at_answer_position"] = {
            "questions": len(idx), "test_questions": total,
            "most_frequent_answer_per_type": round(majority_hits / max(total, 1), 4),
            "probe_on_window_statistics": stats_acc, "probe_on_window_statistics_by_type": stats_by_type,
            "accuracy_by_layer": by_layer, "accuracy_by_layer_and_type": detail,
        }
        print(f"probe stage-2 answer: most frequent {report['stage2_answer_at_answer_position']['most_frequent_answer_per_type']}, "
              f"statistics {stats_acc}, by layer {by_layer}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--attention-per-stage", type=int, default=150)
    ap.add_argument("--knockout-closed", type=int, default=1000)
    ap.add_argument("--knockout-open", type=int, default=100)
    ap.add_argument("--open-max-new-tokens", type=int, default=64)
    ap.add_argument("--probe-windows", type=int, default=300)
    ap.add_argument("--probe-questions", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip", nargs="*", default=[], choices=["attention", "knockout", "probes"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg["model"]["attn"] = "eager"          # attention maps are only returned by the eager implementation
    cfg["model"]["bf16_compute"] = False
    data = cfg["data"]
    model = build_model(cfg["model"], default_device())
    if args.checkpoint:
        model.load_from_file(args.checkpoint)
    model.set_gradient_checkpointing(False)
    model.eval()

    split = json.loads(Path(data["split"]).read_text())
    pairs = read_split_pairs(data["root"], split, "test")
    # every question of the chosen stages, in a fixed shuffled order; each part takes a prefix
    chosen = choose_test_pairs(pairs, 0, 0, stages=args.stages)
    order = np.random.default_rng(0).permutation(len(chosen)).tolist()
    chosen = [chosen[i] for i in order]
    ds = dataset_from_config(chosen, data)

    report = {"config": cfg["name"], "checkpoint": args.checkpoint, "stages": args.stages, "kinds": list(KINDS),
              "data": {k: data.get(k) for k in ("stats_text", "normalize")}}
    with torch.inference_mode():
        if "attention" not in args.skip:
            report["attention"], report["input_norm_by_kind"] = attention_part(model, ds, chosen, args.attention_per_stage)
            print(f"input norms: {report['input_norm_by_kind']}", flush=True)
        if "knockout" not in args.skip:
            report["knockout"] = knockout_part(model, ds, chosen, args.knockout_closed, args.knockout_open,
                                               args.batch_size, args.open_max_new_tokens)
    if "probes" not in args.skip:
        report["probes"] = probe_part(model, ds, chosen, args.probe_windows, args.probe_questions, args.batch_size)
    report["env"] = env_info()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "flow.json", report)
    print(f"wrote {out / 'flow.json'}")


if __name__ == "__main__":
    main()

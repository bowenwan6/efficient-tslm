#!/usr/bin/env python
"""Does a trained OpenTSLM-Flamingo open its cross-attention, and where does the answer look?

    python scripts/analysis/flamingo_readout.py --config configs/train/flamingo.yaml \
        --checkpoint runs/<run>/checkpoint.pt --out runs/<run>/readout

Three read-outs on test questions of the chosen stages (omit ``--checkpoint`` for an untrained
model, whose gates are exactly 0):

  gates          tanh of the attention gate and of the feed-forward gate of every gated block:
                 0 means the block adds nothing to the text stream.
  attention      at the position that predicts the first answer token, per block: whether the
                 position has learned attention over the 64 latents, reads their plain average,
                 or has no media; and for learned attention its entropy relative to uniform
                 (1 = spread evenly over the latents) and its largest weight.
  latent_change  how much the perceiver latents change when the series is replaced by another
                 question's (see EfficientFlamingo.token_change), for the checkpoint and for an
                 untrained model of the same configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import dataset_from_config, read_split_pairs
from efficient_tslm.eval.select import choose_test_pairs
from efficient_tslm.models import build_model
from efficient_tslm.models.flamingo import AVERAGE, LEARNED, NO_MEDIA
from efficient_tslm.utils import default_device, env_info, write_json

STATES = {NO_MEDIA: "no_media", LEARNED: "learned", AVERAGE: "average_of_latents"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--per-stage", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg["model"]["bf16_compute"] = False
    data = cfg["data"]
    device = default_device()
    model = build_model(cfg["model"], device)
    if args.checkpoint:
        model.load_from_file(args.checkpoint)
    model.eval()

    split = json.loads(Path(data["split"]).read_text())
    chosen = choose_test_pairs(read_split_pairs(data["root"], split, "test"), 0, 0, stages=args.stages)
    order = np.random.default_rng(0).permutation(len(chosen)).tolist()
    chosen = [chosen[i] for i in order]
    ds = dataset_from_config(chosen, data)

    report = {"config": cfg["name"], "checkpoint": args.checkpoint, "stages": args.stages,
              "media_chunks": cfg["model"].get("flamingo", {}).get("media_chunks"), "gates": model.gates()}
    print("gates (layer, attention, feed-forward): " + ", ".join(
        f"{g['layer']}: {g['attn_gate']:+.3f} {g['ff_gate']:+.3f}" for g in report["gates"]), flush=True)

    attention, probe_series = {}, []
    with torch.inference_mode():
        for stage in args.stages:
            idx = [i for i, p in enumerate(chosen) if p.stage == stage][: args.per_stage]
            states, entropy, top = None, None, None
            for start in range(0, len(idx), args.batch_size):
                batch = [ds[i] for i in idx[start:start + args.batch_size]]
                if len(probe_series) < 32:
                    probe_series += [b["time_series"] for b in batch][: 32 - len(probe_series)]
                out = model.cross_attention(batch)
                rows = torch.arange(len(batch))
                pos = out["attention_mask"].sum(1) - 1
                if states is None:
                    n_layers = len(out["layers"])
                    states = [Counter() for _ in range(n_layers)]
                    entropy, top = [[] for _ in range(n_layers)], [[] for _ in range(n_layers)]
                for k, layer in enumerate(out["layers"]):
                    w = layer["weights"].float().cpu()[rows, pos]              # [batch, latents]
                    s = layer["state"].cpu()[rows, pos]
                    states[k].update(STATES[int(v)] for v in s.tolist())
                    learned = s == LEARNED
                    if learned.any():
                        p = w[learned].clamp_min(1e-12)
                        entropy[k] += (-(p * p.log()).sum(-1) / math.log(p.size(-1))).tolist()
                        top[k] += p.max(-1).values.tolist()
            attention[str(stage)] = {
                "questions": len(idx),
                "state_at_answer_position_by_layer": [dict(c) for c in states],
                "relative_entropy_by_layer": [round(float(np.mean(e)), 4) if e else None for e in entropy],
                "largest_weight_by_layer": [round(float(np.mean(t)), 4) if t else None for t in top],
            }
            print(f"stage {stage}: state at the answer position {dict(states[0])}; relative entropy by layer "
                  f"{attention[str(stage)]['relative_entropy_by_layer']}", flush=True)
        report["attention_at_answer_position"] = attention

        series = torch.stack(probe_series)
        change = {"checkpoint": {of: round(model.token_change(series, of=of), 5) for of in ("latents", "tokens")}}
        if args.checkpoint:
            torch.manual_seed(0)
            fresh = build_model(cfg["model"], device).eval()
            change["untrained"] = {of: round(fresh.token_change(series, of=of), 5) for of in ("latents", "tokens")}
        report["latent_change"] = change
        print(f"latent change: {change}", flush=True)

    report["env"] = env_info()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "readout.json", report)
    print(f"wrote {out / 'readout.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""How large the level bypass's vector is next to the projector's token on far-shifted series, and
whether that matches the far shifts the model does not follow (pre-check for a rotation bypass).

    python scripts/analysis/bypass_scale.py --config configs/train/sp_computed_qa_bypass.yaml \\
        --checkpoint runs/<run>/checkpoint.pt --predictions runs/<run>/eval/predictions.jsonl --out bypass_scale.json

For every far-shift question the asked channel's patches are measured twice, as stored and as
shifted (``eval.computed.bypass_token_norms``); a question's ratio is the median over its patches
of ||W·z + c|| / ||token||. ``--predictions`` (the model's evaluation, condition ``far``) tells
which shifts the answer follows. The rule (configs/eval/computed_rules.yaml, rotation_precheck)
was fixed before the first run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import dataset_from_config
from efficient_tslm.eval.computed import bypass_token_norms, condition_samples, load_rules
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info, write_json


def median_difference(a: np.ndarray, b: np.ndarray, samples: int = 10000, seed: int = 0) -> dict:
    """median(a) - median(b) with a 95% bootstrap interval (each group resampled on its own)."""
    rng = np.random.default_rng(seed)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(samples)]
    low, high = np.quantile(diffs, [0.025, 0.975])
    return {"difference": round(float(np.median(a) - np.median(b)), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "n_a": len(a), "n_b": len(b)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--predictions", required=True, help="predictions.jsonl of the same model's evaluation")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    dataset = dataset_from_config([], cfg["data"])
    model = build_model(cfg["model"], default_device())
    model.load_from_file(args.checkpoint)
    model.eval()
    followed = {r["index"]: r["prediction"] == r["reference"]
                for r in map(json.loads, Path(args.predictions).open()) if r["condition"] == "far"}

    rows = []
    for i, shifted in condition_samples(dataset, list(range(len(dataset))), "far"):
        channel = dataset.questions[i]["channels"][0]
        stored = bypass_token_norms(model, dataset.sample(i)["time_series"], channel)
        moved = bypass_token_norms(model, shifted["time_series"], channel, stored["real"])
        rows.append({"index": i, "channel": channel, "followed": followed.get(i),
                     **{f"{key}_{name}": round(float(part[key].median()), 4)
                        for name, part in (("stored", stored), ("shifted", moved)) for key in ("ratio", "bypass", "token")}})

    rule = load_rules()["rotation_precheck"]
    shifted = np.array([r["ratio_shifted"] for r in rows])
    stored = np.array([r["ratio_stored"] for r in rows])
    not_followed = np.array([r["ratio_shifted"] for r in rows if r["followed"] is False])
    yes = np.array([r["ratio_shifted"] for r in rows if r["followed"] is True])
    link = median_difference(not_followed, yes)
    quartiles = np.quantile(shifted, [0.25, 0.5, 0.75])
    bins = np.digitize(shifted, quartiles)
    follow_by_quartile = [round(float(np.mean([r["followed"] for r, b in zip(rows, bins) if b == k and r["followed"] is not None])), 4)
                          for k in range(4)]
    scale_ok = bool(np.median(shifted) >= rule["scale_factor"] * np.median(stored))
    link_ok = bool(link["low"] > 0)
    with torch.no_grad():
        text_norm = float(model.llm.get_input_embeddings().weight.float().norm(dim=-1).median())
    summary = {
        "questions": len(rows),
        "ratio_stored": {"median": round(float(np.median(stored)), 4), "quartiles": [round(float(q), 4) for q in np.quantile(stored, [0.25, 0.75])]},
        "ratio_shifted": {"median": round(float(np.median(shifted)), 4), "quartiles": [round(float(q), 4) for q in quartiles[[0, 2]]]},
        "bypass_norm": {k: round(float(np.median([r[f"bypass_{k}"] for r in rows])), 4) for k in ("stored", "shifted")},
        "token_norm": {k: round(float(np.median([r[f"token_{k}"] for r in rows])), 4) for k in ("stored", "shifted")},
        "text_embedding_norm_median": round(text_norm, 4),
        "not_followed_minus_followed": link,
        "follow_rate_by_shifted_ratio_quartile": follow_by_quartile,
        "checks": {"scale": scale_ok, "link": link_ok},
        "decision": "train the rotation arm" if scale_ok and link_ok else "do not train the rotation arm",
    }
    write_json(Path(args.out), {"summary": summary, "rule": rule, "rows": rows, "checkpoint": args.checkpoint, "env": env_info()})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

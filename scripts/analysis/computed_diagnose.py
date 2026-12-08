#!/usr/bin/env python
"""Can the time-series tokens tell a model the level of one channel? No training involved.

    python scripts/analysis/computed_diagnose.py --questions data/computed/computed_v1.json --out diagnosis.json

For a freshly initialised encoder + projector, per setting (position embedding std as released,
1.0, and 0.02; with and without the level bypass):

1. shift: a constant is added to one channel. How much do that channel's tokens change, and the
   other channels' tokens? (relative change |t' - t| / |t|, mean over tokens)
2. scale: the channel is multiplied by a factor. Same read-out.
3. level read-out: ridge regression from a channel's tokens (mean over its patches) to the
   channel's window mean, and to the absolute value of that mean, on held-out windows (R^2).
4. token structure: which tokens change when one channel changes.
5. channel identity: are the tokens of two channels with the same series the same, and what
   text precedes each channel's tokens.
6. how well the asked channel's level range can be guessed from the other channels' means alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from efficient_tslm.data.computed import LETTERS, ComputedQADataset
from efficient_tslm.eval.flow import CHANNEL_TEXT, SERIES, prompt_kinds
from efficient_tslm.models.standin import build_standin, standin_texts


@torch.no_grad()
def tokens(model, series: torch.Tensor) -> torch.Tensor:
    """Tokens entering the language model for [n, channels, steps] series: [n, channels, patches, hidden]."""
    n, c, length = series.shape
    out = model.projector(model.encoder(series.reshape(n * c, length))).float()
    return out.reshape(n, c, *out.shape[1:])


def rel_change(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)


def ridge_r2(x: np.ndarray, y: np.ndarray) -> float:
    from sklearn.linear_model import RidgeCV

    half = len(x) // 2
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(x[:half], y[:half])
    return round(float(model.score(x[half:], y[half:])), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--questions", default="data/computed/computed_v1.json")
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    stored = json.loads(Path(args.questions).read_text())
    bank = stored["bank"]
    ds = ComputedQADataset(stored["test"], bank, Path(args.root) / "time_series_data.h5")
    ids = sorted({q["window"] for q in stored["test"]})[: args.windows]
    series = torch.stack([torch.as_tensor(ds.reader.read((i,)).T.copy()) for i in ids])     # [n, 33, 600]
    texts = standin_texts(bank)
    report: dict = {"windows": len(ids), "settings": {}}
    asked = bank["channels"][1]  # a channel without near-copies

    for name, pos, bypass in (("pos_std_1.0", None, False), ("pos_std_0.02", 0.02, False), ("pos_std_0.02_level_bypass", 0.02, True)):
        model = build_standin(texts, pos_init_std=pos, level_bypass=bypass).eval()
        base = tokens(model, series)
        entry: dict = {"token_norm": round(float(base.norm(dim=-1).mean()), 3)}
        for label, changed in (
            [(f"shift_{d:+.1f}", series.clone().index_add_(1, torch.tensor([asked]), torch.full((len(ids), 1, 600), d))) for d in (0.3, 1.0, -1.0)]
            + [(f"scale_x{f}", series.clone().index_copy_(1, torch.tensor([asked]), series[:, [asked]] * f)) for f in (0.5, 2.0, -1.0)]
        ):
            new = tokens(model, changed)
            change = rel_change(base, new)                                                  # [n, 33, patches]
            others = torch.cat([change[:, :asked], change[:, asked + 1:]], dim=1)
            entry[label] = {"asked_channel": round(float(change[:, asked].mean()), 4), "other_channels_max": float(others.max())}
        pooled = base.mean(2).reshape(-1, base.shape[-1]).numpy()                           # one row per (window, channel)
        means = series.mean(2).reshape(-1).numpy()
        order = np.random.default_rng(0).permutation(len(means))
        entry["level_readout_r2"] = {"mean": ridge_r2(pooled[order], means[order]), "abs_mean": ridge_r2(pooled[order], np.abs(means[order])),
                                     "sign_accuracy_note": "sign of the mean is what survives a scale-invariant encoder"}
        same = series.clone()
        same[:, 5] = same[:, 2]
        t = tokens(model, same)
        entry["two_channels_same_series_token_difference"] = float(rel_change(t[:, 2], t[:, 5]).max())
        report["settings"][name] = entry
        print(name, json.dumps(entry), flush=True)

    model = build_standin(texts)
    sample = ds[0]
    kinds, channels = prompt_kinds(model, sample)
    piece = model.tokenizer.convert_ids_to_tokens(model.tokenizer(sample["time_series_text"][11])["input_ids"])
    report["layout"] = {
        "positions": len(kinds), "series_tokens": int((kinds == SERIES).sum()), "series_tokens_per_channel": int(((kinds == SERIES) & (channels == 0)).sum()),
        "channel_text_tokens": int((kinds == CHANNEL_TEXT).sum()), "text_before_channel_12": piece,
        "first_positions": [["pre_prompt", "channel_text", "series", "question"][k] for k in kinds[:8].tolist()],
    }
    print("layout", json.dumps(report["layout"]), flush=True)

    # how much of a channel's level range is predictable from the other channels' window means
    from sklearn.ensemble import HistGradientBoostingClassifier

    means = series.mean(2).numpy()
    guess = {}
    for c in bank["channels"]:
        edges = bank["level_edges"][c]
        y = np.array([LETTERS[sum(v > e for e in edges)] for v in means[:, c]])
        group = next(g for g in bank["groups"] if g[0] == c)
        for label, drop in (("other_channels", [c]), ("other_groups", group)):
            x = np.delete(means, drop, axis=1)
            half = len(x) // 2
            acc = (HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x[:half], y[:half]).predict(x[half:]) == y[half:]).mean()
            guess.setdefault(label, {})[c + 1] = round(float(acc), 3)
    report["level_range_from_other_channels"] = guess
    print("level range guessed without the asked channel", json.dumps(guess), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Do a checkpoint's time-series tokens depend on the input series?

    python scripts/analysis/encoder_probe.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt [--remote] [--linear-probe] [--out probe.json]

Only the encoder and the projector are loaded (no language model), so this runs on a CPU in
seconds. Test windows are prepared as the config's ``data`` section says and encoded; the
report gives, for the checkpoint and for a freshly initialised encoder + projector:

  token_change   mean relative change of a token when its series is replaced by the same channel
                 of another window (about 0.5 at initialisation; near 0: the encoder ignores its input)
  cosine         cosine between the tokens of two windows at the same position
  by_layer       the same relative change at the encoder's input and after every encoder layer
  position       size of the patch content against the position embedding it is added to, and the
                 share of token variance that the patch position alone explains (1: tokens are
                 the same for every input)

``--linear-probe`` also fits logistic regressions for the stage-2 labels on the encoder output
(mean over positions), on a fresh encoder's output, on the per-channel level of the prepared
input and on the prompt's statistics: what a linear reader could get from each. It also reports
how well each channel's own mean and std can be read off its tokens (ridge regression, R^2): near
1 means the level is in the tokens, near 0 means the tokens do not carry it.

``--checkpoint`` may be a file or ``hf://<owner>/<repo>/<path in repo>`` (read into memory with
the local Hugging Face login). ``--remote`` reads the windows from the Hub instead of ``data.root``.
"""

from __future__ import annotations

import argparse
import io
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from opentslm.model.encoder.TransformerCNNEncoder import TransformerCNNEncoder
from opentslm.model.projector.MLPProjector import MLPProjector

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import WindowReader, read_split_pairs
from efficient_tslm.eval.paired import question_type
from efficient_tslm.utils import env_info


def load_state(checkpoint: str, trust: bool) -> dict:
    """Checkpoint as a dict. Pickles are loaded with the safe loader unless ``trust`` is set:
    our own checkpoints hold a PEFT config object and need it; do not set it for files of others."""
    if checkpoint.startswith("hf://"):
        import requests
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers

        owner, repo, path = checkpoint[len("hf://"):].split("/", 2)
        blob = requests.get(hf_hub_url(f"{owner}/{repo}", path), headers=build_hf_headers(), timeout=600)
        blob.raise_for_status()
        source = io.BytesIO(blob.content)
    else:
        source = checkpoint
    return torch.load(source, map_location="cpu", weights_only=not trust)


def build(model_cfg: dict, hidden: int, state: dict | None):
    encoder = TransformerCNNEncoder(patch_size=int(model_cfg.get("patch_size", 4)),
                                    max_patches=int(model_cfg.get("max_patches", 1024))).eval()
    projector = MLPProjector(encoder.patch_embed.out_channels, hidden, device="cpu").eval()
    if state is not None:
        encoder.load_state_dict(state["encoder_state"])
        projector.load_state_dict(state["projector_state"])
    return encoder, projector


def prepare(windows: np.ndarray, normalize: str) -> torch.Tensor:
    """[N, steps, channels] as stored -> [N, channels, steps] as the dataset hands it to the model."""
    x = windows.astype(np.float64)
    if normalize == "window":
        mean, std = x.mean(1, keepdims=True), x.std(1, keepdims=True)
        x = (x - mean) / np.where(std > 1e-8, std, 1.0)
    return torch.tensor(x, dtype=torch.float32).permute(0, 2, 1)


def change(t: torch.Tensor, n: int) -> float:
    t = t.reshape(n, -1, *t.shape[1:])
    return float(((t - t.roll(1, 0)).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-12)).mean())


def position_share(t: torch.Tensor) -> float:
    """Share of the variance of tokens ``[inputs, positions, dim]`` that the patch position alone
    explains: 1 when every input gives the same token at a position, 0 when position says nothing."""
    grand = t.mean((0, 1), keepdim=True)
    by_position = t.mean(0, keepdim=True)
    total = float(((t - grand) ** 2).sum())
    return round(float(((by_position - grand) ** 2).sum() * t.size(0)) / max(total, 1e-20), 5)


@torch.no_grad()
def probe(encoder, projector, series: torch.Tensor) -> dict:
    n, channels, steps = series.shape
    flat = series.reshape(n * channels, steps)
    content = encoder.patch_embed(flat.unsqueeze(1)).transpose(1, 2)
    positions = encoder.pos_embed[:, : content.size(1)]
    h = encoder.input_norm(content + positions)
    position = {
        "patch_content_rms": round(float(content.pow(2).mean().sqrt()), 5),
        "position_embedding_rms": round(float(positions.pow(2).mean().sqrt()), 5),
        "variance_explained_by_position": {"encoder input": position_share(h)},
    }
    by_layer = {"patch embedding with positions": change(h, n)}
    for k, layer in enumerate(encoder.encoder.layers):
        h = layer(h)
        by_layer[f"encoder layer {k + 1}"] = change(h, n)
    position["variance_explained_by_position"]["encoder output"] = position_share(h)
    tokens = projector(h)
    position["variance_explained_by_position"]["tokens"] = position_share(tokens)
    t = tokens.reshape(n, channels, *tokens.shape[1:])
    return {
        "position": position,
        "token_change": round(change(tokens, n), 5),
        "cosine": round(float(torch.nn.functional.cosine_similarity(t, t.roll(1, 0), dim=-1).mean()), 5),
        "token_norm": round(float(tokens.norm(dim=-1).mean()), 3),
        "by_layer": {k: round(v, 5) for k, v in by_layer.items()},
    }


@torch.no_grad()
def pooled(encoder, series: torch.Tensor, batch: int = 64) -> np.ndarray:
    out = []
    for k in range(0, len(series), batch):
        x = series[k : k + batch]
        out.append(encoder(x.reshape(-1, x.shape[-1])).mean(1).reshape(len(x), -1).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="omit to report the fresh encoder only")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--windows", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=2048, help="LLM hidden size (Llama-3.2-1B: 2048)")
    ap.add_argument("--trust-checkpoint", action="store_true", help="allow a full pickle load (our own files)")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--linear-probe", action="store_true")
    ap.add_argument("--probe-train-windows", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    torch.manual_seed(0)

    cfg = load_config(args.config, args.set)
    data, normalize = cfg["data"], str(cfg["data"].get("normalize", "window"))
    split = json.loads(Path(data["split"]).read_text())
    if args.remote:
        from efficient_tslm.data.remote import RemoteWindowReader

        reader = RemoteWindowReader()
        read_many = reader.read_many
    else:
        reader = WindowReader(Path(data["root"]) / "time_series_data.h5")

        def read_many(id_tuples):
            return [reader.read(ids) for ids in id_tuples]

    labels = {"train": defaultdict(dict), "test": defaultdict(dict)}
    for side in ("train", "test"):
        for p in read_split_pairs(data["root"], split, side):
            if p.stage == 2 and p.answer.strip():
                labels[side][question_type(p)][p.ids[0]] = p.answer.strip()
    test_windows = sorted({w for d in labels["test"].values() for w in d})
    chosen = test_windows[:: max(1, len(test_windows) // args.windows)][: args.windows]
    series = prepare(np.stack(read_many([(w,) for w in chosen])), normalize)

    state = load_state(args.checkpoint, args.trust_checkpoint) if args.checkpoint else None
    fresh = build(cfg["model"], args.hidden, None)
    report = {"config": cfg["name"], "checkpoint": args.checkpoint, "normalize": normalize,
              "windows": len(chosen), "fresh": probe(*fresh, series)}
    if state is not None:
        trained = build(cfg["model"], args.hidden, state)
        report["trained"] = probe(*trained, series)

    if args.linear_probe:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        warnings.filterwarnings("ignore")
        rng = np.random.default_rng(0)
        use = set(test_windows)
        for d in labels["train"].values():
            ws = sorted(d)
            use |= set(ws if len(ws) <= args.probe_train_windows else rng.choice(ws, args.probe_train_windows, replace=False).tolist())
        windows = sorted(use)
        raw = np.stack(read_many([(w,) for w in windows]))
        x = prepare(raw, normalize)
        feats = {"level": x.mean(-1).numpy(), "stats": np.concatenate([raw.mean(1), raw.std(1)], 1),
                 "fresh": pooled(fresh[0], x)}
        if state is not None:
            feats["trained"] = pooled(trained[0], x)
        row = {w: i for i, w in enumerate(windows)}
        table = {}
        for qt in sorted(labels["train"]):
            wtr = [w for w in labels["train"][qt] if w in row]
            wte = list(labels["test"][qt])
            ytr, yte = [labels["train"][qt][w] for w in wtr], np.array([labels["test"][qt][w] for w in wte])
            entry = {"majority": round(Counter(yte.tolist()).most_common(1)[0][1] / len(yte), 3)}
            for name, f in feats.items():
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
                clf.fit(f[[row[w] for w in wtr]], ytr)
                entry[name] = round(float((clf.predict(f[[row[w] for w in wte]]) == yte).mean()), 3)
            table[qt] = entry
        report["linear_probe"] = table

        # can each channel's own mean and std be read off its tokens? (ridge regression, R^2 on test windows)
        from sklearn.linear_model import Ridge

        train_rows = [row[w] for w in windows if w not in set(test_windows)]
        test_rows = [row[w] for w in test_windows]
        targets = {"mean": raw.mean(1), "std": raw.std(1)}                      # [W, channels]
        stat_probe = {}
        for name in ("fresh", "trained"):
            if name not in feats:
                continue
            per_channel = feats[name].reshape(len(windows), raw.shape[2], -1)    # [W, channels, dim]
            entry = {}
            for target, y in targets.items():
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                reg.fit(per_channel[train_rows].reshape(-1, per_channel.shape[-1]), y[train_rows].ravel())
                entry[f"r2_{target}"] = round(float(reg.score(
                    per_channel[test_rows].reshape(-1, per_channel.shape[-1]), y[test_rows].ravel())), 4)
            stat_probe[name] = entry
        report["statistics_from_tokens"] = stat_probe

    report["env"] = env_info()
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

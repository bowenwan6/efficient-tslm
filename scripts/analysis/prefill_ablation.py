"""Paired, batch-one end-to-end inference ablations on the full history checkpoint."""
import argparse
import json
import random
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from rouge_score.rouge_scorer import RougeScorer

from efficient_tslm.data.enginemt import dataset_from_config, read_split_pairs
from efficient_tslm.eval.flow import SERIES, prompt_kinds
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.eval.select import choose_test_pairs
from efficient_tslm.models import build_model


def prepare(batch, *, original, method, kinds, channels, i):
    embeds, mask = original(batch)
    assert embeds.shape[1] == len(kinds)
    if method == "dense":
        return embeds, mask
    keep = (kinds != SERIES).to(embeds.device)
    for c in channels.unique().tolist():
        if c < 0 or method == "text_only":
            continue
        pos = ((channels == c) & (kinds == SERIES)).nonzero().flatten().to(embeds.device)
        if method == "stride8":
            keep[pos[::8]] = True
        elif method == "random8":
            g = torch.Generator().manual_seed(1009 * i + c)
            keep[pos[torch.randperm(len(pos), generator=g)[:len(pos[::8])]]] = True
        else:
            # One representative per temporal bin: strongest change in projected features.
            h = embeds[0, pos].float()
            delta = torch.cat([h.new_zeros(1), (h[1:] - h[:-1]).norm(dim=-1)])
            pad = (-len(delta)) % 8
            bins = torch.nn.functional.pad(delta, (0, pad), value=-float("inf")).view(-1, 8)
            keep[pos[8 * torch.arange(len(bins), device=h.device) + bins.argmax(1)]] = True
    return embeds[:, keep], mask[:, keep]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-stage", type=int, default=12)
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())["config"]
    cfg["model"]["bf16_compute"] = False
    model = build_model(cfg["model"], "cuda")
    model.load_from_file(str(args.run / "checkpoint.pt"))
    model.set_gradient_checkpointing(False)
    model.eval()
    data = cfg["data"]
    pairs = read_split_pairs(data["root"], json.loads(Path(data["split"]).read_text()), "test")
    chosen = choose_test_pairs(pairs, args.per_stage, args.per_stage, seed=731, stages=[3, 4])
    if args.confirm:
        pilot = choose_test_pairs(pairs, 12, 12, seed=731, stages=[3, 4])
        used = {p.ids for p in pilot}
        eligible = [p for p in pairs if p.ids not in used]
        chosen = choose_test_pairs(eligible, args.per_stage, args.per_stage, seed=179, stages=[3, 4])
    ds = dataset_from_config(chosen, data)
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    original = model.pad_and_apply_batch
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for i, pair in enumerate(chosen):
            sample = ds[i]
            kinds, channels = prompt_kinds(model, sample)
            methods = ["dense", "stride8", "random8", "changes8", "text_only"]
            if args.confirm:
                methods = ["dense", "text_only" if pair.stage == 3 else "stride8"]
            random.Random(i).shuffle(methods)
            for method in methods:
                torch.cuda.synchronize()
                start = time.perf_counter()
                masked = partial(prepare, original=original, method=method, kinds=kinds, channels=channels, i=i)
                with patch.object(model, "pad_and_apply_batch", masked):
                    pred = model.generate_left_padded([sample], max_new_tokens=8 if pair.stage == 3 else 96)[0].strip()
                torch.cuda.synchronize()
                sec = time.perf_counter() - start
                ref = pair.answer.strip()
                score = float(parse_options(pred) == parse_options(ref)) if pair.stage == 3 else scorer.score(ref, pred)["rougeL"].fmeasure
                print(json.dumps(dict(i=i, stage=pair.stage, ids=pair.ids, method=method, pred=pred, reference=ref, score=score, seconds=sec)), file=f, flush=True)


if __name__ == "__main__":
    main()

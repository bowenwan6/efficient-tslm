#!/usr/bin/env python
"""Input embeddings of test questions, built as the fine-tuned model builds them, for SGLang.

    python scripts/export_embeds.py --config configs/train/sp_lora_p60.yaml \
        --checkpoint runs/<run>/checkpoint.pt --predictions runs/<run>/predictions.jsonl \
        --closed 500 --open 200 --out runs/<run>/embeds.pt

The questions come from an evaluate.py run, so the PyTorch answer to each one is known. For
every question the prompt is rebuilt with the text embeddings, the encoder and the projector,
and saved as one bf16 tensor next to the PyTorch answer. The script also times that part per
question (batch 1, CUDA events, after warm-up): the share of time to first token that runs
before the language model.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import EngineMTQADataset, read_split_pairs
from efficient_tslm.eval.select import choose_test_pairs
from efficient_tslm.models import build_model
from efficient_tslm.utils import default_device, env_info


class ModuleTimer:
    """CUDA-event time of every forward call of one module."""

    def __init__(self, module: torch.nn.Module):
        self.spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._start: torch.cuda.Event | None = None
        module.register_forward_pre_hook(self._pre)
        module.register_forward_hook(self._post)

    def _pre(self, module, args):
        self._start = torch.cuda.Event(enable_timing=True)
        self._start.record()

    def _post(self, module, args, output):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.spans.append((self._start, end))

    def take_ms(self) -> float:
        ms = sum(s.elapsed_time(e) for s, e in self.spans)
        self.spans.clear()
        return ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--closed", type=int, default=500)
    ap.add_argument("--open", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    data = cfg["data"]
    device = default_device()
    model = build_model(cfg["model"], device)
    model.load_from_file(args.checkpoint)
    model.set_gradient_checkpointing(False)
    model.eval()

    records = [json.loads(line) for line in Path(args.predictions).open()]
    # the questions of that evaluation, in its order; position in this list identifies a question
    metrics = json.loads((Path(args.predictions).parent / "metrics.json").read_text())
    split = json.loads(Path(data["split"]).read_text())
    asked = choose_test_pairs(read_split_pairs(data["root"], split, "test"),
                              int(metrics["per_stage"]["close"]), int(metrics["per_stage"]["open"]))
    # evaluate.py writes the closed questions first, then the open ones. Files written before the
    # ``index`` field existed are identified by line number, as scripts/compare_runs.py reads them.
    written = [i for kind in ("close", "open") for i, p in enumerate(asked) if p.attribute == kind]
    for line, r in enumerate(records):
        r["position"] = r["index"] if "index" in r else written[line] if line < len(written) else -1
        r.setdefault("index", line)
    if len(asked) != len(records) or any(
        (asked[r["position"]].row, asked[r["position"]].stage, asked[r["position"]].answer.strip())
        != (r["row"], r["stage"], r["reference"]) for r in records
    ):
        raise SystemExit("the predictions file does not match the evaluation order of this split")
    rng = random.Random(0)
    closed = [r for r in records if r["attribute"] == "close"]
    open_ = [r for r in records if r["attribute"] == "open"]
    chosen = rng.sample(closed, min(args.closed, len(closed))) + rng.sample(open_, min(args.open, len(open_)))
    pairs = [asked[r["position"]] for r in chosen]
    use_signal = bool(data.get("use_signal", True))
    ds = EngineMTQADataset(
        pairs, Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal, denoise=data.get("denoise"), eos_token="",
    )

    cuda = torch.cuda.is_available()
    timers = {"encoder": ModuleTimer(model.encoder), "projector": ModuleTimer(model.projector)} if cuda else {}
    items, times = [], {"assemble_ms": [], "encoder_ms": [], "projector_ms": []}
    with torch.inference_mode():
        for i in range(len(ds)):
            sample = ds[i]
            if cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
            embeds, mask = model.pad_and_apply_batch([sample])
            if cuda:
                end.record()
                torch.cuda.synchronize()
                if i >= args.warmup:
                    times["assemble_ms"].append(start.elapsed_time(end))
                    times["encoder_ms"].append(timers["encoder"].take_ms())
                    times["projector_ms"].append(timers["projector"].take_ms())
                else:
                    for t in timers.values():
                        t.take_ms()
            n = int(mask[0].sum())
            r = chosen[i]
            items.append({
                "index": r["index"], "row": r["row"], "stage": r["stage"], "attribute": r["attribute"],
                "reference": r["reference"], "question": pairs[i].question, "hf_prediction": r["prediction"],
                "embeds": embeds[0, :n].to(torch.bfloat16).cpu().contiguous(),
            })
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(ds)}", flush=True)

    def stats(xs: list[float]) -> dict:
        if not xs:
            return {}
        xs = sorted(xs)
        return {"n": len(xs), "median": round(statistics.median(xs), 3),
                "p90": round(xs[int(0.9 * (len(xs) - 1))], 3), "mean": round(statistics.fmean(xs), 3)}

    lengths = [it["embeds"].shape[0] for it in items]
    meta = {
        "config": args.config, "checkpoint": args.checkpoint, "predictions": args.predictions,
        "prompt_tokens": stats([float(x) for x in lengths]),
        "timing_batch1": {k: stats(v) for k, v in times.items()},
        "hidden_size": int(items[0]["embeds"].shape[1]) if items else None,
        "env": env_info(),
    }
    # plain types only (torch.__version__ is a str subclass), so torch.load(weights_only=True) works
    meta = json.loads(json.dumps(meta, default=str))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": items, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["timing_batch1"], indent=2))
    print(f"wrote {out} ({len(items)} prompts, median {meta['prompt_tokens'].get('median')} tokens)")


if __name__ == "__main__":
    main()

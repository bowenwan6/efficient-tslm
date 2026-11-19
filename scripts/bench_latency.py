#!/usr/bin/env python
"""Q2 inference in SGLang: answers from input embeddings, and client-side timing.

The encoder runs in PyTorch (scripts/export_embeds.py writes the prompts as input embeddings
and times that part). SGLang runs the language model. Time to first token is reported in three
parts: building the embeddings, handing them to the server, and the server's prefill.

1. Engine latency per format, with no client in the loop, uses SGLang's own tool:

     python -m sglang.bench_one_batch --model-path <model> --batch-size 1 8 \
         --input-len 1024 5700 --output-len 8 96

2. Answers and client timing against a running server (input embeddings need the radix cache
   off):

     python -m sglang.launch_server --model-path runs/<run>/merged --port 30100 \
         --disable-radix-cache --mem-fraction-static 0.3
     python scripts/bench_latency.py --embeds runs/<run>/embeds.pt \
         --url http://127.0.0.1:30100 --out runs/<run>/sglang

   then compare with the PyTorch answers:

     python scripts/compare_runs.py agreement --ref runs/<run>/predictions.jsonl \
         --other runs/<run>/sglang/predictions.jsonl

``--load-levels 1 8 32`` adds a load test: that many requests in flight, ``--repeats`` passes
after a warm-up, median and p90 of time to first token, time per output token and output
tokens per second, once with the embeddings and once with token ids of the same length.

Runs in the SGLang environment; needs only torch and the standard library (orjson if present).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

try:
    import orjson

    def dumps(payload: dict) -> bytes:
        return orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)

    def as_array(t: torch.Tensor):
        return t.float().numpy()
except ImportError:  # pragma: no cover - plain json fallback

    def dumps(payload: dict) -> bytes:
        return json.dumps(payload).encode()

    def as_array(t: torch.Tensor):
        return t.float().tolist()


def max_new_tokens(item: dict, open_tokens: int) -> int:
    return 8 if item["attribute"] == "close" else open_tokens


def generate(url: str, item: dict, open_tokens: int, stream: bool, timeout: float, as_token_ids: bool = False) -> dict:
    """One /generate request; returns the answer and the client-side times in seconds.

    ``as_token_ids`` sends a prompt of the same length as token ids instead of embeddings (ids
    drawn from a fixed seed): the same work for the model, without an embedding payload."""
    t0 = time.perf_counter()
    if as_token_ids:
        g = torch.Generator().manual_seed(int(item.get("index", 0)))
        prompt = {"input_ids": torch.randint(1000, 20000, (item["embeds"].shape[0],), generator=g).tolist()}
    else:
        prompt = {"input_embeds": as_array(item["embeds"])}
    body = dumps({
        **prompt,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens(item, open_tokens)},
        "stream": stream,
    })
    t_serialized = time.perf_counter()
    req = urllib.request.Request(f"{url}/generate", data=body, headers={"Content-Type": "application/json"})
    out = {"serialize_s": t_serialized - t0, "request_mb": len(body) / 1e6}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not stream:
            result = json.loads(resp.read())
            out.update(text=result["text"], meta=result.get("meta_info", {}),
                       total_s=time.perf_counter() - t_serialized)
            return out
        first, last_chunk = None, None
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            if first is None:
                first = time.perf_counter()
            last_chunk = json.loads(data)
    end = time.perf_counter()
    meta = (last_chunk or {}).get("meta_info", {})
    n_out = int(meta.get("completion_tokens", 0))
    out.update(meta=meta, ttft_s=(first or end) - t_serialized, total_s=end - t_serialized,
               completion_tokens=n_out,
               tpot_s=((end - first) / (n_out - 1)) if first and n_out > 1 else None)
    return out


def stats(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    return {"n": len(xs), "median": round(statistics.median(xs), 5),
            "p90": round(xs[math.ceil(0.9 * len(xs)) - 1], 5), "mean": round(statistics.fmean(xs), 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeds", required=True, help="file written by scripts/export_embeds.py")
    ap.add_argument("--url", default="http://127.0.0.1:30100")
    ap.add_argument("--open-max-new-tokens", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=8, help="parallel requests for the answers")
    ap.add_argument("--timed", type=int, default=50, help="questions per kind timed one at a time")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--load-levels", type=int, nargs="*", default=[], help="requests in flight, e.g. 1 8 32")
    ap.add_argument("--load-requests", type=int, default=64, help="requests per load level and repeat")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--skip-answers", action="store_true", help="timing only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    blob = torch.load(args.embeds, weights_only=True)
    items = blob["items"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) answers: every question, several requests in flight
    records, errors, answers_s = [], 0, 0.0
    if not args.skip_answers:
        def answer(item: dict) -> dict:
            record = {k: item[k] for k in ("index", "row", "stage", "attribute", "reference") if k in item}
            try:
                res = generate(args.url, item, args.open_max_new_tokens, stream=False, timeout=args.timeout)
                record.update(prediction=res["text"].strip(), completion_tokens=res["meta"].get("completion_tokens"))
            except Exception as exc:  # recorded and counted as a failure by compare_runs.py
                record.update(prediction="", error=f"{type(exc).__name__}: {exc}")
            return record

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            records = list(pool.map(answer, items))
        answers_s = time.perf_counter() - t0
        with (out / "predictions.jsonl").open("w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        errors = sum(bool(r.get("error")) for r in records)
        print(f"answers: {len(records)} in {answers_s:.1f} s, {errors} errors", flush=True)

    # 2) timing: one request at a time, streamed, after a short warm-up
    timing = {}
    for kind in ("close", "open"):
        group = [it for it in items if it["attribute"] == kind]
        for it in group[:3]:
            generate(args.url, it, args.open_max_new_tokens, stream=True, timeout=args.timeout)
        runs = [generate(args.url, it, args.open_max_new_tokens, stream=True, timeout=args.timeout)
                for it in group[: args.timed]]
        timing[kind] = {
            "prompt_tokens": stats([float(it["embeds"].shape[0]) for it in group[: args.timed]]),
            "request_mb": stats([r["request_mb"] for r in runs]),
            "serialize_s": stats([r["serialize_s"] for r in runs]),
            "ttft_s": stats([r["ttft_s"] for r in runs]),
            "tpot_s": stats([r["tpot_s"] for r in runs]),
            "total_s": stats([r["total_s"] for r in runs]),
            "completion_tokens": stats([float(r["completion_tokens"]) for r in runs]),
        }
    # 3) under load: a fixed number of requests in flight, embeddings and (same length) token ids
    load = {}
    open_items = [it for it in items if it["attribute"] == "open"] or items
    for level in args.load_levels:
        batch = [open_items[i % len(open_items)] for i in range(args.load_requests)]
        for kind, as_ids in (("input_embeds", False), ("token_ids", True)):
            def one(item, as_ids=as_ids):
                return generate(args.url, item, args.open_max_new_tokens, stream=True, timeout=args.timeout, as_token_ids=as_ids)

            with ThreadPoolExecutor(max_workers=level) as pool:
                list(pool.map(one, batch[: args.warmup]))
            runs, throughput = [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=level) as pool:
                    got = list(pool.map(one, batch))
                wall = time.perf_counter() - t0
                runs += got
                throughput.append(sum(r["completion_tokens"] for r in got) / wall)
            load[f"{level}_{kind}"] = {
                "in_flight": level, "prompt": kind, "requests": len(runs), "repeats": args.repeats,
                "ttft_s": stats([r["ttft_s"] for r in runs]), "tpot_s": stats([r["tpot_s"] for r in runs]),
                "total_s": stats([r["total_s"] for r in runs]), "serialize_s": stats([r["serialize_s"] for r in runs]),
                "output_tokens_per_s": stats(throughput),
            }
            print(f"load {level:3d} {kind:12s} ttft median {load[f'{level}_{kind}']['ttft_s'].get('median')} s, "
                  f"{load[f'{level}_{kind}']['output_tokens_per_s'].get('median')} tok/s", flush=True)

    summary = {"embeds": args.embeds, "url": args.url, "answers": len(records), "errors": errors, "under_load": load,
               "answers_wall_s": round(answers_s, 1), "concurrency": args.concurrency,
               "timing_one_at_a_time": timing, "export_meta": blob.get("meta", {})}
    (out / "timing.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()

"""Does the answer come from attention to the time-series tokens?

Everything here is read at the position that predicts the answer: the last prompt position
(the answer letter is the next token).

* ``attention_shares``  how much of that position's attention goes to the series tokens, per layer
                        and head (A1), with the read-outs that guard against an attention sink;
* ``masked_predictions`` the answer when chosen attention edges are cut in chosen layers (A2 and
                        the layer-by-layer version);
* ``attention_report``  both, compared with the untrained model, judged by the rules file.
"""

from __future__ import annotations

import contextlib
import random
from collections import defaultdict

import numpy as np
import torch

from efficient_tslm.data.computed import CHANCE, LETTERS
from efficient_tslm.eval.flow import CHANNEL_TEXT, PRE, SERIES, prompt_kinds

MASKS = ("none", "series", "text", "text_with_asked_labels", "asked_series", "text_equal_count")


def _backbone(model):
    base = model.llm.get_base_model() if hasattr(model.llm, "get_base_model") else model.llm
    return base, base.model, base.lm_head


def _prompts(model, samples: list[dict]):
    embeds, mask = model.pad_and_apply_batch(samples)
    lengths = mask.sum(1).tolist()
    kinds = [prompt_kinds(model, s) for s in samples]
    for n, (k, _) in zip(lengths, kinds):
        if n != len(k):
            raise ValueError(f"layout has {len(k)} positions, the model built {n}")
    return embeds, lengths, kinds


def additive_mask(lengths: list[int], total: int, blocks: list | None = None, dtype=torch.float32) -> torch.Tensor:
    """[batch, 1, total, total] mask added to the attention scores: causal, no attention to padding,
    and for each sample the (rows, columns) pairs in ``blocks`` cut. A position always sees itself."""
    allowed = torch.tril(torch.ones(total, total, dtype=torch.bool)).repeat(len(lengths), 1, 1)
    for i, n in enumerate(lengths):
        allowed[i, :, n:] = False
        if blocks is not None and blocks[i] is not None:
            rows, cols = blocks[i]
            allowed[i, :n, :n] &= ~(rows[:, None] & cols[None, :])
    allowed |= torch.eye(total, dtype=torch.bool)
    return torch.zeros(len(lengths), 1, total, total, dtype=dtype).masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


def block_columns(kinds: torch.Tensor, channels: torch.Tensor, asked: list[int], mask: str, rng: random.Random,
                  share: float = 0.5) -> torch.Tensor | None:
    """Which prompt positions the text positions may not attend to under ``mask``."""
    series = kinds == SERIES
    is_asked = torch.isin(channels, torch.tensor(asked))
    spare_text = (kinds == PRE) | ((kinds == CHANNEL_TEXT) & ~is_asked)   # not the question, not an asked label

    def draw(pool: torch.Tensor, count: int) -> torch.Tensor:
        cols = torch.zeros_like(pool)
        cols[rng.sample(pool.nonzero().flatten().tolist(), min(count, int(pool.sum())))] = True
        return cols

    if mask == "none":
        return None
    if mask == "series":
        return series
    if mask == "asked_series":
        return series & is_asked
    if mask == "text":
        return draw(spare_text, round(share * int(spare_text.sum())))
    if mask == "text_with_asked_labels":
        pool = (kinds == PRE) | (kinds == CHANNEL_TEXT)
        return draw(pool, round(share * int(pool.sum())))
    if mask == "text_equal_count":
        return draw(spare_text, int((series & is_asked).sum()))
    raise ValueError(mask)


def _like(mask: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
    """The mask on the device and in the dtype of the embeddings; the blocked value is the most
    negative number of that dtype (a float32 minimum is -inf in bf16)."""
    blocked = mask < 0
    return torch.zeros(mask.shape, dtype=embeds.dtype, device=embeds.device).masked_fill(blocked.to(embeds.device), torch.finfo(embeds.dtype).min)


@contextlib.contextmanager
def _layer_masks(backbone, masks: dict[int, torch.Tensor]):
    """Give the decoder layers in ``masks`` their own attention mask for the duration."""
    def swap(mask):
        def hook(module, args, kwargs):
            kwargs["attention_mask"] = mask
            return args, kwargs
        return hook

    handles = [backbone.layers[i].register_forward_pre_hook(swap(m), with_kwargs=True) for i, m in masks.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def _forward(model, embeds, lengths, base_mask, layer_masks=None, attentions: bool = False):
    """Logits at each sample's last prompt position, and the attention maps if asked for."""
    base, backbone, head = _backbone(model)
    implementation = base.config._attn_implementation
    if attentions:
        base.config._attn_implementation = "eager"   # the only one that returns the weights
    try:
        layer_masks = {i: _like(m, embeds) for i, m in (layer_masks or {}).items()}
        with model._compute_context(), _layer_masks(backbone, layer_masks):
            out = backbone(inputs_embeds=embeds, attention_mask=_like(base_mask, embeds), output_attentions=attentions,
                           use_cache=False, return_dict=True)
            rows = torch.arange(len(lengths), device=embeds.device)
            last = out.last_hidden_state[rows, torch.tensor(lengths, device=embeds.device) - 1]
            logits = head(last).float()
    finally:
        base.config._attn_implementation = implementation
    return logits.cpu(), (out.attentions if attentions else None)


def _letters(model, logits: torch.Tensor) -> list[str]:
    words = [model.tokenizer.decode([t]).strip().lower() for t in logits.argmax(-1).tolist()]
    return [w if w in LETTERS and w else "" for w in words]


def masked_predictions(model, jobs: list[tuple[int, dict]], questions: list[dict], mask: str = "none",
                       layers: list[int] | None = None, share: float = 0.5, seed: int = 0, batch_size: int = 16) -> list[dict]:
    """First answer token for every (index, sample) in ``jobs`` with the text positions barred from
    attending to the columns of ``mask`` in ``layers`` (all layers if None)."""
    _, backbone, _ = _backbone(model)
    layers = list(range(len(backbone.layers))) if layers is None else layers
    records = []
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        embeds, lengths, kinds = _prompts(model, [s for _, s in chunk])
        total = embeds.shape[1]
        base = additive_mask(lengths, total)
        blocks, hidden = [], []
        for (i, _), (k, ch) in zip(chunk, kinds):
            cols = block_columns(k, ch, questions[i]["channels"], mask, random.Random(f"{seed}-{i}"), share)
            blocks.append(None if cols is None else (k != SERIES, cols))
            hidden.append(0 if cols is None else int(cols.sum()))
        cut = additive_mask(lengths, total, blocks) if mask != "none" else base
        logits, _ = _forward(model, embeds, lengths, base, {i: cut for i in layers} if mask != "none" else None)
        for (i, s), pred, n in zip(chunk, _letters(model, logits), hidden):
            records.append({"index": i, "type": s["type"], "reference": s["reference"], "prediction": pred, "hidden_tokens": n})
    return records


def accuracy(records: list[dict]) -> dict:
    out = {}
    groups = defaultdict(list)
    for r in records:
        groups[r["type"]].append(r)
        groups["pooled"].append(r)
    for kind, rs in sorted(groups.items()):
        out[kind] = {"questions": len(rs), "accuracy": round(sum(r["prediction"] == r["reference"] for r in rs) / len(rs), 4),
                     "chance": round(sum(CHANCE[r["type"]] for r in rs) / len(rs), 4)}
    return out


def attention_shares(model, jobs: list[tuple[int, dict]], questions: list[dict], batch_size: int = 8) -> dict:
    """Per question, from the last prompt position: the attention given to the series tokens.

    ``per_question`` rows: ``plain`` (share on all series tokens, mean over layers and heads),
    ``no_first`` (first token left out, rest renormalised), ``no_top`` (the question's most-attended
    series token left out), ``asked_share`` (part of the series attention on the asked channels)
    and ``uniform_share`` (what an even spread over the series tokens would give).
    ``layer_head`` is the mean ``plain`` share per layer and head, ``distribution`` each question's
    attention over the series tokens (mean over layers and heads, summing to 1)."""
    rows, distributions, layer_head = [], {}, None
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        embeds, lengths, kinds = _prompts(model, [s for _, s in chunk])
        _, attn = _forward(model, embeds, lengths, additive_mask(lengths, embeds.shape[1]), attentions=True)
        for b, ((i, s), n, (k, ch)) in enumerate(zip(chunk, lengths, kinds)):
            a = torch.stack([layer[b, :, n - 1, :n] for layer in attn]).float().cpu()   # [layers, heads, n]
            series = k == SERIES
            on_series = a[:, :, series]                                              # [layers, heads, series tokens]
            share = on_series.sum(-1)
            mean_map = on_series.mean((0, 1))
            top = int(mean_map.argmax())
            asked = torch.isin(ch[series], torch.tensor(questions[i]["channels"]))
            layer_head = share if layer_head is None else layer_head + share
            rows.append({
                "index": i, "window": questions[i]["window"], "type": s["type"],
                "plain": float(share.mean()),
                "no_first": float((share / (1 - a[:, :, 0]).clamp_min(1e-6)).mean()),
                "no_top": float((share - on_series[:, :, top]).mean()),
                "asked_share": float(mean_map[asked].sum() / mean_map.sum().clamp_min(1e-12)),
                "uniform_share": float(asked.float().mean()),
            })
            distributions[i] = (mean_map / mean_map.sum().clamp_min(1e-12)).numpy()
    return {"per_question": rows, "layer_head": (layer_head / len(rows)).tolist(), "distribution": distributions}


def paired_bootstrap(trained: list[float], initial: list[float], samples: int = 10000, interval: float = 0.95, seed: int = 0) -> dict:
    """Mean of the per-question difference trained - initial, with a bootstrap interval."""
    diff = np.asarray(trained) - np.asarray(initial)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(1)
    lo, hi = np.quantile(means, [(1 - interval) / 2, (1 + interval) / 2])
    return {"trained": round(float(np.mean(trained)), 4), "initial": round(float(np.mean(initial)), 4),
            "difference": round(float(diff.mean()), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}


def same_window_distance(shares: dict) -> dict:
    """Total-variation distance between the series-attention distributions of two different
    questions about the same window (0: identical, 1: disjoint), over all such pairs."""
    by_window = defaultdict(list)
    for r in shares["per_question"]:
        by_window[r["window"]].append(r["index"])
    dist = shares["distribution"]
    values = [0.5 * float(np.abs(dist[a] - dist[b]).sum())
              for idx in by_window.values() for k, a in enumerate(idx) for b in idx[k + 1:] if len(dist[a]) == len(dist[b])]
    return {"pairs": len(values), "mean_tv_distance": round(float(np.mean(values)), 4) if values else None}


def attention_report(model, initial_model, jobs: list[tuple[int, dict]], questions: list[dict], rules: dict,
                     batch_size: int = 16, log=print) -> dict:
    """A1, A2, the sink checks and the layer-by-layer mask for ``model``; ``initial_model`` is the
    same model before training, or its ``attention_shares`` on the same jobs (so that the two
    models need not be in memory together)."""
    main, rep = rules["main"], rules["report"]
    out: dict = {}

    initial = initial_model if isinstance(initial_model, dict) else attention_shares(initial_model, jobs, questions)
    trained = attention_shares(model, jobs, questions)
    a1 = {key: paired_bootstrap([r[key] for r in trained["per_question"]], [r[key] for r in initial["per_question"]],
                                main["A1_bootstrap_samples"], main["A1_interval"]) for key in ("plain", "no_first", "no_top")}
    a1["pass"] = all(v["low"] > 0 for v in a1.values())
    a1["by_type"] = {kind: paired_bootstrap([r["plain"] for r in trained["per_question"] if r["type"] == kind],
                                            [r["plain"] for r in initial["per_question"] if r["type"] == kind],
                                            main["A1_bootstrap_samples"], main["A1_interval"])
                     for kind in sorted({r["type"] for r in trained["per_question"]})}
    a1["layer_head_trained"] = [[round(v, 4) for v in row] for row in trained["layer_head"]]
    a1["layer_head_initial"] = [[round(v, 4) for v in row] for row in initial["layer_head"]]
    out["A1"] = a1
    log(f"A1 {a1['plain']} pass={a1['pass']}")

    def lift(shares):
        rows = shares["per_question"]
        return {"asked_share": round(float(np.mean([r["asked_share"] for r in rows])), 4),
                "uniform_share": round(float(np.mean([r["uniform_share"] for r in rows])), 4)}

    asked = paired_bootstrap([r["asked_share"] for r in trained["per_question"]], [r["asked_share"] for r in initial["per_question"]],
                             main["A1_bootstrap_samples"], main["A1_interval"])
    sink = {"asked_share_trained_minus_initial": asked, "same_window_trained": same_window_distance(trained), "same_window_initial": same_window_distance(initial),
            "asked_channels_trained": lift(trained), "asked_channels_initial": lift(initial)}
    tv = sink["same_window_trained"]["mean_tv_distance"]
    sink["same_whatever_is_asked"] = tv is not None and tv < rep["sink_tv_distance"]
    out["sink"] = sink
    log(f"sink {sink}")

    kept: dict = {}

    def run(mask, layers=None, seed=0):
        records = masked_predictions(model, jobs, questions, mask, layers, main["A2_control_share"], seed, batch_size)
        if layers is None and seed == 0:
            kept[mask] = {r["index"]: r["prediction"] == r["reference"] for r in records}
        return accuracy(records)

    def mean_of_draws(mask):
        runs = [run(mask, seed=d) for d in range(main["A2_control_draws"])]
        return {k: {**runs[0][k], "accuracy": round(float(np.mean([r[k]["accuracy"] for r in runs])), 4)} for k in runs[0]}

    a2 = {"unmasked": run("none"), "series_masked": run("series"), "text_control": mean_of_draws("text"),
          "text_control_with_asked_labels": mean_of_draws("text_with_asked_labels"),
          "asked_series_masked": run("asked_series"), "text_equal_count": mean_of_draws("text_equal_count")}
    base, cut, control = (a2[k]["pooled"]["accuracy"] for k in ("unmasked", "series_masked", "text_control"))
    chance = a2["unmasked"]["pooled"]["chance"]
    a2["drop_series"], a2["drop_control"] = round(base - cut, 4), round(base - control, 4)
    a2["falls_to_chance"] = cut <= chance + main["A2_chance_band"]
    a2["control_clearly_smaller"] = base - control <= main["A2_control_ratio"] * (base - cut)
    a2["pass"] = bool(base > chance + main["A2_chance_band"] and a2["falls_to_chance"] and a2["control_clearly_smaller"])
    out["A2"] = a2
    log(f"A2 unmasked {base} series-masked {cut} control {control} pass={a2['pass']}")

    _, backbone, _ = _backbone(model)
    n_layers = len(backbone.layers)
    size = max(1, n_layers // rep["layer_segments"])
    layers = {}
    for first in range(0, n_layers, size):
        segment = list(range(first, min(first + size, n_layers)))
        others = [i for i in range(n_layers) if i not in segment]
        layers[f"{segment[0]}-{segment[-1]}"] = {
            "masked_only_here": run("series", segment)["pooled"]["accuracy"],
            "masked_everywhere_else": run("series", others)["pooled"]["accuracy"],
        }
        log(f"layers {segment[0]}-{segment[-1]}: {layers[f'{segment[0]}-{segment[-1]}']}")
    out["layers"] = {"unmasked": base, "masked_in_all": cut, "segments": layers}
    out["per_question"] = [{"index": r["index"], "type": r["type"], "asked_share": round(r["asked_share"], 5),
                            "correct": kept["none"][r["index"]], "correct_asked_series_masked": kept["asked_series"][r["index"]]}
                           for r in trained["per_question"]]
    return out

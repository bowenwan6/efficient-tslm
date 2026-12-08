"""Intervene on projected series tokens after the encoder, keeping RoPE positions fixed."""
import argparse
import json
from pathlib import Path

import torch

from efficient_tslm.data.enginemt import dataset_from_config, read_split_pairs
from efficient_tslm.eval.flow import SERIES, prompt_kinds
from efficient_tslm.eval.metrics import parse_options
from efficient_tslm.eval.select import choose_test_pairs
from efficient_tslm.models import build_model


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=96)
    ap.add_argument("--single", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())["config"]
    cfg["model"]["bf16_compute"] = False
    model = build_model(cfg["model"], "cuda")
    model.load_from_file(str(args.run / "checkpoint.pt"))
    model.set_gradient_checkpointing(False)
    model.eval()
    data = cfg["data"]
    pairs = read_split_pairs(data["root"], json.loads(Path(data["split"]).read_text()), "test")
    if args.single:
        discovery = choose_test_pairs(pairs, 96, 0, seed=183, stages=[3])
        histories = {p.ids for p in discovery}
        pairs = [p for p in pairs if p.ids not in histories]
    pairs = choose_test_pairs(pairs, args.count, 0, seed=195 if args.single else 183, stages=[3])
    ds = dataset_from_config(pairs, data)
    gen = model.llm.generation_config
    eos = gen.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    with args.out.open("x") as f:
        for i, pair in enumerate(pairs):
            sample = ds[i]
            x, real = model.pad_and_apply_batch([sample])
            kinds, ch = prompt_kinds(model, sample)
            series = kinds == SERIES
            assert series.sum() == 330 and len(kinds) == x.shape[1] and real.all()
            cycle = torch.full_like(ch, -1)
            cycle[series] = torch.arange(10).repeat(33)
            masks = {"dense": torch.zeros_like(series), "all": series}
            for c in range(33):
                masks[f"channel_{c+1}"] = series & (ch == c)
            for t in range(10):
                masks[f"cycle_{t+1}"] = cycle == t
            g = torch.Generator().manual_seed(193 + i)
            idx = series.nonzero().flatten()[torch.randperm(330, generator=g)]
            for n in (10, 33):
                mask = torch.zeros_like(series)
                mask[idx[:n]] = True
                masks[f"random_{n}"] = mask
            if args.single:
                masks = {k: masks[k] for k in ("dense", "all", "channel_1", "channel_2", "channel_3", "random_10")}
                for c in range(3):
                    for t in range(10):
                        masks[f"ch{c+1}_cycle{t+1}"] = (ch == c) & (cycle == t)
                random_one = torch.zeros_like(series)
                random_one[idx[0]] = True
                masks["random_1"] = random_one
            outputs = {}
            for start in range(0, len(masks), 12):
                names = list(masks)[start:start+12]
                b = len(names)
                mask = (~torch.stack([masks[k] for k in names])).long().to(x.device)
                pos = torch.arange(x.shape[1], device=x.device)[None].expand(b, -1)
                out = model.llm(inputs_embeds=x.expand(b,-1,-1), attention_mask=mask,
                                position_ids=pos, use_cache=True, logits_to_keep=1)
                emitted = []
                for step in range(8):
                    token = out.logits[:, -1].argmax(-1, keepdim=True)
                    emitted.append(token)
                    if step == 7:
                        break
                    mask = torch.cat([mask, torch.ones_like(token)], 1)
                    out = model.llm(input_ids=token, past_key_values=out.past_key_values,
                                    position_ids=pos[:, -1:] + step + 1, attention_mask=mask,
                                    use_cache=True, logits_to_keep=1)
                for name, ids in zip(names, torch.cat(emitted,1).tolist(), strict=True):
                    end = next((j for j,v in enumerate(ids) if v in eos), len(ids))
                    outputs[name] = model.tokenizer.decode(ids[:end], skip_special_tokens=True).strip()
            if i < 3:
                ref = model.generate_left_padded([sample], max_new_tokens=8)[0].strip()
                assert parse_options(ref) == parse_options(outputs["dense"]), (ref, outputs["dense"])
            print(json.dumps(dict(ids=pair.ids, question=pair.question, ref=pair.answer, pred=outputs)), file=f, flush=True)


if __name__ == "__main__":
    main()

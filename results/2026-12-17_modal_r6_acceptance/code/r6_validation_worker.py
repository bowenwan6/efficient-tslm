"""Run R6 held-out validation and targeted attention diagnostics inside the eval image."""

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
from benchmark_lora_merge import CORE_CONDITIONS, EXTRA_CONDITIONS, load_arm, score_fields
from efficient_tslm.data.computed import load_computed
from efficient_tslm.eval.attention import (
    accuracy,
    attention_shares,
    masked_predictions,
    paired_bootstrap,
)
from efficient_tslm.eval.computed import condition_samples, load_rules, run_conditions, summarize
from efficient_tslm.models import build_model
from efficient_tslm.utils import env_info, seed_everything, write_json
from peft import LoraConfig, PeftType, TaskType
from peft.tuners.lora.config import LoraRuntimeConfig

CHECKPOINTS = Path("/epochs")
BANK = "/inputs/validation.json"


def model_for(epoch, settings):
    path = CHECKPOINTS / f"epoch-{epoch:02d}.pt"
    with torch.serialization.safe_globals([LoraConfig, LoraRuntimeConfig, PeftType, TaskType]):
        weights = torch.load(path, map_location="cpu", weights_only=True)
    return load_arm(settings, weights, merge=False)


def save_predictions(path, predictions):
    with path.open("w") as stream:
        for row in predictions:
            stream.write(json.dumps(row) + "\n")


def validate_epoch(epoch, settings, data, output):
    dataset = load_computed(data, "test")
    model = model_for(epoch, settings)
    print(f"Epoch {epoch}, {len(dataset)} validation questions", flush=True)
    conditions = CORE_CONDITIONS + EXTRA_CONDITIONS
    predictions = run_conditions(
        model, dataset, conditions, batch_size=8, seed=0,
        log=lambda line: print(f"Epoch {epoch} {line}", flush=True),
    )
    save_predictions(output / "predictions.jsonl", predictions)
    saved = json.loads((CHECKPOINTS / f"epoch-{epoch:02d}.json").read_text())
    summary = {
        "epoch": epoch,
        "saved_validation_loss": saved["validation_loss"],
        "saved_quality": saved["quality"],
        "quality": summarize(predictions),
        "env": env_info(),
    }
    write_json(output / "validation.json", summary)
    print(json.dumps(score_fields(summary["quality"], conditions)), flush=True)


@torch.no_grad()
def diagnostics(settings, data, seed, output):
    dataset = load_computed(data, "test")
    indices = sorted(random.Random(0).sample(range(len(dataset)), 256))
    jobs = condition_samples(dataset, indices, "own")
    rules = load_rules("/opt/tslm/configs/eval/computed_rules.yaml")["main"]

    # The release has no step-zero weights. Rebuild the training initialization and fit
    # the bypass statistics on the same seed-controlled training examples as the runner.
    seed_everything(seed)
    initial_model = build_model(settings, "cuda")
    train = load_computed(data, "train", eos_token=initial_model.get_eos_token())
    fit = random.Random(seed).sample(range(len(train)), min(256, len(train)))
    initial_model.fit_level_statistics([train[i] for i in fit])
    initial_model.eval()
    initial = attention_shares(initial_model, jobs, dataset.questions, batch_size=4)["per_question"]
    write_json(output / "initial-attention.json", initial)
    del initial_model, train
    gc.collect()
    torch.cuda.empty_cache()

    for epoch in (11, 12):
        print(f"Epoch {epoch} A1 / A2 on {len(jobs)} validation questions", flush=True)
        model = model_for(epoch, settings)
        shares = attention_shares(model, jobs, dataset.questions, batch_size=4)["per_question"]
        a1 = {}
        for key in ("plain", "no_first", "no_top", "asked_share"):
            a1[key] = paired_bootstrap(
                [r[key] for r in shares], [r[key] for r in initial],
                rules["A1_bootstrap_samples"], rules["A1_interval"],
            )
        a1["pass"] = all(a1[k]["low"] > 0 for k in ("plain", "no_first", "no_top"))
        a1["asked_uniform_share"] = float(np.mean([r["uniform_share"] for r in shares]))
        outputs = {}
        masks = [("none", 0), ("series", 0), ("asked_series", 0)]
        masks.extend((mask, draw) for mask in ("text", "text_equal_count")
                     for draw in range(rules["A2_control_draws"]))
        for mask, draw in masks:
            print(f"Epoch {epoch} mask {mask} draw {draw}", flush=True)
            predictions = masked_predictions(
                model, jobs, dataset.questions, mask, seed=draw,
                share=rules["A2_control_share"], batch_size=8,
            )
            label = f"{mask}-{draw}"
            save_predictions(output / f"epoch-{epoch}-{label}.jsonl", predictions)
            outputs[label] = accuracy(predictions)
        base = outputs["none-0"]["pooled"]
        cut = outputs["series-0"]["pooled"]["accuracy"]
        target = outputs["asked_series-0"]["pooled"]["accuracy"]
        control, equal = (
            float(np.mean([outputs[f"{mask}-{i}"]["pooled"]["accuracy"]
                           for i in range(rules["A2_control_draws"])]))
            for mask in ("text", "text_equal_count")
        )
        drop = base["accuracy"] - cut
        a2 = {
            "unmasked": base["accuracy"], "chance": base["chance"], "series_masked": cut,
            "text_control": control, "target_masked": target, "equal_count_text_control": equal,
            "pass": (
                base["accuracy"] > base["chance"] + rules["A2_chance_band"]
                and cut <= base["chance"] + rules["A2_chance_band"]
                and base["accuracy"] - control <= rules["A2_control_ratio"] * drop
            ),
        }
        write_json(output / f"epoch-{epoch}-attention.json", {
            "n": len(jobs), "A1": a1, "A2": a2, "per_question": shares, "mask_accuracy": outputs,
            "initial_reference": "reconstructed from training seed and train-only bypass fit",
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((CHECKPOINTS / "run-config.json").read_text())["config"]
    settings = dict(
        cfg["model"], llm_id="/r6/model", attn="sdpa",
        gradient_checkpointing=False, encoder_checkpointing=False,
    )
    data = dict(cfg["data"], root="/r6/raw", questions=BANK)
    if args.stage == "attention":
        diagnostics(settings, data, cfg["train"]["seed"], args.output)
    else:
        validate_epoch(int(args.stage), settings, data, args.output)


if __name__ == "__main__":
    main()

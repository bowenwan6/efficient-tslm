#!/usr/bin/env python
"""Train and evaluate the CPU stand-in (models/standin.py) on the computed questions.

    python scripts/analysis/standin_computed.py train    --questions Q.json --out RUN [--level-bypass] [--no-signal]
    python scripts/analysis/standin_computed.py evaluate --questions Q.json --out RUN [--control RUN0/metrics.json]
    python scripts/analysis/standin_computed.py compare  --out RUN_A --against RUN_B     # B minus A, rules file

``compare`` works on any two evaluation folders with predictions.jsonl, attention_rows.jsonl and
metrics.json (also those of scripts/evaluate_computed.py); ``--section`` picks the rules.
``--section quant_runs`` compares a quantized evaluation (``--against``) with the same model
unquantized (``--out``) and needs predictions.jsonl only.

``train`` keeps the initial weights (init.pt), the weights with the lowest loss on held-out
training windows (best.pt) and the last ones. It stops by the rule in
configs/eval/computed_rules.yaml. ``evaluate`` runs every condition, the attention checks against
init.pt, and the verdict. The stand-in is a small Llama trained from scratch, not the 1B model.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from efficient_tslm.data.computed import ComputedQADataset
from efficient_tslm.eval.attention import attention_report
from efficient_tslm.eval.computed import (
    CONDITIONS,
    compare_arms,
    compare_quantized,
    condition_samples,
    load_rules,
    run_conditions,
    summarize,
    verdict,
)
from efficient_tslm.models.bypass import CONDITION_CHANNELS, ConditionModel
from efficient_tslm.models.standin import build_standin, standin_texts


def state(model) -> dict:
    return {"encoder": model.encoder.state_dict(), "projector": model.projector.state_dict(), "llm": model.llm.state_dict()}


def load_state(model, path: Path) -> None:
    saved = torch.load(path, map_location="cpu")
    model.encoder.load_state_dict(saved["encoder"])
    model.projector.load_state_dict(saved["projector"])
    model.llm.load_state_dict(saved["llm"])


def build(args, bank, run: dict | None = None):
    run = run or {"level_bypass": args.level_bypass, "seed": args.seed, "condition": args.condition}
    condition = ConditionModel.load(run["condition"]) if run.get("condition") else None
    return build_standin(standin_texts(bank), level_bypass=run["level_bypass"] or condition is not None, condition=condition,
                         seed=run["seed"], device=args.device)


@torch.no_grad()
def mean_loss(model, dataset, batch_size: int) -> float:
    model.eval()
    losses = [float(model.compute_loss([dataset[i] for i in range(s, min(s + batch_size, len(dataset)))]))
              for s in range(0, len(dataset), batch_size)]
    model.train()
    return sum(losses) / len(losses)


def train(args) -> None:
    rule = load_rules()["training"]
    hours = min(args.max_hours or rule["max_hours"], rule["max_hours"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stored = json.loads(Path(args.questions).read_text())
    bank = stored["bank"]
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = build(args, bank)

    windows = sorted({q["window"] for q in stored["train"]})
    held = set(random.Random(123).sample(windows, len(windows) // 20))
    h5 = None if args.no_signal else Path(args.root) / "time_series_data.h5"
    eos = model.tokenizer.eos_token
    fit = ComputedQADataset([q for q in stored["train"] if q["window"] not in held], bank, h5, use_signal=not args.no_signal, eos_token=eos)
    val_questions = [q for q in stored["train"] if q["window"] in held]
    val = ComputedQADataset(random.Random(1).sample(val_questions, min(480, len(val_questions))), bank, h5,
                            use_signal=not args.no_signal, eos_token=eos)
    if hasattr(model.projector, "level"):   # standardise the bypass inputs on training questions only
        model.fit_level_statistics([fit[i] for i in random.Random(2).sample(range(len(fit)), 256)])
    torch.save(state(model), out / "init.pt")
    loader = DataLoader(fit, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=list, drop_last=True)
    groups = [{"params": list(model.encoder.parameters()), "lr": 2e-4}, {"params": list(model.projector.parameters()), "lr": 2e-4},
              {"params": list(model.llm.parameters()), "lr": args.lr}]
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    run = {"level_bypass": hasattr(model.projector, "level"), "condition": args.condition, "seed": args.seed, "device": args.device,
           "use_signal": not args.no_signal, "questions": str(args.questions),
           "train_questions": len(fit), "validation_questions": len(val), "parameters": sum(p.numel() for p in params),
           "batch_size": args.batch_size, "rule": rule, "max_hours": hours}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps(run), flush=True)

    log = (out / "train_log.jsonl").open("w")
    start, step, losses, best_window, best_step, best_val, reason = time.time(), 0, [], float("inf"), 0, float("inf"), None
    model.train()
    while reason is None:
        for batch in loader:
            loss = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(float(loss))
            elapsed = time.time() - start
            if step % 50 == 0:
                row = {"step": step, "loss": round(sum(losses[-50:]) / 50, 4), "minutes": round(elapsed / 60, 1),
                       "samples_per_s": round(step * args.batch_size / elapsed, 2)}
                if step % 500 == 0:
                    row["loss_1000"] = round(sum(losses[-1000:]) / len(losses[-1000:]), 4)
                    row["validation_loss"] = round(mean_loss(model, val, 32), 4)
                    if row["validation_loss"] < best_val:
                        best_val = row["validation_loss"]
                        torch.save(state(model), out / "best.pt")
                        row["saved"] = True
                    torch.save(state(model), out / "last.pt")
                    if row["loss_1000"] < best_window - rule["min_gain"]:
                        best_window, best_step = row["loss_1000"], step
                    elif not args.max_steps and step >= rule["min_steps"] and step - best_step >= rule["patience_steps"]:
                        reason = f"training loss has not improved by {rule['min_gain']} for {step - best_step} steps"
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(row, flush=True)
            if reason is None and (elapsed / 3600 > hours or (args.max_steps and step >= args.max_steps)):
                reason = "time limit reached, loss still improving" if elapsed / 3600 > hours else "step limit"
            if reason:
                break
    torch.save(state(model), out / "last.pt")
    if not (out / "best.pt").exists():
        torch.save(state(model), out / "best.pt")
    done = {"steps": step, "stopped_because": reason, "train_minutes": round((time.time() - start) / 60, 1),
            "best_validation_loss": None if best_val == float("inf") else best_val,
            "samples_per_s": round(step * args.batch_size / (time.time() - start), 2)}
    (out / "run.json").write_text(json.dumps({**run, **done}, indent=1) + "\n")
    print(json.dumps(done), flush=True)


def evaluate(args) -> None:
    out = Path(args.out)
    run = json.loads((out / "run.json").read_text())
    stored = json.loads(Path(args.questions).read_text())
    bank, rules = stored["bank"], load_rules()
    h5 = Path(args.root) / "time_series_data.h5" if run["use_signal"] else None
    test = ComputedQADataset(stored["test"], bank, h5, use_signal=run["use_signal"])
    model = build(args, bank, run).eval()
    load_state(model, out / args.checkpoint)
    log = lambda m: print(m, flush=True)  # noqa: E731

    records = run_conditions(model, test, CONDITIONS, 32, args.limit, log=log)
    summary = summarize(records)
    result = {"checkpoint": args.checkpoint, "run": run, "summary": summary}
    attention = None
    if run["use_signal"] and not args.no_attention:
        initial = build(args, bank, run).eval()
        load_state(initial, out / "init.pt")
        indices = list(range(len(test)))
        if args.limit and args.limit < len(indices):
            indices = sorted(random.Random(0).sample(indices, args.limit))
        jobs = condition_samples(test, indices, "own")
        attention = attention_report(model, initial, jobs, test.questions, rules, log=log)
        generated = {r["index"]: r["prediction"] for r in records if r["condition"] == "own"}
        attention["first_token_matches_generation"] = attention["A2"]["unmasked"]["pooled"]["accuracy"] == summary["own"]["pooled"]["accuracy"] and len(generated) == len(jobs)
        with (out / "attention_rows.jsonl").open("w") as f:
            for row in attention.pop("per_question"):
                f.write(json.dumps(row) + "\n")
        result["attention"] = attention
    control = json.loads(Path(args.control).read_text())["summary"] if args.control else None
    result["question_only"] = control
    result["verdict"] = verdict(summary, control, attention, rules)
    (out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    with (out / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"summary": summary, "verdict": result["verdict"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("train", "evaluate", "compare"))
    ap.add_argument("--root", default="data/raw/enginemt")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--against", default=None, help="compare: the run directory of arm B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-signal", action="store_true", help="train on the questions alone (the control of rule R1)")
    ap.add_argument("--level-bypass", action="store_true")
    ap.add_argument("--condition", default=None, help="a fitted condition model: adds the residual to the bypass")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="train for exactly this many steps (no early stop)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda; the model and its numbers are the same either way")
    ap.add_argument("--section", default="residual_experiment", help="compare: the rules section in configs/eval/computed_rules.yaml")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--control", default=None, help="metrics.json of the question-only run, for rule R1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-attention", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "compare":
        if args.section in ("quant_runs", "cookbook"):   # accuracy lost by B against A, predictions only
            result = compare_quantized(args.out, args.against, section=args.section)
        else:
            result = compare_arms(args.out, args.against, condition_channels=CONDITION_CHANNELS, section=args.section)
        (Path(args.against) / "comparison_with_A.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
    else:
        train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()

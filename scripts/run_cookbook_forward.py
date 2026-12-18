#!/usr/bin/env python3
"""Run the six greedy cookbook comparisons and revalidate the retained stack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cookbook_forward import (
    ARMS,
    ROOT,
    SWITCHES,
    load_config,
    run_arm,
    wait_for_idle_gpu,
    write_json,
    write_yaml,
)
from cookbook_forward_gate import evaluate, numerical, performance, prediction_keys, read_json

QUESTIONS = "data/computed/computed_v3.json"


def gpu_environment(gpu: int) -> dict:
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=wait_for_idle_gpu(gpu), ETSLM_DEVICE="cuda",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    return env


def command(script: str, *args: object, log: Path, env: dict | None = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        proc = subprocess.run([sys.executable, "-u", f"scripts/{script}.py", *map(str, args)],
                              cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return proc.returncode


def validation_split(output: Path) -> None:
    from efficient_tslm.data.computed import TYPES, make_questions, split_blocks, window_features
    from efficient_tslm.data.enginemt import WindowReader

    source = ROOT / QUESTIONS
    official = read_json(source)
    windows = official["windows"]["train"]
    ranges = official["report"]["engine_blocks"]["ranges"]
    blocks = [[w for w in windows if start <= w <= stop] for start, stop, _, side in ranges if side == "train"]
    training, held = split_blocks(blocks, 0.2, seed=0)
    training_set, held_set = set(training), set(held)
    assert training_set | held_set == set(windows) and not training_set & held_set
    assert not (training_set | held_set) & set(official["windows"]["test"])
    reader = WindowReader(ROOT / "data/raw/enginemt/time_series_data.h5")
    features = {w: window_features(reader.read((w,))) for w in held}
    train = [q for q in official["train"] if q["window"] in training_set]
    validation = make_questions(features, official["bank"], dict.fromkeys(TYPES, 1), seed=1)
    assert train and validation
    write_json(output, {
        "bank": official["bank"], "train": train, "test": validation,
        "windows": {"train": training, "test": held}, "seed": 0,
        "split": "Cookbook v3 training engines split into training and validation",
    })
    write_json(output.with_suffix(".manifest.json"), {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "train_questions": len(train), "validation_questions": len(validation),
        "official_test_questions": len(official["test"]), "steps": len(train) // 8,
        "held_engine_blocks": [[block[0], block[-1]] for block in blocks if block[0] in held_set],
        "bank": "Frozen cookbook v3 question definitions",
    })


def parity(trial: Path, gpu: int) -> None:
    for attempt in (1, 2):
        out = trial / f"parity-{attempt}"
        command("check_grads", "--config", trial / "parity.yaml", "--length", 600, "--out", out,
                log=trial / f"parity-{attempt}.log", env=gpu_environment(gpu))
        files = list(out.glob("*_grads.csv"))
        if len(files) == 1:
            shutil.copyfile(files[0], trial / "parity.csv")
            if numerical(trial, read_json(trial / "plan.json")["optimization"])["status"] == "pass":
                return
    if not (trial / "parity.csv").exists():
        (trial / "parity.csv").write_text("run,compared_with\n")


def archive_attempt(folder: Path, paths: list[Path]) -> None:
    present = [p for p in paths if p.exists() or p.is_symlink()]
    if present:
        archive = Path(tempfile.mkdtemp(prefix="interrupted-", dir=folder))
        for path in present:
            path.rename(archive / path.name)


def profile(trial: Path, kind: str, gpu: int, *, resume: bool = False) -> None:
    log = trial / f"{kind}.log"
    if resume:
        folder = trial / kind
        result_path = folder / "performance.json"
        if result_path.exists():
            result = read_json(result_path)
            if all(arm in result for arm in ARMS) and result["gpu"] == gpu:
                return
        wait_for_idle_gpu(gpu)
        archive_attempt(folder, [folder / arm for arm in ARMS] + [result_path, log])
    rc = command("cookbook_forward", "run", "--out", trial, "--profile", kind, "--gpu", gpu, "--execute",
                 "--wait-for-gpu", log=log)
    if rc:
        detail = log.read_text().strip().splitlines()
        raise RuntimeError(f"{kind} profile exited {rc}: {detail[-1] if detail else 'empty log'}. See {log}")


def quality_arm(config_path: Path, output: Path, gpu: int) -> tuple[Path | None, str | None]:
    rc = command("train", "--config", config_path, "--out", output, log=output / "train.log",
                 env=gpu_environment(gpu))
    checkpoints = list(output.glob("*/checkpoint.pt"))
    if rc or len(checkpoints) != 1:
        return None, f"training exited {rc} or produced no unique checkpoint; see {output / 'train.log'}"
    checkpoint = checkpoints[0]
    rc = command("evaluate_computed", "--config", config_path, "--checkpoint", checkpoint,
                 "--conditions", "own", "far", "--batch-size", 8, "--out", output / "eval",
                 log=output / "eval.log", env=gpu_environment(gpu))
    if rc:
        return None, f"own/far evaluation exited {rc}; see {output / 'eval.log'}"
    return checkpoint, None


def quality_config_id(path: Path) -> str:
    cfg = load_config(path)
    cfg.pop("name")
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def reusable_quality_checkpoint(config: Path, output: Path) -> Path | None:
    checkpoints = list(output.glob("*/checkpoint.pt"))
    metrics, predictions = (output / "eval" / name for name in ("metrics.json", "predictions.jsonl"))
    if len(checkpoints) != 1 or not metrics.is_file() or not predictions.is_file():
        return None
    checkpoint = checkpoints[0]
    summary, snapshot = (checkpoint.with_name(name) for name in ("summary.json", "config.json"))
    if not summary.is_file() or not snapshot.is_file():
        return None
    actual = read_json(snapshot)["config"]
    expected = load_config(config)
    for settings in (actual, expected):
        settings.pop("name")
    report = read_json(summary)
    if actual != expected or not 0 < report["steps"] == report["schedule_steps"]:
        return None
    if Path(read_json(metrics)["checkpoint"]).resolve() != checkpoint.resolve():
        return None
    return checkpoint.resolve()


def run_quality(configs: dict, outputs: dict, gpus: tuple[int, int], cache: dict, *,
                resume: bool = False) -> tuple[dict, dict]:
    checkpoints, errors = {}, {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {}
        for arm, gpu in zip(ARMS, gpus):
            key = quality_config_id(configs[arm])
            output = outputs[arm]
            existing = reusable_quality_checkpoint(configs[arm], output) if resume else None
            if existing:
                cache[key] = checkpoints[arm] = existing
                continue
            if resume:
                archive_attempt(output.parent, [output])
            if key in cache:
                checkpoints[arm] = cache[key]
                output.symlink_to(cache[key].parent.parent, target_is_directory=True)
            else:
                futures[arm] = executor.submit(quality_arm, configs[arm], outputs[arm], gpu)
        for arm, future in futures.items():
            checkpoint, error = future.result()
            if error:
                errors[arm] = error
            else:
                checkpoints[arm] = checkpoint
                cache[quality_config_id(configs[arm])] = checkpoint
    return checkpoints, errors


def final_profile(top: Path, kind: str, gpu: int, base: Path, retained: Path | None) -> dict:
    folder = top / kind
    folder.mkdir()
    sources = {"R0": base, "retained": retained}
    first = load_config(sources["R0"] / kind / "parent.yaml")
    second = load_config(sources["retained"] / kind / "candidate.yaml") if retained is not None else first
    result = {"gpu": gpu, "gpu_uuid": wait_for_idle_gpu(gpu),
              "micro_batch": first["train"]["batch_size"]}
    for arm, cfg in (("R0", first), ("retained", second)):
        write_yaml(folder / f"{arm}.yaml", cfg)
        tr = cfg["train"]
        result[arm] = run_arm(folder, arm, gpu_environment(gpu), steps=tr["max_steps"],
                              log_every=tr["log_every"], probe_samples=tr["probe_samples"])
        write_json(folder / "performance.json", result)
    return result


def final_eval(config: Path, checkpoint: Path, out: Path, gpu: int) -> dict:
    rc = command("evaluate_computed", "--config", config, "--checkpoint", checkpoint,
                 "--conditions", "own", "far", "swap", "--asked-mask", "--batch-size", 8,
                 "--set", f"data.questions={QUESTIONS}", "--out", out, log=out / "eval.log",
                 env=gpu_environment(gpu))
    if rc:
        raise RuntimeError(f"Final evaluation exited {rc}; see {out / 'eval.log'}")
    return read_json(out / "metrics.json")


def final_comparison(ref: Path, stack: Path) -> dict:
    from efficient_tslm.eval.computed import _paired, compare_quantized

    if prediction_keys(ref / "predictions.jsonl") != prediction_keys(stack / "predictions.jsonl"):
        raise ValueError("Final evaluation question sets do not match")
    compared = compare_quantized(ref, stack, section="cookbook")

    def swap(path: Path) -> dict:
        records = map(json.loads, (path / "predictions.jsonl").open())
        return {
            row["index"]: (row["window"], row["reference"], row["own_reference"],
                           float(row["prediction"] == row["reference"]))
            for row in records if row["condition"] == "swap" and row["reference"] != row["own_reference"]
        }

    def masked(path: Path) -> dict:
        records = map(json.loads, (path / "attention_rows.jsonl").open())
        return {row["index"]: float(row["correct"]) - float(row["correct_asked_series_masked"])
                for row in records}

    left, right = swap(ref), swap(stack)
    if {i: v[:3] for i, v in left.items()} != {i: v[:3] for i, v in right.items()}:
        raise ValueError("Final swap question sets do not match")
    compared["swap_follow"] = _paired([right[i][3] for i in left], [left[i][3] for i in left])
    left, right = masked(ref), masked(stack)
    if left.keys() != right.keys():
        raise ValueError("Final attention mask question sets do not match")
    compared["asked_channel_mask_drop"] = _paired([right[i] for i in left], [left[i] for i in left])
    return compared


def wait_for_first_profile(top: Path) -> None:
    for profile_name in ("controlled", "target"):
        path = top / f"{profile_name}.exit"
        deadline = time.monotonic() + 1800
        while not path.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"First {profile_name} profile has no exit marker; see {top}")
            time.sleep(10)
        if int(path.read_text()):
            raise RuntimeError(f"First {profile_name} profile failed; see {top / f'{profile_name}.log'}")


def completed_screening(top: Path, model: str, validation: Path) -> tuple[list, dict]:
    reports = read_json(top / "screening.json")["trials"]
    order = list(SWITCHES)
    if [report["optimization"] for report in reports] != order[:len(reports)]:
        raise ValueError("Saved decisions are not a prefix of the screening order")
    if not validation.is_file():
        raise FileNotFoundError(validation)
    cache = {}
    for i, report in enumerate(reports, 1):
        quality = top / f"{i:02d}-{report['optimization']}" / "quality"
        for arm in ARMS:
            config = quality / f"{arm}.yaml"
            settings = load_config(config)
            if settings["model"]["llm_id"] != model or settings["data"]["questions"] != str(validation):
                raise ValueError("Resume requires the original model and validation split")
            checkpoint = reusable_quality_checkpoint(config, quality / arm)
            if checkpoint:
                cache[quality_config_id(config)] = checkpoint
    return reports, cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", nargs=2, required=True, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adopt-first-profile", action="store_true")
    mode.add_argument("--resume", action="store_true", help="Reuse prior decisions and completed measurements")
    args = parser.parse_args()
    if args.gpus[0] == args.gpus[1]:
        parser.error("Select two distinct physical GPUs")
    top = args.out.resolve()
    top.mkdir(parents=True, exist_ok=True)
    validation = top / "validation.json"
    gpus = tuple(args.gpus)
    base = top / "01-sdpa"
    reports, cache = completed_screening(top, args.model, validation) if args.resume else ([], {})
    if not args.resume:
        validation_split(validation)
    kept = [report["optimization"] for report in reports if report["verdict"] == "pass"]
    source_parent = next((Path(report["next_parent"]) for report in reversed(reports)
                          if report["verdict"] == "pass"), None)
    retained = source_parent.parent.parent if source_parent else None
    if reports:
        print(f"Reusing {len(reports)} decisions and {len(cache)} evaluated checkpoints", flush=True)
    for i, optimization in enumerate(SWITCHES, 1):
        if i <= len(reports):
            continue
        trial = top / f"{i:02d}-{optimization}"
        print(f"Screening {optimization}, current stack: {kept}", flush=True)
        if i == 1 and args.adopt_first_profile:
            wait_for_first_profile(top)
        else:
            adopting = args.resume and (trial / "plan.json").exists()
            if adopting:
                plan = read_json(trial / "plan.json")
                cfg = load_config(trial / "quality/parent.yaml")
                original_parent = Path(plan["source_parent"])
                if (plan["optimization"] != optimization or cfg["model"]["llm_id"] != args.model
                        or cfg["data"]["questions"] != str(validation)
                        or (source_parent is not None and original_parent != source_parent)
                        or (source_parent is None and original_parent.name != "r0_fixed_tslm.yaml")):
                    raise ValueError(f"Interrupted trial does not match the saved screening state: {trial}")
            else:
                parent_args = ["--parent", source_parent] if source_parent else []
                rc = command("cookbook_forward", "plan", "--out", trial, "--model", args.model,
                             "--optimization", optimization, "--micro-batch", 4,
                             "--validation-questions", validation, *parent_args, log=top / f"plan-{i}.log")
                if rc:
                    raise RuntimeError(f"Planning {optimization} failed; see {top / f'plan-{i}.log'}")
            if not adopting or numerical(trial, optimization)["status"] == "pending":
                parity(trial, gpus[1])
            if numerical(trial, optimization)["status"] == "pass":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    controlled_job = pool.submit(profile, trial, "controlled", gpus[0], resume=adopting)
                    target_job = pool.submit(profile, trial, "target", gpus[1], resume=adopting)
                    controlled_job.result()
                    target_job.result()
        number = numerical(trial, optimization)
        if i == 1 and number["status"] != "pass":
            parity(trial, gpus[1])
            number = numerical(trial, optimization)
        resource = performance(trial)
        errors = {}
        if number["status"] == resource["status"] == "pass":
            print(f"{optimization} meets numerical and resource gates; starting quality", flush=True)
            configs = {arm: trial / "quality" / f"{arm}.yaml" for arm in ARMS}
            outputs = {arm: trial / "quality" / arm for arm in ARMS}
            _, errors = run_quality(configs, outputs, gpus, cache, resume=args.resume)
        report = evaluate(trial)
        if errors:
            report["gate"]["quality"] = {"status": "unclear", "reason": "; ".join(
                f"{arm}: {detail}" for arm, detail in errors.items())}
            report["verdict"] = "unclear"
            report["next_parent"] = str(trial / "controlled/parent.yaml")
        if report["verdict"] == "pending":
            report["verdict"] = "unclear"
        write_json(trial / "gate.json", report)
        reports.append(report)
        if report["verdict"] == "pass":
            kept.append(optimization)
            retained = trial
            source_parent = Path(report["next_parent"])
        write_json(top / "screening.json", {"kept": kept, "trials": reports})
        print(f"{optimization}: {report['verdict']}", flush=True)

    outputs = top / "final"
    outputs.mkdir()
    print(f"Revalidating retained stack: {kept}", flush=True)
    configs = {"R0": base / "quality/parent.yaml",
               "retained": retained / "quality/candidate.yaml" if kept else base / "quality/parent.yaml"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        controlled_job = pool.submit(final_profile, outputs, "controlled", gpus[0], base, retained)
        target_job = pool.submit(final_profile, outputs, "target", gpus[1], base, retained)
        controlled, target = controlled_job.result(), target_job.result()
    for name, config in configs.items():
        key = quality_config_id(config)
        if key not in cache:
            ckpt, error = quality_arm(config, outputs / f"{name}-quality", gpus[0])
            if error:
                raise RuntimeError(error)
            cache[key] = ckpt
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {name: pool.submit(final_eval, config, cache[quality_config_id(config)],
                                     outputs / name, gpu)
                   for (name, config), gpu in zip(configs.items(), gpus)}
        metrics = {name: future.result() for name, future in futures.items()}
    comparison = final_comparison(outputs / "R0", outputs / "retained")
    write_json(outputs / "result.json", {
        "kept": kept, "controlled": controlled, "target": target, "comparison": comparison,
        "metrics": {name: {"summary": met["summary"], "mask": met["asked_mask"]}
                    for name, met in metrics.items()},
    })
    print(f"Completed {outputs / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()

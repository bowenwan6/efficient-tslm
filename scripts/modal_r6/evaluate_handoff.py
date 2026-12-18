"""Evaluate the same exported epoch on a single NVIDIA GPU."""

import argparse
import json
from pathlib import Path

import torch
from runner import formal_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if torch.version.cuda is None or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one NVIDIA GPU with BF16 support using CUDA_VISIBLE_DEVICES.")
    cfg = json.loads((args.run / "run-config.json").read_text())["config"]
    cfg["model"]["llm_id"] = str(args.model.resolve(strict=True))
    raw = args.data_root.resolve(strict=True)
    if not (raw / "time_series_data.h5").is_file():
        raise FileNotFoundError(raw / "time_series_data.h5")
    cfg["data"]["root"] = str(raw)
    formal_evaluation(cfg, args.run, args.epoch, args.questions.resolve(strict=True), args.out, lambda: None)


if __name__ == "__main__":
    main()

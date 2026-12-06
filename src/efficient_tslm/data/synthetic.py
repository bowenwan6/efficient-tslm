"""Synthetic inputs for memory measurements; no dataset download needed.

``simulation_sample`` reproduces OpenTSLM's SimulationQADataset, which the OpenTSLM paper used
for its memory table (Table 11): ``num_series`` random series of ``length`` points, each
with a "mean / std" sentence. ``enginemt_like_sample`` has the EngineMT-QA shape (33 channels)
with a chosen length per channel, so the time-series token count is 33 * length / patch_size.
``enginemt_history_sample`` is a stage-3 EngineMT question over a 10-cycle history, built by
data/enginemt.py itself from random windows, so its text is the real prompt (Technique 4 inputs).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from efficient_tslm.data.enginemt import (
    CYCLES_PER_HISTORY,
    NUM_CHANNELS,
    WINDOW_STEPS,
    EngineMTQADataset,
    QAPair,
)

HISTORY_QUESTION = ("Based on the sensor signals of these ten operating cycles, which component is most likely to "
                    "fail first? Options: a) fan b) high-pressure compressor c) low-pressure turbine")


def _series(rng: np.random.Generator, length: int) -> tuple[np.ndarray, float, float]:
    raw = rng.standard_normal(length).astype(np.float32)
    mean, std = float(raw.mean()), max(float(raw.std(ddof=1)), 1e-6)
    return (raw - mean) / std, mean, std


def _pad_to_patch(series: list[np.ndarray], patch_size: int) -> torch.Tensor:
    length = max(len(s) for s in series)
    padded_len = -(-length // patch_size) * patch_size
    out = np.zeros((len(series), padded_len), dtype=np.float32)
    for i, s in enumerate(series):
        out[i, : len(s)] = s
    return torch.from_numpy(out)


def simulation_sample(
    num_series: int, length: int, eos_token: str, patch_size: int = 4, seed: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    series, texts = [], []
    for _ in range(num_series):
        s, mean, std = _series(rng, length)
        series.append(s)
        texts.append(f"This is a time series with mean {mean:.4f} and std {std:.4f}.")
    return {
        "pre_prompt": (
            f"You are given different time series. All have the same length of {length} data "
            "points. What is the pattern of the time series?"
        ),
        "time_series_text": texts,
        "time_series": _pad_to_patch(series, patch_size),
        "post_prompt": "Predict the pattern of the time series. Answer:",
        "answer": "This is a random pattern." + eos_token,
    }


def enginemt_like_sample(
    length: int,
    eos_token: str,
    channels: int = NUM_CHANNELS,
    patch_size: int = 4,
    answer_words: int = 40,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    series, texts = [], []
    for c in range(channels):
        s, mean, std = _series(rng, length)
        series.append(s)
        texts.append(f"Channel {c + 1}, mean {mean:.4f}, std {std:.4f}:")
    answer = " ".join(["The engine signal shows a steady rise in temperature."] * (answer_words // 8 or 1))
    return {
        "pre_prompt": (
            f"The following are sensor signals from one turbofan engine: {channels} channels, "
            f"{length} time steps each."
        ),
        "time_series_text": texts,
        "time_series": _pad_to_patch(series, patch_size),
        "post_prompt": "What is the trend of the engine signal over this window?\nAnswer:",
        "answer": answer + eos_token,
    }


def enginemt_history_sample(
    history_steps: int, eos_token: str, seed: int = 0, question: str = HISTORY_QUESTION, answer: str = "b"
) -> dict:
    """A stage-3 question over a 10-cycle history: ``history_steps`` steps of every cycle, so
    10 x ``history_steps`` per channel (600: the whole history). The windows are random, written to
    a temporary HDF5 file (10 x 600 x 33 floats, 0.8 MB) and read back by ``EngineMTQADataset``,
    so the header, the channel lines and the question are the prompt the model is trained on."""
    windows = np.random.default_rng(seed).normal(size=(CYCLES_PER_HISTORY, WINDOW_STEPS, NUM_CHANNELS))
    pair = QAPair(row=0, ids=tuple(range(1, CYCLES_PER_HISTORY + 1)), stage=3, attribute="close",
                  question=question, answer=answer)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "time_series_data.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("seq_data", data=windows.astype(np.float32))
        dataset = EngineMTQADataset([pair], path, history_steps=history_steps, eos_token=eos_token)
        sample = dataset[0]
        del dataset  # closes the file before the folder goes
    return sample

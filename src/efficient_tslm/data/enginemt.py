"""EngineMT-QA (ITFormer, ICML 2025) as OpenTSLM-SoftPrompt samples.

Hugging Face dataset ``pandalin98/EngineMT-QA``:

* ``time_series_data.h5``: ``seq_data`` (118921, 600, 33) float64; window id ``i`` is row
  ``i - 1`` (``data_ID`` holds 1..118921, see ITFormer's channel audit for issue #23).
* ``train_qa.jsonl`` / ``test_qa.jsonl``: one line per window, or per 10-window engine
  history, with several question/answer turns. Each question has a ``stage`` (1-4) and an
  ``attribute`` (``open`` or ``close``).

Stages 3-4 refer to ten windows. Like ITFormer (``dataset/dataset.py``) we keep the first 60
steps of each and concatenate them into one 600-step input by default; ``history_steps_per_cycle``
keeps more of every window (600: the whole history, 6,000 steps per channel).
"""

from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from efficient_tslm.data.denoise import wavelet_denoise

REPO_ID = "pandalin98/EngineMT-QA"
REVISION = "ea2051a15512212976c22c1a075ec549c7d48eef"
FILES = ("train_qa.jsonl", "test_qa.jsonl", "time_series_data.h5")
NUM_CHANNELS = 33
WINDOW_STEPS = 600
CYCLES_PER_HISTORY = 10
STAGES = {1: "understanding", 2: "perception", 3: "reasoning", 4: "decision"}


@dataclass(frozen=True)
class QAPair:
    row: int  # line number in the jsonl file
    ids: tuple[int, ...]  # window ids, 1-based
    stage: int
    attribute: str  # "open" or "close"
    question: str
    answer: str


def read_rows(path: str | Path) -> list[tuple[int, ...]]:
    """Window ids of every jsonl line, in file order."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                ids = json.loads(line)["id"]
                rows.append((int(ids),) if isinstance(ids, str) else tuple(int(i) for i in ids))
    return rows


def read_pairs(path: str | Path, rows: set[int] | None = None) -> list[QAPair]:
    pairs = []
    with open(path) as f:
        row = -1
        for line in f:
            if not line.strip():
                continue
            row += 1
            if rows is not None and row not in rows:
                continue
            rec = json.loads(line)
            ids = rec["id"]
            ids = (int(ids),) if isinstance(ids, str) else tuple(int(i) for i in ids)
            conv = rec["conversations"]
            for i in range(0, len(conv) - 1, 2):
                q, a = conv[i], conv[i + 1]
                pairs.append(
                    QAPair(row, ids, int(q.get("stage", 0)), q.get("attribute", ""), q["value"], a["value"])
                )
    return pairs


def read_split_pairs(root: str | Path, split: dict, side: str) -> list[QAPair]:
    """QA pairs of one side ("train" or "test") of a split from scripts/make_clean_split.py.

    Split line indices are pooled: train_qa.jsonl lines first, then test_qa.jsonl lines.
    """
    root, n_train = Path(root), int(split["num_train_lines"])
    wanted = set(split[f"{side}_rows"])
    train = read_pairs(root / "train_qa.jsonl", {i for i in wanted if i < n_train})
    test = read_pairs(root / "test_qa.jsonl", {i - n_train for i in wanted if i >= n_train})
    return train + [replace(p, row=p.row + n_train) for p in test]


def clean_question(text: str) -> str:
    text = text.replace("<ts>", "")
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


class WindowReader:
    """Lazy HDF5 access that survives DataLoader worker forks."""

    def __init__(self, h5_path: str | Path):
        self.h5_path = str(h5_path)
        self._file = None
        self._pid = None

    def __getstate__(self):
        return {"h5_path": self.h5_path, "_file": None, "_pid": None}

    def _seq(self):
        if self._file is None or self._pid != os.getpid():
            self._file = h5py.File(self.h5_path, "r")
            self._pid = os.getpid()
        return self._file["seq_data"]

    def read(self, ids: tuple[int, ...], steps_per_cycle: int = WINDOW_STEPS // CYCLES_PER_HISTORY) -> np.ndarray:
        """One window ``[600, 33]``, or the first ``steps_per_cycle`` steps of each window of a history, in order."""
        seq = self._seq()
        if len(ids) == 1:
            return np.asarray(seq[ids[0] - 1], dtype=np.float32)
        return np.concatenate([np.asarray(seq[i - 1, :steps_per_cycle]) for i in ids]).astype(np.float32)


class EngineMTQADataset(Dataset):
    """Samples in the dict format that OpenTSLMSP.compute_loss / generate expect.

    ``stats_text`` writes each channel's mean and std into its label, as OpenTSLM does;
    ``normalize="window"`` z-scores each channel over the input window (OpenTSLM), ``"none"``
    passes the values as stored (EngineMT-QA's signals are already standardised over the
    dataset). Without the text and without per-window scaling, level and shape both reach the
    model only through the time-series tokens.

    ``stats_text_dropout`` hides the statistics text for that share of the samples (chosen by a
    hash of the question, so a sample is always shown the same way): the model still sees the
    text for the rest, but cannot rely on it. Meant for training with ``normalize="none"``.

    ``stats_text_mismatch`` shows, for that share of the samples, the statistics of *another*
    sample of the same stage instead of the sample's own. The answer still belongs to the series,
    so the text is sometimes wrong and the series never is.
    """

    def __init__(
        self,
        pairs: list[QAPair],
        h5_path: str | Path | None = None,
        *,
        use_signal: bool = True,
        denoise: dict | None = None,
        eos_token: str = "",
        stats_text: bool = True,
        normalize: str = "window",
        stats_text_dropout: float = 0.0,
        stats_text_mismatch: float = 0.0,
        seed: int = 0,
        history_steps: int = WINDOW_STEPS // CYCLES_PER_HISTORY,
    ):
        if use_signal and h5_path is None:
            raise ValueError("h5_path is required when use_signal is True")
        if normalize not in ("window", "none"):
            raise ValueError(f"normalize must be 'window' or 'none', got {normalize!r}")
        self.pairs = pairs
        self.reader = WindowReader(h5_path) if use_signal else None
        self.use_signal = use_signal
        self.denoise = denoise
        self.eos_token = eos_token
        self.stats_text = stats_text
        self.normalize = normalize
        if not 0.0 <= stats_text_dropout <= 1.0:
            raise ValueError("stats_text_dropout must be between 0 and 1")
        if not 0.0 <= stats_text_mismatch <= 1.0 or stats_text_dropout + stats_text_mismatch > 1.0:
            raise ValueError("stats_text_mismatch must be between 0 and 1, and at most 1 together with the dropout")
        self.stats_text_dropout = stats_text_dropout
        self.stats_text_mismatch = stats_text_mismatch
        self.seed = seed
        if not 1 <= history_steps <= WINDOW_STEPS:
            raise ValueError(f"history_steps must be between 1 and {WINDOW_STEPS}")
        self.history_steps = history_steps
        self._by_stage: dict[int, list[int]] = {}
        if stats_text_mismatch > 0:
            for i, pair in enumerate(pairs):
                self._by_stage.setdefault(pair.stage, []).append(i)

    def _unit(self, pair: QAPair) -> float:
        key = f"{self.seed}|{pair.row}|{pair.stage}|{pair.question}".encode()
        return zlib.crc32(key) / 2**32

    def shows_stats_text(self, pair: QAPair) -> bool:
        """Whether this sample's prompt states the per-channel mean and std."""
        if not self.stats_text:
            return False
        return self._unit(pair) >= self.stats_text_dropout

    def stats_donor(self, idx: int) -> int | None:
        """Index of the sample whose statistics this sample's text shows instead of its own, or None."""
        pair = self.pairs[idx]
        u = self._unit(pair)
        if not (self.stats_text and self.stats_text_dropout <= u < self.stats_text_dropout + self.stats_text_mismatch):
            return None
        pool = self._by_stage[pair.stage]
        for step in range(1, len(pool)):
            donor = pool[(zlib.crc32(f"{self.seed}|donor|{idx}".encode()) + step) % len(pool)]
            if self.pairs[donor].ids != pair.ids:
                return donor
        return None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p = self.pairs[idx]
        history = len(p.ids) > 1
        if history:
            header = (
                f"The following are sensor signals from one turbofan engine: {NUM_CHANNELS} channels "
                f"covering {CYCLES_PER_HISTORY} operating cycles, "
                f"{self.history_steps} time steps from each."
            )
        else:
            header = (
                f"The following are sensor signals from one turbofan engine during one cycle: "
                f"{NUM_CHANNELS} channels, {WINDOW_STEPS} time steps each."
            )
        reference = p.answer.strip()
        sample = {
            "pre_prompt": header,
            "time_series_text": [],
            "time_series": [],
            "post_prompt": f"{clean_question(p.question)}\nAnswer:",
            "answer": reference + self.eos_token,
            "reference": reference,
            "stage": p.stage,
            "attribute": p.attribute,
            "row": p.row,
        }
        if not self.use_signal:
            return sample

        window = self.reader.read(p.ids, self.history_steps)  # [600, 33], or [10 x history_steps, 33]
        if self.denoise:
            seg = self.history_steps if history else None
            window = wavelet_denoise(window, segment_len=seg, **self.denoise)
        series, texts = [], []
        with_stats = self.shows_stats_text(p)
        donor = self.stats_donor(idx) if with_stats and self.stats_text_mismatch > 0 else None
        shown = self.reader.read(self.pairs[donor].ids, self.history_steps) if donor is not None else window
        sample["stats_text_shown"] = with_stats
        sample["stats_text_own"] = donor is None
        for c in range(window.shape[1]):
            s = window[:, c].astype(np.float64)
            mean, std = float(s.mean()), float(s.std())
            if self.normalize == "window":
                s = (s - mean) / std if std > 1e-8 else s - mean
            series.append(s)
            if donor is not None:
                mean, std = float(shown[:, c].mean()), float(shown[:, c].std())
            texts.append(f"Channel {c + 1}, mean {mean:.4f}, std {std:.4f}:" if with_stats else f"Channel {c + 1}:")
        sample["time_series_text"] = texts
        sample["time_series"] = torch.as_tensor(np.stack(series), dtype=torch.float32)
        return sample


def dataset_from_config(
    pairs: list[QAPair], data: dict, eos_token: str = "", train: bool = False, seed: int = 0
) -> EngineMTQADataset:
    """The dataset a ``data:`` config section describes (signal file, denoising, prompt options).
    ``stats_text_dropout`` and ``stats_text_mismatch`` apply to training data only; evaluation shows the text or not as
    ``stats_text`` says."""
    if data.get("task", "qa") == "computed":  # questions with answers computed from the series
        from efficient_tslm.data.computed import load_computed

        # data.mix_others_share changes training samples only (data/computed.py)
        mix = float(data.get("mix_others_share", 0.0)) if train else 0.0
        return load_computed(data, "train" if train else "test", eos_token, mix_others_share=mix, seed=seed)
    use_signal = bool(data.get("use_signal", True))
    return EngineMTQADataset(
        pairs, Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal, denoise=data.get("denoise"), eos_token=eos_token,
        stats_text=bool(data.get("stats_text", True)), normalize=str(data.get("normalize", "window")),
        stats_text_dropout=float(data.get("stats_text_dropout", 0.0)) if train else 0.0,
        stats_text_mismatch=float(data.get("stats_text_mismatch", 0.0)) if train else 0.0, seed=seed,
        history_steps=int(data.get("history_steps_per_cycle") or WINDOW_STEPS // CYCLES_PER_HISTORY),
    )


def collate(batch: list[dict]) -> list[dict]:
    """OpenTSLMSP takes a list of sample dicts; every EngineMT input is 600 steps (histories:
    10 x ``history_steps_per_cycle``)."""
    return batch

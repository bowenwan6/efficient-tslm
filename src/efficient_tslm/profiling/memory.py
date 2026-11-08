"""Peak memory and step time of training steps.

Peak memory follows OpenTSLM's own script (evaluation/memory/get_memory_use.py):
``torch.cuda.max_memory_reserved`` and ``max_memory_allocated`` after the steps, in GiB. The
paper's Table 11 plots the reserved value. Step time is the median wall time of the measured
steps (forward, backward, optimizer step), after the warm-up steps.
"""

from __future__ import annotations

import gc
import math
import statistics
import time
from dataclasses import asdict, dataclass

import torch

from efficient_tslm.utils import GIB


@dataclass
class StepStats:
    status: str  # "ok", "oom" or "error"
    peak_allocated_gib: float
    peak_reserved_gib: float
    step_ms: float
    last_loss: float
    error: str = ""
    losses: str = ""  # every step's loss, ';'-separated, warm-up included

    def as_dict(self) -> dict:
        return asdict(self)


def count_tokens(model, batch: list[dict]) -> dict[str, int]:
    """Time-series tokens (patches) and text tokens, as the model will see them."""
    tok = model.tokenizer
    text = 0
    for s in batch:
        pieces = [s["pre_prompt"], *s["time_series_text"], s["post_prompt"], s["answer"]]
        text += sum(len(tok(p).input_ids) for p in pieces)
    ts = sum(len(row) // model.patch_size for s in batch for row in s["time_series"])
    return {"ts_tokens": ts, "text_tokens": text, "total_tokens": ts + text}


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_steps(model, batch, optimizer, warmup: int, steps: int) -> StepStats:
    cuda = torch.cuda.is_available() and str(getattr(model, "device", "cpu")).startswith("cuda")
    _free_cuda()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times: list[float] = []
    losses: list[float] = []
    loss_value, status, error = math.nan, "ok", ""
    try:
        for i in range(warmup + steps):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(batch)
            loss.backward()
            optimizer.step()
            if cuda:
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - t0)
            loss_value = float(loss.detach())
            losses.append(loss_value)
            del loss
    except torch.OutOfMemoryError as exc:
        status, error = "oom", str(exc).splitlines()[0][:200]
    except RuntimeError as exc:  # e.g. sequence longer than the encoder's position table
        status, error = "error", str(exc).splitlines()[0][:200]
    optimizer.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.synchronize()
        alloc = torch.cuda.max_memory_allocated() / GIB
        reserved = torch.cuda.max_memory_reserved() / GIB
    else:
        alloc = reserved = -1.0
    _free_cuda()
    step_ms = statistics.median(times) * 1000 if times else math.nan
    return StepStats(status, round(alloc, 3), round(reserved, 3), round(step_ms, 1), loss_value, error,
                     ";".join(f"{v:.6f}" for v in losses))

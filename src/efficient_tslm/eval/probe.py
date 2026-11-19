"""A cheap check that the time-series tokens still depend on the input series."""

from __future__ import annotations

import torch


@torch.no_grad()
def token_change(model, series: torch.Tensor) -> float:
    """How much the time-series tokens change when a channel's series is replaced by the same
    channel of another sample: mean over channels and positions of |t - t'| / |t|.

    ``series`` is [samples, channels, steps] as the dataset prepares it. A freshly initialised
    encoder gives about 0.5; a value near 0 means the encoder ignores its input, and the
    language model then cannot use the series whatever it does with the tokens.
    """
    if hasattr(model, "token_change"):  # a model without encoder + projector brings its own
        return model.token_change(series)
    n, c, length = series.shape
    tokens = model.projector(model.encoder(series.reshape(n * c, length).to(model.device))).float()
    tokens = tokens.reshape(n, c, *tokens.shape[1:])
    diff = (tokens - tokens.roll(1, 0)).norm(dim=-1) / tokens.norm(dim=-1).clamp_min(1e-12)
    return float(diff.mean())

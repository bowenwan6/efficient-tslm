"""A linear path around the encoder for what the encoder drops, and the operating-condition residual.

``LevelBypass`` adds to every time-series token a linear map of a few numbers computed from the
token's own patch of the input: its mean and standard deviation, and optionally the mean and
standard deviation of the patch's residual against ``ConditionModel``. The numbers are
standardised with statistics of the training set before the linear layer. The layer starts at
zero, so a model with the bypass starts out identical to the model without it.

``ConditionModel`` predicts every channel from the operating-condition channels (altitude, Mach
number, throttle angle, inlet temperature) one time step at a time. It is fitted on training
windows only and then frozen. The residual, measured minus predicted, is the part of a channel
that the flight condition does not explain.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

# EngineMT-QA does not publish its channel names. The order below is N-CMAPSS's file order
# (W, X_s, X_v); it is inferred from which channels move together and is checked by
# scripts/fit_condition_model.py, not confirmed by the dataset's authors.
CONDITION_CHANNELS = (0, 1, 2, 3)   # alt, Mach, TRA, T2


class ConditionModel(nn.Module):
    """channel values = f(condition channels) per time step; a small MLP with fixed scaling."""

    def __init__(self, n_channels: int = 33, condition_channels: tuple[int, ...] = CONDITION_CHANNELS, hidden: int = 64):
        super().__init__()
        k = len(condition_channels)
        self.register_buffer("channels", torch.tensor(condition_channels, dtype=torch.long))
        self.register_buffer("in_center", torch.zeros(k))
        self.register_buffer("in_scale", torch.ones(k))
        self.register_buffer("out_center", torch.zeros(n_channels))
        self.register_buffer("out_scale", torch.ones(n_channels))
        self.net = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_channels))
        self.hidden = hidden

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        """Predicted values for ``series`` [..., channels, steps]. The condition channels are returned as measured."""
        w = series.index_select(-2, self.channels).transpose(-1, -2)              # [..., steps, k]
        predicted = self.net((w - self.in_center) / self.in_scale) * self.out_scale + self.out_center
        predicted = predicted.transpose(-1, -2).clone()
        predicted.index_copy_(-2, self.channels, series.index_select(-2, self.channels))
        return predicted

    def residual(self, series: torch.Tensor) -> torch.Tensor:
        return series - self(series)

    @classmethod
    def fit(cls, windows: np.ndarray, *, condition_channels: tuple[int, ...] = CONDITION_CHANNELS, hidden: int = 64,
            steps: int = 3000, batch: int = 4096, every: int = 10, seed: int = 0) -> ConditionModel:
        """Least-squares fit on ``windows`` [n, steps, channels] (training windows only). Every
        ``every``-th time step is used; steps that are zero in all channels (padding) are left out."""
        torch.manual_seed(seed)
        rows = torch.as_tensor(windows[:, ::every].reshape(-1, windows.shape[-1]), dtype=torch.float32)
        rows = rows[(rows != 0).any(dim=1)]
        model = cls(rows.shape[1], condition_channels, hidden)
        x = rows[:, list(condition_channels)]
        model.in_center.copy_(x.mean(0))
        model.in_scale.copy_(x.std(0).clamp_min(1e-6))
        model.out_center.copy_(rows.mean(0))
        model.out_scale.copy_(rows.std(0).clamp_min(1e-6))
        x, y = (x - model.in_center) / model.in_scale, (rows - model.out_center) / model.out_scale
        opt = torch.optim.Adam(model.net.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            pick = torch.randint(0, len(x), (batch,), generator=generator)
            loss = torch.nn.functional.mse_loss(model.net(x[pick]), y[pick])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        return model.freeze()

    def freeze(self) -> ConditionModel:
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

    @torch.no_grad()
    def explained(self, windows: np.ndarray, every: int = 10) -> np.ndarray:
        """R^2 per channel of the window means: how much of a channel's level the condition explains."""
        series = torch.as_tensor(windows[:, ::every], dtype=torch.float32).transpose(1, 2)   # [n, channels, steps]
        real = (series != 0).any(dim=1, keepdim=True).float()                                  # padding steps out
        count = real.sum(-1).clamp_min(1)
        measured = (series * real).sum(-1) / count
        predicted = (self(series) * real).sum(-1) / count
        ss_res = ((measured - predicted) ** 2).sum(0)
        ss_tot = ((measured - measured.mean(0)) ** 2).sum(0).clamp_min(1e-12)
        return (1 - ss_res / ss_tot).numpy()

    def save(self, path: str | Path, **meta) -> None:
        torch.save({"state": self.state_dict(), "n_channels": len(self.out_center), "hidden": self.hidden,
                    "condition_channels": self.channels.tolist(), **meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> ConditionModel:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        with torch.random.fork_rng(devices=[]):   # loading leaves the global random generator alone
            model = cls(saved["n_channels"], tuple(saved["condition_channels"]), saved["hidden"])
        model.load_state_dict(saved["state"])
        return model.freeze()


class LevelBypass(nn.Module):
    """token += linear(standardised [patch mean, patch std (, residual mean, residual std)])."""

    def __init__(self, hidden: int, patch_size: int, condition: ConditionModel | None = None):
        super().__init__()
        self.patch_size = patch_size
        self.condition = condition
        k = 4 if condition is not None else 2
        self.register_buffer("center", torch.zeros(k))
        self.register_buffer("scale", torch.ones(k))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.linear = nn.Linear(k, hidden)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def _stats(self, series: torch.Tensor) -> torch.Tensor:
        patches = series.reshape(series.shape[0], -1, self.patch_size)
        return torch.stack([patches.mean(-1), patches.std(-1)], dim=-1)

    def features(self, series: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        """Raw features [series, patches, k] of ``series`` [series, steps]. Without ``residual`` the
        residual features of a model that has them are set to their training mean."""
        out = self._stats(series.float())
        if self.condition is not None:
            if residual is None:
                extra = self.center[2:].expand(*out.shape[:2], 2)
            else:
                extra = self._stats(residual.float())
            out = torch.cat([out, extra.to(out.dtype)], dim=-1)
        return out

    def set_statistics(self, features: torch.Tensor) -> None:
        """Standardise with the mean and standard deviation of ``features`` [..., k] (training data only)."""
        flat = features.reshape(-1, features.shape[-1]).float()
        self.center.copy_(flat.mean(0))
        self.scale.copy_(flat.std(0).clamp_min(1e-6))
        self.fitted.fill_(True)

    def forward(self, series: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        z = (self.features(series, residual) - self.center) / self.scale
        return self.linear(z.to(self.linear.weight.dtype))

"""Sequence-tiled MLP (the TiledMLP of Arctic Long Sequence Training, arXiv 2506.13996; the
same idea as Mini-Sequence Transformer, arXiv 2407.15892).

The forward pass runs the MLP over chunks of the sequence without keeping its intermediate
activations (the 8,192-wide gate/up outputs); only the input is saved. The backward pass
recomputes one chunk at a time, so at most one chunk of MLP intermediates is alive. Parameter
gradients (the LoRA weights inside the MLP) are accumulated chunk by chunk.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


class _TiledMLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mlp_forward: Callable, chunk: int, x: torch.Tensor) -> torch.Tensor:
        ctx.mlp_forward, ctx.chunk = mlp_forward, chunk
        ctx.autocast = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(x)
        with torch.no_grad():
            return torch.cat([mlp_forward(x[:, i : i + chunk]) for i in range(0, x.shape[1], chunk)], dim=1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[2] else None
        for i in range(0, x.shape[1], ctx.chunk):
            piece = x[:, i : i + ctx.chunk].detach().requires_grad_(grad_x is not None)
            with torch.enable_grad(), torch.autocast("cuda", dtype=ctx.autocast_dtype, enabled=ctx.autocast):
                out = ctx.mlp_forward(piece)
            torch.autograd.backward(out, grad_out[:, i : i + ctx.chunk])
            if grad_x is not None:
                grad_x[:, i : i + ctx.chunk] = piece.grad
        return None, None, grad_x


def tile_mlp(mlp: torch.nn.Module, chunk: int) -> None:
    """Replace ``mlp.forward`` by its sequence-tiled version (only while gradients are needed)."""
    if hasattr(mlp, "_untiled_forward"):
        return
    mlp._untiled_forward = mlp.forward

    def forward(x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.dim() == 3 and x.shape[1] > chunk:
            return _TiledMLPFunction.apply(mlp._untiled_forward, chunk, x)
        return mlp._untiled_forward(x)

    mlp.forward = forward

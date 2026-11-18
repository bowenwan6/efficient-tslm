"""Interventions on an assembled SoftPrompt input, and forward passes that score answers.

Input-level (no hooks):

* ``knockout(asm, names)`` removes segments by zeroing their attention-mask entries. Positions
  are kept (``Assembled.position_ids``), so nothing after them moves in RoPE space; nothing
  off-distribution is fed to the model, unlike zero- or noise-ablation.
* ``replace(asm, where, values)`` overwrites input embeddings, e.g. with a reference mean
  (mean-ablation) or with another sample's series tokens.

Inside the LLM (forward hooks on the decoder layers, as context managers):

* ``ResidualRecorder`` stores the residual stream after chosen layers.
* ``ResidualPatcher`` overwrites it at chosen positions (activation patching).
* ``AttentionEdgeKnockout`` cuts attention from chosen query positions to chosen key positions
  in chosen layers (attention knockout, Geva et al. 2023), eager or SDPA attention only.

Scoring: ``forward_hidden`` runs the backbone; ``answer_logprobs`` scores teacher-forced answer
tokens and ``option_logprobs`` the multiple-choice letters at the readout position.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace as dc_replace

import torch
import torch.nn.functional as F

from efficient_tslm.interp.segments import Assembled

OPTION_LETTERS = ("a", "b", "c", "d", "e")


# ---------------------------------------------------------------- input-level interventions
def knockout(asm: Assembled, names: tuple[str, ...] | list[str]) -> Assembled:
    """Hide the named segments from every other position (attention mask 0, positions kept)."""
    if not names:
        return asm
    mask = asm.mask.clone()
    mask[asm.where(*names)] = 0
    return dc_replace(asm, mask=mask)


def replace(asm: Assembled, where: torch.Tensor, values: torch.Tensor) -> Assembled:
    """Overwrite input embeddings at ``where`` [B, L] with ``values`` ([B, L, H], or [n, H] for
    the n selected positions in row-major order)."""
    embeds = asm.embeds.clone()
    if values.dim() == 3:
        embeds[where] = values[where].to(embeds.dtype)
    else:
        embeds[where] = values.to(embeds.dtype)
    return dc_replace(asm, embeds=embeds)


# ---------------------------------------------------------------- layers and forward passes
def decoder_layers(model) -> torch.nn.ModuleList:
    backbone, _ = model._backbone_and_head()
    return backbone.layers


def forward_hidden(model, asm: Assembled) -> torch.Tensor:
    """Final hidden states [B, L, H] (after the last norm)."""
    backbone, _ = model._backbone_and_head()
    with model._compute_context():
        return backbone(
            inputs_embeds=asm.embeds, attention_mask=asm.mask, position_ids=asm.position_ids(),
            use_cache=False,
        ).last_hidden_state


def option_token_ids(tokenizer, letters=OPTION_LETTERS) -> list[int]:
    """First token of each option letter as it follows "Answer:" in the packed layout."""
    return [tokenizer(x, add_special_tokens=False)["input_ids"][0] for x in letters]


def option_logprobs(model, asm: Assembled, hidden: torch.Tensor, letters=OPTION_LETTERS) -> torch.Tensor:
    """[B, len(letters)] log-softmax over the option letters only, at the readout position."""
    _, head = model._backbone_and_head()
    rows = torch.arange(hidden.size(0), device=hidden.device)
    logits = head(hidden[rows, asm.readout]).float()
    ids = torch.tensor(option_token_ids(model.tokenizer, letters), device=logits.device)
    return F.log_softmax(logits[:, ids], dim=-1)


def answer_logprobs(model, asm: Assembled, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum and mean log-probability of the answer tokens of every row ([B] each).
    ``asm`` must come from ``with_answers``."""
    if asm.labels is None:
        raise ValueError("answer_logprobs needs an Assembled with answers (segments.with_answers)")
    _, head = model._backbone_and_head()
    labels = asm.labels[:, 1:]
    keep = labels != -100
    logits = head(hidden[:, :-1][keep]).float()
    lp = torch.zeros_like(labels, dtype=torch.float)
    lp[keep] = torch.log_softmax(logits, dim=-1).gather(1, labels[keep].unsqueeze(1)).squeeze(1)
    total = lp.sum(1)
    return total, total / keep.sum(1).clamp(min=1)


# ---------------------------------------------------------------- hooks inside the LLM
def _hidden_of(output):
    return output[0] if isinstance(output, tuple) else output


def _with_hidden(output, hidden):
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


class ResidualRecorder(contextlib.AbstractContextManager):
    """``with ResidualRecorder(model, layers) as rec: forward_hidden(...)``; then
    ``rec.states[l]`` is the residual stream [B, L, H] after decoder layer ``l`` (detached)."""

    def __init__(self, model, layers=None, to_cpu: bool = False):
        self.layers = decoder_layers(model)
        self.which = list(range(len(self.layers))) if layers is None else list(layers)
        self.to_cpu = to_cpu
        self.states: dict[int, torch.Tensor] = {}
        self._handles = []

    def __enter__(self):
        for idx in self.which:
            def hook(_m, _args, output, idx=idx):
                h = _hidden_of(output).detach()
                self.states[idx] = h.cpu() if self.to_cpu else h
            self._handles.append(self.layers[idx].register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


class ResidualPatcher(contextlib.AbstractContextManager):
    """Overwrite the residual stream after layer ``l`` at ``where[l]`` ([B, L] bool) with
    ``values[l]`` ([B, L, H], e.g. a ResidualRecorder state from another input)."""

    def __init__(self, model, patches: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        self.layers = decoder_layers(model)
        self.patches = patches
        self._handles = []

    def __enter__(self):
        for idx, (where, values) in self.patches.items():
            def hook(_m, _args, output, where=where, values=values):
                h = _hidden_of(output).clone()
                h[where] = values.to(h.device, h.dtype)[where]
                return _with_hidden(output, h)
            self._handles.append(self.layers[idx].register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def edge_mask(asm: Assembled, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """[B, L, L] bool: True where a ``query`` position would attend to a ``key`` position."""
    return query.unsqueeze(2) & key.unsqueeze(1)


class AttentionEdgeKnockout(contextlib.AbstractContextManager):
    """Cut the attention edges in ``block`` ([B, Lq, Lk] bool, True = cut) in the given layers.

    Works on the 4D mask that transformers passes to each attention module: an additive float
    mask (eager) or a boolean keep-mask (SDPA). When SDPA gets no mask (pure causal, no padding)
    a causal one is built. Every query must keep at least one key (its own BOS is enough).
    """

    def __init__(self, model, block: torch.Tensor, layers=None):
        impl = model.llm.config._attn_implementation
        if impl not in ("eager", "sdpa"):
            raise ValueError(f"attention knockout needs eager or sdpa attention, not {impl!r}")
        self.layers = decoder_layers(model)
        self.which = list(range(len(self.layers))) if layers is None else list(layers)
        self.block = block
        self._handles = []

    def _edit(self, mask, hidden):
        b, length = hidden.shape[:2]
        block = self.block[:, None, :length, :length].to(hidden.device)
        if mask is None:
            causal = torch.ones(length, length, dtype=torch.bool, device=hidden.device).tril()
            return causal[None, None].expand(b, 1, -1, -1) & ~block
        if mask.dtype == torch.bool:
            return mask & ~block
        return mask.masked_fill(block, torch.finfo(mask.dtype).min)

    def __enter__(self):
        for idx in self.which:
            attn = self.layers[idx].self_attn

            def pre_hook(_m, args, kwargs):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                kwargs["attention_mask"] = self._edit(kwargs.get("attention_mask"), hidden)
                return args, kwargs
            self._handles.append(attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False

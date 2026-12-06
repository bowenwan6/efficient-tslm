"""Technique 4: channel-structured block-sparse attention for OpenTSLM-SoftPrompt.

A soft prompt is a header, then for every channel one text line and that channel's series tokens,
then the question and the answer. Under the ``channel`` mask a channel's line and series tokens
attend to the header and to earlier tokens of their own channel; the header, the question and the
answer attend to every earlier token, as in dense causal attention. The header stays visible to
every token, so the first tokens keep their role as attention sinks.

The mask runs as a FlexAttention ``BlockMask``. Its block tables are computed from the token
layout. ``create_block_mask`` would evaluate the mask for every query-key pair first, which takes
B x Q x KV booleans (2.5 GB per sample at 50k tokens).

``register()`` adds the attention function ``"flex_channel"`` to Transformers: a ``BlockMask``
runs FlexAttention, anything else (decoding with a cache, a plain mask, no mask) runs SDPA.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

ATTN_NAME = "flex_channel"
MASKS = ("channel",)

# token kinds
HEADER, LINE, SERIES, QUESTION, ANSWER, PAD = range(6)
KIND_NAMES = ("header", "line", "series", "question", "answer", "pad")

Run = tuple[int, int, int]  # (kind, channel or -1, number of tokens)


@dataclass
class Layout:
    """Kind and channel of every position of a batch, ``[B, L]`` each; channel is -1 outside channels."""

    kind: torch.Tensor
    channel: torch.Tensor

    @property
    def length(self) -> int:
        return int(self.kind.shape[1])

    def to(self, device: torch.device | str) -> Layout:
        return Layout(self.kind.to(device), self.channel.to(device))

    def padded(self, extra: int) -> Layout:
        """The same layout with ``extra`` padding positions at the end of every row."""
        if extra <= 0:
            return self
        return Layout(F.pad(self.kind, (0, extra), value=PAD), F.pad(self.channel, (0, extra), value=-1))


def layout_from_runs(runs: Sequence[Sequence[Run]], length: int | None = None) -> Layout:
    """One row per sample from its runs of tokens, padded at the end to ``length`` (default: the longest row)."""
    sizes = [sum(n for _, _, n in row) for row in runs]
    length = max(sizes, default=0) if length is None else length
    if max(sizes, default=0) > length:
        raise ValueError(f"a row of {max(sizes)} tokens does not fit in length {length}")
    kind = torch.full((len(runs), length), PAD, dtype=torch.int64)
    channel = torch.full((len(runs), length), -1, dtype=torch.int64)
    for b, row in enumerate(runs):
        pos = 0
        for k, c, n in row:
            if k not in (HEADER, LINE, SERIES, QUESTION, ANSWER):
                raise ValueError(f"unknown token kind {k}")
            if (k in (LINE, SERIES)) != (c >= 0):
                raise ValueError(f"a {KIND_NAMES[k]} run must {'' if k in (LINE, SERIES) else 'not '}name a channel")
            kind[b, pos : pos + n] = k
            channel[b, pos : pos + n] = c
            pos += n
    return Layout(kind, channel)


def segment_runs(tokenizer, patch_size: int, batch: list[dict], with_answers: bool) -> list[list[Run]]:
    """Kind, channel and length of every run of tokens of OpenTSLM-SoftPrompt inputs, in the order
    ``pad_and_apply_batch`` assembles them: header, then a line and the series tokens of every
    channel, then the question; with ``with_answers``, the answer as ``_packed_inputs`` appends it.
    Text lengths come from the same tokenizer call (every piece gets its own BOS); every series in a
    batch is padded to the longest one, rounded up to a whole patch."""
    texts = [t for s in batch for t in (s["pre_prompt"], *s["time_series_text"], s["post_prompt"])]
    lengths = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).attention_mask.sum(1).tolist()
    series = [ts for s in batch for ts in s["time_series"]]
    patches = -(-max(ts.shape[0] for ts in series) // patch_size) if series else 0
    answers = tokenizer([b["answer"] for b in batch], add_special_tokens=False)["input_ids"] if with_answers else None
    runs, pos = [], 0
    for i, s in enumerate(batch):
        n_ts = len(s["time_series_text"])
        if len(s["time_series"]) != n_ts:
            raise ValueError("every series needs its text line")
        row: list[Run] = [(HEADER, -1, lengths[pos])]
        for c in range(n_ts):
            row += [(LINE, c, lengths[pos + 1 + c]), (SERIES, c, patches)]
        row.append((QUESTION, -1, lengths[pos + 1 + n_ts]))
        if answers is not None:
            row.append((ANSWER, -1, len(answers[i])))
        runs.append(row)
        pos += n_ts + 2
    return runs


def _rule(kq, kk, cq, ck):
    """Which causal pairs the channel mask keeps, padding aside (a padding row only sees itself)."""
    dense_q = (kq == HEADER) | (kq == QUESTION) | (kq == ANSWER)
    rule = dense_q | (kk == HEADER) | ((cq == ck) & (cq >= 0))
    return rule & (kq != PAD) & (kk != PAD)


def allowed(layout: Layout) -> torch.Tensor:
    """The mask as booleans, ``[B, L, L]`` (query, key). For tests and analysis of short inputs only."""
    kind, chan = layout.kind, layout.channel
    pos = torch.arange(layout.length, device=kind.device)
    causal = pos[:, None] >= pos[None, :]
    kq, kk = kind[:, :, None], kind[:, None, :]
    keep = causal & _rule(kq, kk, chan[:, :, None], chan[:, None, :])
    # a padding query attends to itself only, so that no row is empty
    return keep | ((kq == PAD) & (pos[:, None] == pos[None, :]))


def mask_mod(layout: Layout) -> Callable:
    """The same mask as a FlexAttention ``mask_mod``, applied inside partly kept blocks."""
    kind, chan = layout.kind, layout.channel

    def channel_mask(b, h, q_idx, kv_idx):
        kq, kk = kind[b, q_idx], kind[b, kv_idx]
        keep = (kv_idx <= q_idx) & _rule(kq, kk, chan[b, q_idx], chan[b, kv_idx])
        return keep | ((kq == PAD) & (kv_idx == q_idx))

    return channel_mask


def _to_blocks(layout: Layout, block: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    extra = (-layout.length) % block
    padded = layout.padded(extra)
    n = padded.length // block
    batch = padded.kind.shape[0]
    return padded.kind.view(batch, n, block), padded.channel.view(batch, n, block), n


def block_tables(layout: Layout, block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Kept and full blocks, ``[B, NQ, NK]`` booleans each (full blocks are kept blocks whose every pair is kept).

    Computed from per-block summaries: which kinds a block holds and which channels its channel
    tokens belong to. A block above the diagonal is never kept (causal); a diagonal block is always
    kept (every position attends to itself) and never full.
    """
    kind, chan, n = _to_blocks(layout, block)
    local = (kind == LINE) | (kind == SERIES)
    dense_q = ((kind == HEADER) | (kind == QUESTION) | (kind == ANSWER)).any(-1)
    local_q = local.any(-1)
    has_pad = (kind == PAD).any(-1)
    valid_k = (kind != PAD).any(-1)
    header_k = (kind == HEADER).any(-1)
    late_k = ((kind == QUESTION) | (kind == ANSWER)).any(-1)  # keys a channel token never sees
    channels = int(chan.max().item()) + 1 if bool(local.any()) else 1
    chans = (F.one_hot(chan.clamp(min=0), channels).bool() & local[..., None]).any(2)  # [B, n, C]
    shared = torch.einsum("bic,bjc->bij", chans.float(), chans.float()) > 0

    below = torch.ones(n, n, dtype=torch.bool, device=kind.device).tril(-1)
    diagonal = torch.eye(n, dtype=torch.bool, device=kind.device)
    kept = (dense_q[:, :, None] & valid_k[:, None, :]) | (local_q[:, :, None] & (header_k[:, None, :] | shared))
    kept = (kept & below) | diagonal

    # Full: no padding on either side; and if block i holds channel tokens, every key of block j
    # is a header token or a token of that one channel (several channels in block i: header only).
    foreign = (chans[:, None, :, :] & ~chans[:, :, None, :]).any(-1)  # block j has a channel block i lacks
    several = chans.sum(-1) > 1
    has_chan_k = chans.any(-1)
    local_ok = ~local_q[:, :, None] | (
        ~foreign & (~several[:, :, None] | ~has_chan_k[:, None, :]) & ~late_k[:, None, :]
    )
    full = below & ~has_pad[:, :, None] & ~has_pad[:, None, :] & local_ok
    return kept, full & kept


def _ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FlexAttention's row format: number of blocks per row, and their column indices first, in order."""
    num = dense.sum(-1, dtype=torch.int32)
    idx = torch.argsort((~dense).to(torch.int8), dim=-1, stable=True).to(torch.int32)
    return num, idx


def channel_block_mask(layout: Layout, block: int = 128, seq_len: int | None = None) -> BlockMask:
    """The ``BlockMask`` of the channel mask for this layout. ``seq_len``: the actual input length,
    if shorter than the layout (the layout may carry padding up to a whole block)."""
    kept, full = block_tables(layout, block)
    partial = kept & ~full
    kv_num, kv_idx = _ordered(partial[:, None])
    full_num, full_idx = _ordered(full[:, None])
    length = layout.length if seq_len is None else seq_len
    extra = (-layout.length) % block
    return BlockMask.from_kv_blocks(
        kv_num, kv_idx, full_num, full_idx, BLOCK_SIZE=block,
        mask_mod=mask_mod(layout.padded(extra)), seq_lengths=(length, length),
    )


def kept_share(layout: Layout, block: int = 128) -> dict[str, float]:
    """Share of the causal query-key pairs and of the causal blocks the mask keeps, averaged over the batch.

    The pair share is computed from run lengths, not from an L x L mask, so it works at 50k tokens."""
    kept, full = block_tables(layout, block)
    n = kept.shape[-1]
    causal_blocks = n * (n + 1) // 2
    out = {"kept_blocks": float(kept.sum(dim=(1, 2)).float().mean() / causal_blocks),
           "full_blocks": float(full.sum(dim=(1, 2)).float().mean() / causal_blocks)}
    pairs = []
    for b in range(layout.kind.shape[0]):
        kind, chan = layout.kind[b], layout.channel[b]
        real = int((kind != PAD).sum())
        kind, chan = kind[:real], chan[:real]
        pos = torch.arange(real)
        dense = (kind == HEADER) | (kind == QUESTION) | (kind == ANSWER)
        n_header_before = torch.cumsum((kind == HEADER).long(), 0)  # header keys up to and including q
        same_before = torch.zeros(real, dtype=torch.long)
        for c in chan[chan >= 0].unique().tolist():
            in_c = chan == c
            same_before[in_c] = torch.cumsum(in_c.long(), 0)[in_c]
        per_query = torch.where(dense, pos + 1, n_header_before + same_before)
        pairs.append(float(per_query.sum()) / (real * (real + 1) / 2))
    out["kept_pairs"] = sum(pairs) / len(pairs)
    return out


def attention_recall(probs: torch.Tensor, keep: torch.Tensor, queries: torch.Tensor | None = None) -> torch.Tensor:
    """Share of each head's attention that falls inside the mask (PoCoAttn's "recall").

    ``probs``: dense attention probabilities ``[B, H, L, L]``; ``keep``: ``[B, L, L]`` from ``allowed``;
    ``queries``: ``[B, L]`` booleans choosing the query rows (default: all). Returns ``[H]``, the mean
    over the chosen rows of the probability mass kept in each row."""
    kept = (probs * keep[:, None].to(probs.dtype)).sum(-1)  # [B, H, L]
    rows = torch.ones_like(keep[:, :, 0]) if queries is None else queries
    rows = rows[:, None, :].expand_as(kept)
    return (kept * rows).sum(dim=(0, 2)) / rows.sum(dim=(0, 2)).clamp(min=1)


# ------------------------------------------------------------------ Transformers attention function
_compiled: dict[str, Callable] = {}
KERNEL_OPTIONS: dict | None = None  # passed to flex_attention, e.g. smaller tiles for a GPU with less shared memory


def flex_kernel(device: torch.device) -> Callable:
    """Compiled FlexAttention on CUDA; elsewhere the unfused reference path (fine for tests on CPU).
    One compiled function per process, shared by the model and scripts/sparse_bench.py."""
    if device.type != "cuda":
        return flex_attention
    if "cuda" not in _compiled:
        _compiled["cuda"] = torch.compile(flex_attention)
    return _compiled["cuda"]


def flex_channel_attention(module, query, key, value, attention_mask, dropout: float = 0.0,
                           scaling: float | None = None, **kwargs):
    """Transformers attention interface: FlexAttention for a ``BlockMask``, SDPA for everything else.

    ``query`` is ``[B, H, L, D]``, ``key``/``value`` ``[B, H_kv, L, D]``; returns ``([B, L, H, D], None)``."""
    if isinstance(attention_mask, BlockMask):
        if dropout:
            raise ValueError("attention dropout is not supported with the channel mask")
        out = flex_kernel(query.device)(
            query, key, value, block_mask=attention_mask, scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1], kernel_options=KERNEL_OPTIONS,
        )
        return out.transpose(1, 2).contiguous(), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)


def register() -> None:
    """Make ``attn_implementation="flex_channel"`` loadable. A model given a 2D or no mask (decoding)
    gets the same mask SDPA would get; a ``BlockMask`` passes through Transformers unchanged."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(ATTN_NAME, flex_channel_attention)
    AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)

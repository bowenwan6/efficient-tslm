"""Which part of the prompt every input position comes from.

``OpenTSLMSP.pad_and_apply_batch`` concatenates, per sample,

    pre_prompt | text_1 | series_1 | text_2 | series_2 | ... | post_prompt

where every text piece is tokenized on its own (so with the Llama tokenizer each piece starts
with its own BOS) and every series becomes ``n_patches`` projected encoder outputs. ``assemble``
returns the same ``inputs_embeds`` and ``attention_mask`` together with a segment label and a
channel index for every position, so interventions can name what they touch: "the series",
"the per-channel text", "the question", "the Answer: cue".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

PAD, BOS, HEADER, CHANNEL_TEXT, SERIES, QUESTION, CUE, ANSWER = range(8)
SEGMENTS = ("pad", "bos", "header", "channel_text", "series", "question", "cue", "answer")
SEGMENT_ID = {name: i for i, name in enumerate(SEGMENTS)}
CUE_TEXT = "\nAnswer:"


@dataclass
class Assembled:
    """Model inputs plus provenance. All tensors are [B, L] except ``embeds`` [B, L, H]."""

    embeds: torch.Tensor
    mask: torch.Tensor
    segment: torch.Tensor
    channel: torch.Tensor  # 0-based channel of channel_text / series positions, -1 elsewhere
    lengths: list[int]  # real (unpadded) length of every row
    labels: torch.Tensor | None = None  # answer token ids at answer positions, -100 elsewhere
    prompt_lengths: list[int] = field(default_factory=list)

    def where(self, *names: str) -> torch.Tensor:
        """Bool [B, L]: positions whose segment is one of ``names``."""
        ids = torch.tensor([SEGMENT_ID[n] for n in names], device=self.segment.device)
        return torch.isin(self.segment, ids)

    @property
    def readout(self) -> torch.Tensor:
        """Index of the last prompt position of every row (it predicts the first answer token)."""
        n = self.prompt_lengths or self.lengths
        return torch.tensor([k - 1 for k in n], device=self.segment.device)

    def select(self, rows: list[int]) -> Assembled:
        """The given rows only (padding beyond the longest kept row is left in place)."""
        sel = torch.tensor(rows, device=self.mask.device)
        return Assembled(
            self.embeds[sel], self.mask[sel], self.segment[sel], self.channel[sel],
            [self.lengths[r] for r in rows],
            None if self.labels is None else self.labels[sel],
            [(self.prompt_lengths or self.lengths)[r] for r in rows],
        )

    def position_ids(self) -> torch.Tensor:
        """0..L-1 for every row. Passed explicitly so a knocked-out position keeps the RoPE
        positions of everything after it unchanged (rows are right-padded)."""
        b, length = self.mask.shape
        return torch.arange(length, device=self.mask.device).unsqueeze(0).expand(b, -1)


def _cue_length(tokenizer, post_ids: list[int]) -> int:
    """Number of trailing tokens of the post prompt that form the "\\nAnswer:" cue.

    Byte-level BPE may merge the newline with the question's last character (Llama 3 has a
    "?\\n" token), so the cue is found as the shortest token suffix that decodes to text
    containing "Answer:"; the newline then stays with the question. Falls back to an exact
    match of the cue's own token ids, and to 0."""
    word = CUE_TEXT.strip()
    for k in range(1, min(len(post_ids), 8) + 1):
        if word in tokenizer.decode(post_ids[-k:]):
            return k if k < len(post_ids) else 0
    cue = tokenizer(CUE_TEXT, add_special_tokens=False)["input_ids"]
    n = len(cue)
    if n and len(post_ids) > n and post_ids[-n:] == cue:
        return n
    return 0


def _label(segment, channel, row, pos, piece_mask, piece_ids, bos, seg, ch=-1, cue=0) -> int:
    """Label one text piece starting at ``pos``; returns the position after it."""
    n = int(piece_mask.sum())
    segment[row, pos : pos + n] = seg
    if ch >= 0:
        channel[row, pos : pos + n] = ch
    if cue:
        segment[row, pos + n - cue : pos + n] = CUE
    if bos is not None and n and int(piece_ids[0]) == bos:
        segment[row, pos] = BOS
    return pos + n


def assemble(model, batch: list[dict]) -> Assembled:
    """``model.pad_and_apply_batch(batch)`` with a segment label for every position."""
    embeds, mask = model.pad_and_apply_batch(batch)
    tok = model.tokenizer
    texts, spans = [], []
    for sample in batch:
        start = len(texts)
        texts.append(sample["pre_prompt"])
        texts.extend(sample["time_series_text"])
        texts.append(sample["post_prompt"])
        spans.append((start, len(texts)))
    # Same call as pad_and_apply_batch, so the lengths match the embedded pieces exactly.
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True)
    ids, piece_mask = enc.input_ids, enc.attention_mask
    bos = tok.bos_token_id

    b, length = mask.shape
    segment = torch.full((b, length), PAD, dtype=torch.long)
    channel = torch.full((b, length), -1, dtype=torch.long)
    lengths = mask.sum(dim=1).tolist()
    for row, ((start, end), sample) in enumerate(zip(spans, batch)):
        n_ts = len(sample["time_series_text"])
        text_total = int(piece_mask[start:end].sum())
        n_patches = (lengths[row] - text_total) // n_ts if n_ts else 0
        pos = _label(segment, channel, row, 0, piece_mask[start], ids[start], bos, HEADER)
        for c in range(n_ts):
            piece = start + 1 + c
            pos = _label(segment, channel, row, pos, piece_mask[piece], ids[piece], bos, CHANNEL_TEXT, c)
            segment[row, pos : pos + n_patches] = SERIES
            channel[row, pos : pos + n_patches] = c
            pos += n_patches
        post = end - 1
        cue = _cue_length(tok, ids[post, : int(piece_mask[post].sum())].tolist())
        pos = _label(segment, channel, row, pos, piece_mask[post], ids[post], bos, QUESTION, cue=cue)
        if pos != lengths[row]:
            raise RuntimeError(f"segment bookkeeping is off: {pos} positions vs {lengths[row]}")

    dev = embeds.device
    return Assembled(embeds, mask, segment.to(dev), channel.to(dev), lengths, prompt_lengths=list(lengths))


def with_answers(model, asm: Assembled, answers: list[str]) -> Assembled:
    """Append each answer (no BOS, as in the packed training layout) right after its prompt."""
    tok = model.tokenizer
    embed = model.llm.get_input_embeddings()
    answer_ids = tok(answers, add_special_tokens=False)["input_ids"]
    b = asm.embeds.size(0)
    new_len = max(n + len(a) for n, a in zip(asm.lengths, answer_ids))
    h = asm.embeds.size(-1)
    dev = asm.embeds.device
    embeds = asm.embeds.new_zeros(b, new_len, h)
    mask = asm.mask.new_zeros(b, new_len)
    segment = torch.full((b, new_len), PAD, dtype=torch.long, device=dev)
    channel = torch.full((b, new_len), -1, dtype=torch.long, device=dev)
    labels = torch.full((b, new_len), -100, dtype=torch.long, device=dev)
    lengths = []
    for i, (n, a) in enumerate(zip(asm.lengths, answer_ids)):
        a_t = torch.tensor(a, dtype=torch.long, device=dev)
        embeds[i, :n] = asm.embeds[i, :n]
        embeds[i, n : n + len(a)] = embed(a_t).to(embeds.dtype)
        mask[i, :n] = asm.mask[i, :n]  # keeps any knockout already applied to the prompt
        mask[i, n : n + len(a)] = 1
        segment[i, :n] = asm.segment[i, :n]
        segment[i, n : n + len(a)] = ANSWER
        channel[i, :n] = asm.channel[i, :n]
        labels[i, n : n + len(a)] = a_t
        lengths.append(n + len(a))
    return Assembled(embeds, mask, segment, channel, lengths, labels, list(asm.prompt_lengths or asm.lengths))

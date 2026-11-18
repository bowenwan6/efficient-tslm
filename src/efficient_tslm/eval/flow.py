"""Where information can travel inside the soft-prompt model: token kinds, attention mass
between kinds, and generation with one kind of token hidden from attention.

A prompt is ``pre_prompt``, then for every channel its text and its time-series tokens, then
``post_prompt`` (the question), then the answer. ``prompt_kinds`` labels every position with one
of the kinds below, following the order in which ``pad_and_apply_batch`` assembles them.
"""

from __future__ import annotations

import torch

KINDS = ("pre_prompt", "channel_text", "series", "question", "answer")
PRE, CHANNEL_TEXT, SERIES, QUESTION, ANSWER = range(len(KINDS))


def prompt_kinds(model, sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Kind and channel (-1 outside the channel blocks) of every prompt position of one sample."""
    pieces = [sample["pre_prompt"], *sample["time_series_text"], sample["post_prompt"]]
    lengths = model.tokenizer(pieces, return_tensors="pt", padding=True, truncation=True).attention_mask.sum(1).tolist()
    series = sample["time_series"]
    n_channels = len(sample["time_series_text"])
    patches = 0
    if n_channels:
        longest = max(int(s.shape[0]) for s in series)
        patches = -(-longest // model.patch_size)  # every channel is padded to the longest one
    kinds, channels = [PRE] * lengths[0], [-1] * lengths[0]
    for c in range(n_channels):
        kinds += [CHANNEL_TEXT] * lengths[1 + c] + [SERIES] * patches
        channels += [c] * (lengths[1 + c] + patches)
    kinds += [QUESTION] * lengths[-1]
    channels += [-1] * lengths[-1]
    return torch.tensor(kinds), torch.tensor(channels)


@torch.no_grad()
def forward_with_answer(model, sample: dict, attentions: bool = True) -> dict:
    """One sample through the language model with its reference answer appended (teacher forcing).

    Returns the kinds of all positions (prompt, then answer), the rows that predict an answer
    token, the input embeddings, and the model's hidden states and attention maps.
    """
    kinds, channels = prompt_kinds(model, sample)
    embeds, mask = model.pad_and_apply_batch([sample])
    n = int(mask[0].sum())
    if n != len(kinds):
        raise ValueError(f"layout has {len(kinds)} positions, the model built {n}")
    ids = model.tokenizer([sample["answer"]], add_special_tokens=False)["input_ids"][0]
    ids = torch.tensor(ids, device=embeds.device, dtype=torch.long)
    inputs = torch.cat([embeds[0, :n], model.llm.get_input_embeddings()(ids)], dim=0).unsqueeze(0)
    out = model.llm(inputs_embeds=inputs, output_attentions=attentions, output_hidden_states=True,
                    use_cache=False, return_dict=True)
    kinds = torch.cat([kinds, torch.full((len(ids),), ANSWER)])
    channels = torch.cat([channels, torch.full((len(ids),), -1)])
    # position t predicts token t + 1: the last prompt position predicts the first answer token
    rows = torch.arange(n - 1, n - 1 + len(ids))
    return {"kinds": kinds, "channels": channels, "answer_rows": rows, "inputs": inputs[0],
            "hidden_states": out.hidden_states, "attentions": out.attentions if attentions else None}


def attention_mass(attention: torch.Tensor, kinds: torch.Tensor, answer_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention mass by kind for one layer's map ``[heads, L, L]``.

    Returns ``answer_to [heads, kinds]``: the share of attention the answer-predicting rows give
    to each kind, and ``flow [kinds, kinds]``: for rows of each kind (mean over heads and rows),
    the share given to each kind. Rows of a kind that does not occur are NaN.
    """
    one_hot = torch.nn.functional.one_hot(kinds.to(attention.device), len(KINDS)).to(attention.dtype)
    to_kind = attention @ one_hot                                  # [heads, L, kinds]
    answer_to = to_kind[:, answer_rows.to(attention.device)].mean(1).float()
    per_row = to_kind.mean(0).float()                              # [L, kinds]
    counts = one_hot.float().sum(0)                                # [kinds]
    flow = (one_hot.float().T @ per_row) / counts.clamp(min=1).unsqueeze(1)
    flow[counts == 0] = float("nan")
    return answer_to, flow


@torch.no_grad()
def generate_hiding(model, batch: list[dict], hide: tuple[int, ...] = (), max_new_tokens: int = 8) -> list[str]:
    """Greedy decoding as ``generate_left_padded``, with the prompt positions of the kinds in
    ``hide`` removed from the attention mask: nothing can attend to them, the rest is unchanged."""
    embeds, mask = model.pad_and_apply_batch(batch)
    batch_size, length, hidden = embeds.shape
    left_embeds = embeds.new_zeros(batch_size, length, hidden)
    left_mask = mask.new_zeros(batch_size, length)
    for i, n in enumerate(mask.sum(dim=1).tolist()):
        left_embeds[i, length - n:] = embeds[i, :n]
        keep = torch.ones(n, dtype=mask.dtype, device=mask.device)
        if hide:
            kinds, _ = prompt_kinds(model, batch[i])
            if len(kinds) != n:
                raise ValueError(f"layout has {len(kinds)} positions, the model built {n}")
            keep[torch.isin(kinds, torch.tensor(hide)).to(mask.device)] = 0
        left_mask[i, length - n:] = keep
    with model._compute_context():
        ids = model.llm.generate(
            inputs_embeds=left_embeds, attention_mask=left_mask, max_new_tokens=max_new_tokens,
            pad_token_id=model.tokenizer.pad_token_id, do_sample=False,
        )
    return model.tokenizer.batch_decode(ids, skip_special_tokens=True)

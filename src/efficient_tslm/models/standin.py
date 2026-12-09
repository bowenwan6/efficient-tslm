"""A small randomly initialised Llama with a word-level tokenizer, for CPU experiments.

A stand-in for the 1B model where it cannot be trained (a laptop): the repository's encoder,
projector, prompt layout and loss are unchanged, only the language model is small and starts
from random weights, so all of its weights are trained and there is no LoRA. Results from it say
whether something can be learned through this pipeline, not how the pretrained model will train.
"""

from __future__ import annotations

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from efficient_tslm.models.softprompt import EfficientSoftPrompt


def word_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    """One token per word, punctuation mark and digit that occurs in ``texts``."""
    pre = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)])
    words = sorted({w for t in texts for w, _ in pre.pre_tokenize_str(t)})
    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>", "<s>", "</s>", *words])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>")


def standin_texts(bank: dict) -> list[str]:
    """Every text a computed-question prompt can contain, so the vocabulary does not depend on
    which questions were kept."""
    from efficient_tslm.data.computed import ComputedQADataset, question_text

    probe = ComputedQADataset([{"window": 1, "type": "level", "channels": [0], "answer": "a"}], bank, None, use_signal=False)[0]
    texts = [probe["pre_prompt"], "Answer:", "a b c d"] + [f"Channel {c + 1}:" for c in range(33)]
    texts += [question_text({"type": "level", "channels": [c]}, bank) for c in bank["channels"]]
    texts += [question_text({"type": "change", "channels": [c]}, bank) for c in bank["change_channels"]]
    texts += [question_text({"type": "highest", "channels": s}, bank) for s in bank["highest_sets"]]
    return texts


def build_standin(
    texts: list[str], *, hidden: int = 256, layers: int = 4, heads: int = 4, patch_size: int = 60,
    pos_init_std: float | None = 0.02, level_bypass: bool = False, condition=None, attn: str = "sdpa", seed: int = 0,
    device: str = "cpu",
) -> EfficientSoftPrompt:
    torch.manual_seed(seed)
    tok = word_tokenizer(texts)
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=3 * hidden, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=heads, max_position_embeddings=4096,
        tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    llm = LlamaForCausalLM._from_config(cfg, attn_implementation=attn).float().to(device)
    model = EfficientSoftPrompt(None, device, attn_implementation=attn, patch_size=patch_size, max_patches=1024, llm=llm, tokenizer=tok)
    model.set_loss_mode("answer_only")
    model.set_layout("packed")
    if pos_init_std is not None:
        model.reinit_position_embedding(pos_init_std)
    if level_bypass:
        model.enable_level_bypass(condition)
    for p in model.llm.parameters():
        p.requires_grad_(True)
    return model

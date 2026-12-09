"""A tiny random Llama and a word-level tokenizer, so the tests run on CPU without downloads."""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from efficient_tslm.models import EfficientSoftPrompt

WORDS = (
    "the a is of with and engine signal signals time series channel channels mean std answer "
    "turbofan sensor following are from one during cycle cycles steps step each what trend this "
    "window shows steady rise in temperature you given different all have same length data "
    "points pattern predict random health fault status fan b c d e"
).split()


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>", "<s>", "</s>", *WORDS, *"0123456789.,:-?"])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>"
    )


def tiny_model(
    attn: str = "eager", patch_size: int = 4, lora: bool = True, seed: int = 0, device: str = "cpu",
    hidden: int = 32, layers: int = 2,
) -> EfficientSoftPrompt:
    """``hidden`` 64 gives head dim 16, the smallest the compiled FlexAttention kernel takes."""
    torch.manual_seed(seed)
    tok = tiny_tokenizer()
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
        tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    llm = LlamaForCausalLM._from_config(cfg, attn_implementation=attn).float().to(device)
    model = EfficientSoftPrompt(
        None, device, attn_implementation=attn, patch_size=patch_size, max_patches=256,
        llm=llm, tokenizer=tok,
    )
    if lora:
        model.enable_lora()
    return model


@pytest.fixture
def make_model():
    return tiny_model

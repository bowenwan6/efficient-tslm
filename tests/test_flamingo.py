"""OpenTSLM-Flamingo behind the training and evaluation interface, on a tiny random Llama."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from efficient_tslm.config import load_config
from efficient_tslm.data.synthetic import simulation_sample
from efficient_tslm.eval.probe import token_change

pytest.importorskip("einops_exts", reason='needs the "flamingo" extra')

from conftest import tiny_tokenizer  # noqa: E402

from efficient_tslm.models.flamingo import (  # noqa: E402
    AVERAGE,
    LEARNED,
    NO_MEDIA,
    EfficientFlamingo,
)


def tiny_flamingo(media_chunks: str = "per_series", every: int = 1, seed: int = 0) -> EfficientFlamingo:
    torch.manual_seed(seed)
    tok = tiny_tokenizer()
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
        tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    llm = LlamaForCausalLM._from_config(cfg, attn_implementation="eager").float()
    return EfficientFlamingo(
        None, "cpu", patch_size=4, max_patches=256, llm=llm, tokenizer=tok,
        media_chunks=media_chunks, cross_attn_every_n_layers=every,
    )


def _batch(eos: str) -> list[dict]:
    # the released batch code needs the same number of series in every sample; a longer question
    # gives the two prompts different lengths
    a, b = (simulation_sample(3, 40, eos, patch_size=4, seed=s) for s in (1, 2))
    b["post_prompt"] = "what is the trend of this signal during each cycle ? " + b["post_prompt"]
    return [a, b]


def _same_length_batch(eos: str) -> list[dict]:
    return [simulation_sample(3, 40, eos, patch_size=4, seed=s) for s in (1, 2, 3)]


def _open_gates(model: EfficientFlamingo, value: float = 0.5) -> None:
    with torch.no_grad():
        for block in model.model.lang_encoder.gated_cross_attn_layers:
            block.attn_gate.fill_(value)
            block.ff_gate.fill_(value)


def test_training_step_reaches_gates_then_perceiver_and_tokenizer():
    model = tiny_flamingo()
    model.train()
    batch = _same_length_batch(model.get_eos_token())
    groups = model.parameter_groups(lr_encoder=1e-2)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert {id(p) for g in groups for p in g["params"]} == trainable
    assert sum(len(g["params"]) for g in groups) == len(trainable)  # every parameter in one group
    assert {g["name"]: g["weight_decay"] for g in groups}["gated_cross_attn"] == 0.1
    optimizer = torch.optim.AdamW(groups)

    loss = model.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    block = model.model.lang_encoder.gated_cross_attn_layers[0]
    assert block.attn_gate.grad.abs().item() > 0
    # both gates start at 0, so nothing behind them has a gradient yet
    assert model.model.perceiver.latents.grad.abs().sum().item() == 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    second = model.compute_loss(batch)
    assert torch.isfinite(second)
    second.backward()
    assert model.model.perceiver.latents.grad.abs().sum().item() > 0
    assert model.model.vision_encoder.patch_embed.weight.grad.abs().sum().item() > 0
    frozen = model.model.lang_encoder.old_decoder_blocks[0].self_attn.q_proj.weight
    assert not frozen.requires_grad and frozen.grad is None


def test_generate_returns_one_string_per_sample_and_ignores_batching():
    model = tiny_flamingo()
    _open_gates(model)
    model.eval()
    batch = _batch(model.get_eos_token())
    together = model.generate_left_padded(batch, max_new_tokens=6)
    assert len(together) == 2 and all(isinstance(t, str) for t in together)
    alone = [model.generate_left_padded([b], max_new_tokens=6)[0] for b in batch]
    assert together == alone


def test_checkpoint_round_trip(tmp_path):
    model = tiny_flamingo(seed=0)
    _open_gates(model, 0.3)
    path = tmp_path / "checkpoint.pt"
    model.store_to_file(str(path))
    saved = torch.load(path, weights_only=True)["flamingo"]
    assert not any("old_decoder_blocks" in name or "decoder_layer" in name for name in saved)  # no frozen weights

    other = tiny_flamingo(seed=1)
    other.load_from_file(str(path))
    for (name, a), (_, b) in zip(model.trainable_state().items(), other.trainable_state().items()):
        torch.testing.assert_close(a, b, msg=name)
    assert other.gates() == model.gates()

    with pytest.raises(RuntimeError, match="media_chunks"):
        tiny_flamingo("single").load_from_file(str(path))


def test_gates_has_one_entry_per_gated_block():
    assert tiny_flamingo().gates() == [
        {"layer": 0, "attn_gate": 0.0, "ff_gate": 0.0}, {"layer": 1, "attn_gate": 0.0, "ff_gate": 0.0}]
    every_second = tiny_flamingo(every=2)
    assert [g["layer"] for g in every_second.gates()] == [1]


@pytest.mark.parametrize("media_chunks", ["per_series", "single"])
def test_cross_attention_says_where_the_text_can_look(media_chunks):
    model = tiny_flamingo(media_chunks)
    model.eval()
    batch = _same_length_batch(model.get_eos_token())
    out = model.cross_attention(batch)
    assert len(out["layers"]) == 2
    weights, state = out["layers"][0]["weights"], out["layers"][0]["state"]
    assert weights.shape == (3, out["input_ids"].shape[1], 64) and state.shape == out["input_ids"].shape
    last = out["attention_mask"].sum(1) - 1  # where the first answer token is predicted
    rows = torch.arange(3)
    first_marker = out["media_locations"].float().argmax(1)
    assert (state[rows, first_marker - 1] == NO_MEDIA).all()
    assert (weights[rows, first_marker - 1] == 0).all()
    assert (state[rows, first_marker] == LEARNED).all()
    torch.testing.assert_close(weights[rows, last].sum(-1), torch.ones(3), atol=1e-5, rtol=0)
    if media_chunks == "per_series":
        # released prompt: one marker per channel, one media item, so the answer position is past
        # the only item it could attend to and gets the average of the latents
        assert out["media_locations"].sum(1).tolist() == [3, 3, 3]
        assert (state[rows, last] == AVERAGE).all()
        torch.testing.assert_close(weights[rows, last], torch.full((3, 64), 1 / 64), atol=1e-6, rtol=0)
    else:
        assert out["media_locations"].sum(1).tolist() == [1, 1, 1]
        assert (state[rows, last] == LEARNED).all()
        assert weights[rows, last].std(-1).min() > 0  # not uniform

    with_answers = model.cross_attention(batch, with_answers=True)
    assert (with_answers["labels"] != -100).any(1).all()
    assert with_answers["layers"][1]["weights"].shape[1] == with_answers["input_ids"].shape[1]


def test_recorded_attention_reproduces_the_block_output():
    """The recorded weights are the ones the block used: rebuilding its output from them and the
    value projection gives the block's own result (per_series, where heads agree, and single)."""
    model = tiny_flamingo("per_series")
    model.eval()
    batch = _same_length_batch(model.get_eos_token())
    block = model.model.lang_encoder.gated_cross_attn_layers[0].attn
    seen = {}
    handle = block.register_forward_hook(lambda m, a, k, out: seen.update(media=a[1], out=out), with_kwargs=True)
    out = model.cross_attention(batch)
    handle.remove()
    weights, state = out["layers"][0]["weights"], out["layers"][0]["state"]
    media = seen["media"].flatten(1, 2)
    _, v = block.to_kv(media).chunk(2, dim=-1)
    average = block.to_out(v.mean(1))  # every head averages the same values at an AVERAGE position
    where = state == AVERAGE
    assert where.any()
    torch.testing.assert_close(seen["out"][where], average[:, None].expand_as(seen["out"])[where], atol=1e-5, rtol=1e-4)
    assert seen["out"][state == NO_MEDIA].abs().max() == 0
    assert weights[state == NO_MEDIA].abs().max() == 0


def test_token_change_and_latents():
    model = tiny_flamingo()
    series = torch.stack([b["time_series"] for b in _same_length_batch(model.get_eos_token())])
    assert model.latents(series).shape == (3, 64, 128)
    assert model.encoder_tokens(series).shape == (3, 3, 10, 128)
    assert token_change(model, series) == model.token_change(series) > 0
    assert model.token_change(series, of="tokens") > 0
    assert model.token_change(series[:1].repeat(3, 1, 1)) == 0


def test_latent_quantization_changes_the_latents_and_can_be_removed():
    model = tiny_flamingo()
    batch = _same_length_batch(model.get_eos_token())
    series = torch.stack([b["time_series"] for b in batch])
    plain = model.latents(series)
    low, high = model.series_token_range([batch])
    assert low == pytest.approx(float(plain.min())) and high == pytest.approx(float(plain.max()))
    info = model.set_token_quantization(1, "series", (low, high))
    assert info["bits"] == 1 and len(model.latents(series).unique()) == 2
    with pytest.raises(ValueError, match="series"):
        model.set_token_quantization(8, "shared", (low, high))
    model.set_token_quantization(None)
    torch.testing.assert_close(model.latents(series), plain)


def test_config_selects_the_model_with_released_settings():
    cfg = load_config("configs/train/flamingo.yaml")
    assert cfg["model"]["type"] == "flamingo" and cfg["model"]["patch_size"] == 4
    assert cfg["model"]["flamingo"]["media_chunks"] == "per_series"
    assert cfg["data"]["normalize"] == "window" and cfg["data"]["stats_text"] is True

import pytest
import torch

from efficient_tslm.data.synthetic import enginemt_like_sample, simulation_sample
from efficient_tslm.profiling import count_tokens


def _batch(eos, n=2, length=40, patch=4):
    return [simulation_sample(n, length, eos, patch_size=patch, seed=1)]


def test_answer_only_loss_equals_released_loss(make_model):
    model = make_model()
    batch = _batch(model.get_eos_token())
    model.set_loss_mode("full")
    full = model.compute_loss(batch)
    model.set_loss_mode("answer_only")
    answer_only = model.compute_loss(batch)
    torch.testing.assert_close(answer_only, full, rtol=1e-5, atol=1e-6)


def test_gradient_checkpointing_keeps_loss_and_gradients(make_model):
    model = make_model()
    model.train()
    batch = _batch(model.get_eos_token())
    model.set_loss_mode("answer_only")
    loss = model.compute_loss(batch)
    loss.backward()
    grad = model.encoder.patch_embed.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing(True)
    loss_ckpt = model.compute_loss(batch)
    loss_ckpt.backward()
    torch.testing.assert_close(loss_ckpt, loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.encoder.patch_embed.weight.grad, grad, rtol=1e-4, atol=1e-6)


def test_sdpa_matches_eager(make_model):
    eager, sdpa = make_model("eager"), make_model("sdpa")
    sdpa.load_state_dict(eager.state_dict())
    batch = _batch(eager.get_eos_token())
    torch.testing.assert_close(sdpa.compute_loss(batch), eager.compute_loss(batch), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels are Triton (GPU only)")
def test_fused_loss_matches_on_gpu(make_model):
    pytest.importorskip("liger_kernel")
    model = make_model(device="cuda")
    batch = _batch(model.get_eos_token())
    full = model.compute_loss(batch)
    model.set_loss_mode("fused")
    torch.testing.assert_close(model.compute_loss(batch), full, rtol=1e-4, atol=1e-5)


def test_patch_60_and_token_count(make_model):
    model = make_model(patch_size=60)
    batch = [enginemt_like_sample(120, model.get_eos_token(), patch_size=60)]
    tokens = count_tokens(model, batch)
    assert tokens["ts_tokens"] == 33 * 2
    assert torch.isfinite(model.compute_loss(batch))


def test_question_only_sample(make_model):
    model = make_model()
    sample = {"pre_prompt": "the engine", "time_series_text": [], "time_series": [],
              "post_prompt": "what is the trend ? Answer:", "answer": "steady rise" + model.get_eos_token()}
    model.set_loss_mode("answer_only")
    assert torch.isfinite(model.compute_loss([sample]))


def test_left_padded_generation_returns_one_string_per_sample(make_model):
    model = make_model()
    model.eval()
    batch = [simulation_sample(1, 16, "", seed=0), simulation_sample(3, 40, "", seed=1)]
    out = model.generate_left_padded(batch, max_new_tokens=3)
    assert len(out) == 2 and all(isinstance(s, str) for s in out)


def test_encoder_only_has_no_lora_group(make_model):
    model = make_model(lora=False)
    names = [g["name"] for g in model.parameter_groups()]
    assert names == ["encoder", "projector"]


def test_packed_layout_puts_each_answer_after_its_prompt(make_model):
    model = make_model()
    model.set_layout("packed")
    eos = model.get_eos_token()
    batch = [simulation_sample(1, 16, eos, seed=0), simulation_sample(3, 40, eos, seed=1)]
    batch[0]["answer"] = "steady rise" + eos
    embeds, mask, labels = model._packed_inputs(batch)
    _, prompt_mask = model.pad_and_apply_batch(batch)
    for i, s in enumerate(batch):
        n = int(prompt_mask[i].sum())
        ids = model.tokenizer(s["answer"], add_special_tokens=False).input_ids
        assert labels[i, n : n + len(ids)].tolist() == ids  # no gap, no BOS
        assert int(mask[i].sum()) == n + len(ids) and mask[i, : n + len(ids)].all()
        assert (labels[i, :n] == -100).all() and (labels[i, n + len(ids) :] == -100).all()


def test_packed_layout_loss_modes_agree(make_model):
    model = make_model()
    model.set_layout("packed")
    eos = model.get_eos_token()
    batch = [simulation_sample(1, 16, eos, seed=0), simulation_sample(3, 40, eos, seed=1)]
    full = model.compute_loss(batch)
    model.set_loss_mode("answer_only")
    torch.testing.assert_close(model.compute_loss(batch), full, rtol=1e-5, atol=1e-6)


def test_prompt_pieces_survive_a_left_padding_tokenizer(make_model):
    model = make_model()
    model.tokenizer.padding_side = "left"  # what some tokenizer configs ship with
    from efficient_tslm.models import EfficientSoftPrompt

    model = EfficientSoftPrompt(None, "cpu", llm=model.llm, tokenizer=model.tokenizer, max_patches=256)
    assert model.tokenizer.padding_side == "right"
    sample = {"pre_prompt": "the engine signal", "time_series_text": ["channel 1 mean 0.5"],
              "time_series": torch.zeros(1, 8), "post_prompt": "what is the trend of the signal ? Answer:",
              "answer": "steady rise"}
    _, mask = model.pad_and_apply_batch([sample])
    tok = model.tokenizer
    n_text = sum(len(tok(t).input_ids) for t in ["the engine signal", "channel 1 mean 0.5", sample["post_prompt"]])
    assert int(mask.sum()) == n_text + 8 // model.patch_size


def _loss_and_grads(model, batch):
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model.compute_loss(batch)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads


def test_tiled_mlp_and_encoder_checkpointing_keep_loss_and_gradients(make_model):
    eos = "</s>"
    batch = [simulation_sample(3, 64, eos, seed=2)]
    reference = make_model()
    reference.set_loss_mode("answer_only")
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    tiled = make_model()
    tiled.load_state_dict(reference.state_dict())
    tiled.set_loss_mode("answer_only")
    tiled.set_tiled_mlp(7)  # chunks much shorter than the sequence
    tiled.set_encoder_checkpointing(True)
    tiled.set_gradient_checkpointing(True)
    loss, grads = _loss_and_grads(tiled, batch)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast path is for CUDA")
def test_bf16_compute_close_to_fp32_on_gpu(make_model):
    model = make_model(device="cuda")
    model.set_loss_mode("answer_only")
    batch = [simulation_sample(3, 64, model.get_eos_token(), seed=2)]
    ref = model.compute_loss(batch).item()
    model.set_bf16_compute(True)
    assert abs(model.compute_loss(batch).item() - ref) / ref < 0.02

"""Technique 4: the channel mask, its block tables, the attention function and the model path.

Everything runs on CPU with the tiny Llama of conftest.py; FlexAttention runs its unfused reference
path there, which takes the same BlockMask as the GPU kernel."""

from __future__ import annotations

import random

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from efficient_tslm.data.enginemt import EngineMTQADataset, QAPair
from efficient_tslm.data.synthetic import simulation_sample
from efficient_tslm.models import sparse

HEAD, LINE, SERIES, QUES, ANS, PAD = (sparse.HEADER, sparse.LINE, sparse.SERIES, sparse.QUESTION,
                                      sparse.ANSWER, sparse.PAD)

sparse.register()


def random_runs(rng: random.Random, channels: int, max_series: int = 40) -> list[sparse.Run]:
    row = [(HEAD, -1, rng.randint(1, 8))]
    series = rng.randint(1, max_series)
    for c in range(channels):
        row += [(LINE, c, rng.randint(1, 6)), (SERIES, c, series)]
    return row + [(QUES, -1, rng.randint(1, 10)), (ANS, -1, rng.randint(1, 6))]


def blocks_of(block_mask) -> tuple[torch.Tensor, torch.Tensor]:
    """Kept and full blocks of a BlockMask as dense ``[B, NQ, NK]`` booleans."""
    def dense(num, idx):
        out = torch.zeros(idx.shape[0], idx.shape[2], idx.shape[3], dtype=torch.bool)
        for b in range(idx.shape[0]):
            for i in range(idx.shape[2]):
                out[b, i, idx[b, 0, i, : num[b, 0, i]].long()] = True
        return out

    full = dense(block_mask.full_kv_num_blocks, block_mask.full_kv_indices)
    return dense(block_mask.kv_num_blocks, block_mask.kv_indices) | full, full


# ------------------------------------------------------------------ the mask
def test_rules_on_a_small_layout():
    lay = sparse.layout_from_runs(
        [[(HEAD, -1, 2), (LINE, 0, 1), (SERIES, 0, 2), (LINE, 1, 1), (SERIES, 1, 2), (QUES, -1, 2), (ANS, -1, 1)]],
        length=13)
    # positions: 0-1 header, 2 line 0, 3-4 series 0, 5 line 1, 6-7 series 1, 8-9 question, 10 answer, 11-12 padding
    m = sparse.allowed(lay)[0]
    assert m[7, 0] and m[7, 1]                          # a series token sees the header
    assert m[7, 5] and m[7, 6] and not m[7, 3] and not m[7, 2]   # and its own channel only
    assert m[4, 2] and not m[2, 4]                      # causal inside a channel
    assert m[9, :10].all() and m[10, :11].all()         # question and answer see every earlier token
    assert not m[:11, 11:].any()                        # nobody attends to padding
    assert m[11, 11] and m[11].sum() == 1               # padding rows attend to themselves only


def test_runs_are_checked():
    with pytest.raises(ValueError, match="channel"):
        sparse.layout_from_runs([[(SERIES, -1, 3)]])
    with pytest.raises(ValueError, match="does not fit"):
        sparse.layout_from_runs([[(HEAD, -1, 5)]], length=4)


@pytest.mark.parametrize("block", [8, 16, 32])
@pytest.mark.parametrize("seed", range(6))
def test_block_tables_match_create_block_mask(block, seed):
    """The tables built from the layout equal the ones FlexAttention derives by evaluating every pair."""
    rng = random.Random(seed)
    lay = sparse.layout_from_runs([random_runs(rng, rng.randint(1, 5)) for _ in range(3)])
    lay = lay.padded((-lay.length) % block)
    reference = create_block_mask(sparse.mask_mod(lay), lay.kind.shape[0], 1, lay.length, lay.length,
                                  device="cpu", BLOCK_SIZE=block)
    kept, full = sparse.block_tables(lay, block)
    ref_kept, ref_full = blocks_of(reference)
    assert torch.equal(kept, ref_kept) and torch.equal(full, ref_full)
    ours_kept, ours_full = blocks_of(sparse.channel_block_mask(lay, block))
    assert torch.equal(ours_kept, ref_kept) and torch.equal(ours_full, ref_full)


def test_flex_attention_with_the_block_mask_equals_masked_sdpa():
    rng = random.Random(0)
    torch.manual_seed(0)
    lay = sparse.layout_from_runs([random_runs(rng, 3), random_runs(rng, 2)])
    lay = lay.padded((-lay.length) % 16)
    b, length = lay.kind.shape
    q = torch.randn(b, 4, length, 8, requires_grad=True)
    k = torch.randn(b, 2, length, 8, requires_grad=True)
    v = torch.randn(b, 2, length, 8, requires_grad=True)
    out = flex_attention(q, k, v, block_mask=sparse.channel_block_mask(lay, 16), enable_gqa=True)
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                                         attn_mask=sparse.allowed(lay)[:, None])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    g = torch.randn_like(out)
    for a, r in zip(torch.autograd.grad(out, (q, k, v), g), torch.autograd.grad(ref, (q, k, v), g), strict=True):
        torch.testing.assert_close(a, r, rtol=1e-4, atol=1e-5)


def test_kept_share_from_runs_equals_the_dense_count():
    rng = random.Random(3)
    lay = sparse.layout_from_runs([random_runs(rng, 4)])
    keep = sparse.allowed(lay)[0]
    causal = lay.length * (lay.length + 1) / 2
    assert sparse.kept_share(lay, 16)["kept_pairs"] == pytest.approx(float(keep.sum()) / causal)


@pytest.mark.parametrize("series, at_most", [(150, 0.19), (450, 0.09), (1500, 0.05)])
def test_enginemt_shaped_layouts_keep_few_blocks(series, at_most):
    """33 channels of 1, 3 and 10 cycles at 4 samples per token (about 5.7k, 15.6k and 50k tokens).
    The 50k case builds its tables without a 50k x 50k matrix."""
    row = [(HEAD, -1, 26)] + [r for c in range(33) for r in ((LINE, c, 20), (SERIES, c, series))] + [(QUES, -1, 30)]
    share = sparse.kept_share(sparse.layout_from_runs([row]), 128)
    assert share["kept_blocks"] <= at_most and share["kept_pairs"] < share["kept_blocks"]


def test_attention_recall_is_one_inside_the_mask():
    lay = sparse.layout_from_runs([random_runs(random.Random(1), 2)])
    keep = sparse.allowed(lay)
    probs = keep[:, None].float().expand(1, 3, -1, -1)
    probs = probs / probs.sum(-1, keepdim=True)
    torch.testing.assert_close(sparse.attention_recall(probs, keep), torch.ones(3))
    dense = torch.tril(torch.ones(lay.length, lay.length))[None, None].expand(1, 3, -1, -1)
    assert (sparse.attention_recall(dense / dense.sum(-1, keepdim=True), keep) < 1).all()


# ------------------------------------------------------------------ the model
def channel_model(make_model, **kw):
    model = make_model("flex_channel", **kw)
    model.set_layout("packed")
    model.set_loss_mode("answer_only")
    model.set_sparse_attention("channel", block_size=16, pad_multiple=16)
    return model


def masked_reference_loss(model, batch):
    """The same step through SDPA with the mask written out as a dense boolean matrix."""
    embeds, mask, labels = model._packed_inputs(batch)
    lay = sparse.layout_from_runs(model.segment_runs(batch, with_answers=True), length=embeds.shape[1])
    backbone, head = model._backbone_and_head()
    allowed = sparse.allowed(lay.to(embeds.device))[:, None]
    hidden = backbone(inputs_embeds=embeds, attention_mask=allowed, use_cache=False).last_hidden_state
    shift_labels = labels[:, 1:]
    keep = shift_labels != -100
    return F.cross_entropy(head(hidden[:, :-1][keep]).float(), shift_labels[keep])


def _batch(eos):
    return [simulation_sample(3, 40, eos, seed=1), simulation_sample(2, 24, eos, seed=2)]


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_channel_mask_needs_the_flex_channel_attention(make_model):
    with pytest.raises(ValueError, match="flex_channel"):
        make_model("sdpa").set_sparse_attention("channel")


def test_training_step_equals_sdpa_with_the_dense_mask(make_model):
    model = channel_model(make_model)
    model.train()
    batch = _batch(model.get_eos_token())
    loss = model.compute_loss(batch)
    loss.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    ref = masked_reference_loss(model, batch)
    ref.backward()
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)
    ref_grads = _grads(model)
    assert grads.keys() == ref_grads.keys() and any("lora" in n for n in grads)
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_the_mask_changes_the_loss(make_model):
    sparse_model = channel_model(make_model)
    dense = make_model("sdpa")
    dense.load_state_dict(sparse_model.state_dict())
    dense.set_layout("packed")
    dense.set_loss_mode("answer_only")
    batch = _batch(sparse_model.get_eos_token())
    with torch.no_grad():
        assert abs(sparse_model.compute_loss(batch).item() - dense.compute_loss(batch).item()) > 1e-4


def test_gradient_checkpointing_keeps_loss_and_gradients(make_model):
    model = channel_model(make_model)
    model.train()
    batch = _batch(model.get_eos_token())
    loss = model.compute_loss(batch)
    loss.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing(True)
    loss_ckpt = model.compute_loss(batch)
    loss_ckpt.backward()
    torch.testing.assert_close(loss_ckpt, loss, rtol=1e-5, atol=1e-6)
    for name, g in _grads(model).items():
        torch.testing.assert_close(g, grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_a_layout_that_disagrees_with_the_inputs_stops_the_step(make_model, monkeypatch):
    model = channel_model(make_model)
    batch = _batch(model.get_eos_token())
    real = model.segment_runs

    def off_by_one(b, with_answers):
        runs = real(b, with_answers)
        runs[0][0] = (HEAD, -1, runs[0][0][2] + 1)
        return runs

    monkeypatch.setattr(model, "segment_runs", off_by_one)
    with pytest.raises(RuntimeError, match="disagrees"):
        model.compute_loss(batch)


def test_transformers_hands_the_block_mask_through(make_model, monkeypatch):
    """Training and prefill reach the attention function with the BlockMask itself; decoding steps
    with a cache reach it without one (and run SDPA over the whole cache)."""
    seen = []
    real = sparse.flex_channel_attention

    def probe(module, query, key, value, attention_mask, **kw):
        seen.append((type(attention_mask).__name__, query.shape[2]))
        return real(module, query, key, value, attention_mask, **kw)

    from transformers import AttentionInterface

    AttentionInterface.register(sparse.ATTN_NAME, probe)
    try:
        model = channel_model(make_model)
        model.compute_loss(_batch(model.get_eos_token()))
        assert {name for name, _ in seen} == {"BlockMask"}
        seen.clear()
        model.eval()
        model.generate_sparse(simulation_sample(2, 24, "", seed=3), max_new_tokens=3)
        layers = model.llm.config.num_hidden_layers
        prefill, decode = seen[:layers], seen[layers:]
        assert all(name == "BlockMask" and q > 1 for name, q in prefill)
        assert decode and all(name == "NoneType" and q == 1 for name, q in decode)
    finally:
        AttentionInterface.register(sparse.ATTN_NAME, real)


def test_released_layout_is_refused(make_model):
    model = channel_model(make_model)
    model.set_layout("released")
    with pytest.raises(ValueError, match="packed"):
        model.compute_loss(_batch(model.get_eos_token()))


def test_generation_with_the_cache_equals_recomputing_under_the_mask(make_model):
    """Prefill with the BlockMask, then decode against the cache = recompute the whole masked
    sequence at every step, with the generated tokens as answer tokens."""
    model = channel_model(make_model)
    model.eval()
    sample = simulation_sample(2, 24, "", seed=3)
    text = model.generate_sparse(sample, max_new_tokens=5)

    embeds, _ = model.pad_and_apply_batch([sample])
    runs = model.segment_runs([sample], with_answers=False)[0]
    embed = model.llm.get_input_embeddings()
    ids: list[int] = []
    with torch.no_grad():
        for _ in range(5):
            cur = torch.cat([embeds, embed(torch.tensor([ids]))], dim=1) if ids else embeds
            lay = sparse.layout_from_runs([runs + ([(ANS, -1, len(ids))] if ids else [])])
            block_mask = sparse.channel_block_mask(lay.padded((-lay.length) % 16), 16, seq_len=lay.length)
            ids.append(int(model.llm(inputs_embeds=cur, attention_mask=block_mask).logits[0, -1].argmax()))
            if ids[-1] == model.tokenizer.eos_token_id:
                break
    assert text == model.tokenizer.decode(ids, skip_special_tokens=True)


# ------------------------------------------------------------------ the long history
def _h5(tmp_path, windows=12):
    rng = np.random.default_rng(0)
    path = tmp_path / "time_series_data.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("seq_data", data=rng.normal(size=(windows, 600, 33)))
    return path


def test_history_keeps_the_requested_steps_of_every_cycle(tmp_path):
    path = _h5(tmp_path)
    pair = QAPair(row=0, ids=tuple(range(1, 11)), stage=3, attribute="close", question="what is the trend ?", answer="a")
    short = EngineMTQADataset([pair], path, normalize="none")[0]
    full = EngineMTQADataset([pair], path, normalize="none", history_steps=600)[0]
    assert short["time_series"].shape == (33, 600) and full["time_series"].shape == (33, 6000)
    assert "60 time steps from each" in short["pre_prompt"] and "600 time steps from each" in full["pre_prompt"]
    with h5py.File(path) as f:
        seq = f["seq_data"][:]
    np.testing.assert_allclose(full["time_series"][:, 600:1200].numpy(), seq[1].T, rtol=1e-6)
    np.testing.assert_allclose(short["time_series"][:, 60:120].numpy(), seq[1, :60].T, rtol=1e-6)
    with pytest.raises(ValueError, match="history_steps"):
        EngineMTQADataset([pair], path, history_steps=601)


# ------------------------------------------------------------------ G1: the compiled kernel on a GPU
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (check G1)")


def enginemt_runs(series: int, channels: int = 33) -> list[sparse.Run]:
    """EngineMT's shape: a 28-token header, per channel a 19-token line and its series tokens, a
    39-token question and a 2-token answer (Llama-3.2 token counts of data/enginemt.py's prompt)."""
    row = [(HEAD, -1, 28)] + [r for c in range(channels) for r in ((LINE, c, 19), (SERIES, c, series))]
    return row + [(QUES, -1, 39), (ANS, -1, 2)]


def check_kernel(device: str, dtype: torch.dtype, runs, heads: int, kv_heads: int, head_dim: int, block: int,
                 tol: float) -> None:
    """The attention call the model makes against float32 SDPA with the mask written out: output within
    ``tol``, gradients within ``tol`` times the largest reference gradient."""
    layout = sparse.layout_from_runs([runs]).to(device)
    n = layout.length
    torch.manual_seed(0)
    q = torch.randn(1, heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, kv_heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, kv_heads, n, head_dim, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(1, heads, n, head_dim, device=device, dtype=dtype)
    block_mask = sparse.channel_block_mask(layout.padded((-n) % block), block, seq_len=n)
    out = sparse.flex_kernel(torch.device(device))(q, k, v, block_mask=block_mask, enable_gqa=True)
    grads = torch.autograd.grad(out, (q, k, v), g)
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
    rep = heads // kv_heads
    ref = F.scaled_dot_product_attention(q32, k32.repeat_interleave(rep, 1), v32.repeat_interleave(rep, 1),
                                         attn_mask=sparse.allowed(layout)[:, None])
    ref_grads = torch.autograd.grad(ref, (q32, k32, v32), g.float())
    err = float((out.float() - ref).abs().max())
    assert err <= tol, f"output error {err:.3g} > {tol}"
    for name, a, r in zip("qkv", grads, ref_grads, strict=True):
        rel = float((a.float() - r).abs().max() / r.abs().max())
        assert rel <= tol, f"d{name}: error {rel:.3g} of the largest gradient > {tol}"


def test_the_g1_check_itself_on_cpu():
    """The same check through the unfused path in float32, so the check is known to work before the GPU run."""
    check_kernel("cpu", torch.float32, enginemt_runs(8, channels=6), heads=4, kv_heads=2, head_dim=16, block=16,
                 tol=1e-4)


@cuda
@pytest.mark.parametrize("series", [40, 150])  # about 2.0k and 5.6k tokens
def test_g1_compiled_kernel_in_bf16(series):
    """G1: compiled FlexAttention, bf16, Llama-3.2-1B's heads, forward and backward; pass line 2e-2."""
    check_kernel("cuda", torch.bfloat16, enginemt_runs(series), heads=32, kv_heads=8, head_dim=64, block=128,
                 tol=2e-2)


@cuda
def test_g1_training_step_on_cuda(make_model):
    """The model's step through the compiled kernel equals SDPA with the mask written out (float32 tiny
    Llama with head dim 16, LoRA, two samples of different lengths)."""
    model = make_model("flex_channel", device="cuda", hidden=64)
    model.set_layout("packed")
    model.set_loss_mode("answer_only")
    model.set_sparse_attention("channel", block_size=128, pad_multiple=128)
    model.train()
    batch = _batch(model.get_eos_token())
    loss = model.compute_loss(batch)
    loss.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    ref = masked_reference_loss(model, batch)
    ref.backward()
    torch.testing.assert_close(loss, ref, rtol=1e-4, atol=1e-5)
    for name, g in _grads(model).items():
        torch.testing.assert_close(grads[name], g, rtol=1e-3, atol=1e-5, msg=name)

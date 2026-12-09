"""DeepStack for time-series tokens (EfficientSoftPrompt.enable_deepstack) on the tiny Llama."""

from __future__ import annotations

import pytest
import torch

from efficient_tslm.data.synthetic import simulation_sample
from efficient_tslm.models import sparse


def batch():
    # different channel counts and lengths, so prompts differ in length and padding is exercised
    return [simulation_sample(2, 40, "", seed=0), simulation_sample(3, 24, "", seed=1)]


def series_positions(model, samples, with_answers=False):
    layout = sparse.layout_from_runs(model.segment_runs(samples, with_answers=with_answers))
    return layout.kind == sparse.SERIES


def randomize(model, std=0.3):
    with torch.no_grad():
        for deep in model.projector.deep:
            torch.nn.init.normal_(deep[1].weight, std=std)
            torch.nn.init.normal_(deep[1].bias, std=std)


def layer_outputs(model, samples):
    """Output of every decoder layer as the next layer gets it (after the DeepStack hooks; the
    ``hidden_states`` of the model output are taken before forward hooks run)."""
    outs = []
    hooks = [layer.register_forward_hook(lambda m, a, out: outs.append(out[0] if isinstance(out, tuple) else out))
             for layer in model._decoder().layers]
    try:
        with torch.no_grad():
            embeds, mask = model.pad_and_apply_batch(samples)
            model.llm(inputs_embeds=embeds, attention_mask=mask)
    finally:
        for h in hooks:
            h.remove()
    return outs


def test_deepstack_starts_identical_to_the_model_without_it(make_model):
    plain, stacked = make_model(patch_size=4, seed=3, layers=3), make_model(patch_size=4, seed=3, layers=3)
    stacked.enable_deepstack((1, 3))
    plain.eval(), stacked.eval()
    with torch.no_grad():
        assert torch.equal(plain.compute_loss(batch()), stacked.compute_loss(batch()))
    assert plain.generate_left_padded(batch(), max_new_tokens=3) == stacked.generate_left_padded(batch(), max_new_tokens=3)


def test_deepstack_keeps_the_encoder_and_its_fast_path_unchanged(make_model):
    plain, stacked = make_model(patch_size=4, seed=3, layers=3), make_model(patch_size=4, seed=3, layers=3)
    stacked.enable_deepstack((1, 3))
    plain.eval(), stacked.eval()
    # no hooks on encoder layers: PyTorch skips its fused evaluation path for layers with hooks
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in stacked.encoder.encoder.layers)
    x = torch.randn(3, 40)
    with torch.no_grad():
        assert torch.equal(plain.encoder(x), stacked.encoder(x))
        assert torch.equal(plain.pad_and_apply_batch(batch())[0], stacked.pad_and_apply_batch(batch())[0])
    assert sorted(stacked._deep_features) == [1, 3]


def test_deepstack_adds_at_series_positions_after_its_decoder_layer(make_model):
    model = make_model(patch_size=4, layers=3)
    model.enable_deepstack((1, 3))
    model.eval()
    samples = batch()
    before = layer_outputs(model, samples)
    randomize(model)
    after = layer_outputs(model, samples)
    where = series_positions(model, samples)
    changed_0 = (after[0] - before[0]).abs().amax(-1) > 0
    assert torch.equal(changed_0, where)                  # level 0: only the series positions after layer 0
    assert ((after[2] - before[2]).abs().amax(-1) > 0)[~where].any()   # and the later layers read it


def test_deepstack_positions_follow_left_padding_in_generation(make_model):
    model = make_model(patch_size=4, layers=3)
    model.enable_deepstack((1, 3))
    model.eval()
    samples = batch()
    seen = []
    hook = model._decoder().layers[0].register_forward_hook(lambda m, a, out: seen.append(model._deep_active))
    try:
        model.generate_left_padded(samples, max_new_tokens=2)
    finally:
        hook.remove()
    rows, cols, values = seen[0]                                  # the prompt step
    assert all(step is None for step in seen[1:])                 # decoding steps get nothing
    runs = model.segment_runs(samples, with_answers=False)
    lengths = [sum(n for _, _, n in r) for r in runs]
    longest = max(lengths)
    for i, r in enumerate(runs):
        pos, expect = longest - lengths[i], []
        for kind, _, n in r:
            if kind == sparse.SERIES:
                expect += list(range(pos, pos + n))
            pos += n
        assert cols[rows == i].tolist() == expect
    assert values[0].shape[0] == len(rows)


def test_deepstack_positions_when_the_header_is_hidden_in_generation(make_model):
    from efficient_tslm.eval.flow import PRE, generate_hiding

    model = make_model(patch_size=4, layers=3)
    model.enable_deepstack((1, 3))
    model.eval()
    # generate_hiding wants every series of a batch at one length; the channel counts still differ
    samples = [simulation_sample(2, 40, "", seed=0), simulation_sample(3, 40, "", seed=1)]
    seen = []
    hook = model._decoder().layers[0].register_forward_hook(lambda m, a, out: seen.append(model._deep_active))
    try:
        generate_hiding(model, samples, hide=(PRE,), max_new_tokens=1)
    finally:
        hook.remove()
    rows, cols, _ = seen[0]
    lengths = [sum(n for _, _, n in r) for r in model.segment_runs(samples, with_answers=False)]
    expect = series_positions(model, samples)
    for i, n in enumerate(lengths):
        left = max(lengths) - n
        assert (cols[rows == i] - left).tolist() == expect[i].nonzero().flatten().tolist()


def test_deepstack_trains_at_the_series_positions_of_packed_rows(make_model):
    model = make_model(patch_size=4, layers=3)
    model.enable_deepstack((1, 3))
    model.train()
    samples = batch()
    seen = []
    hook = model._decoder().layers[0].register_forward_hook(lambda m, a, out: seen.append(model._deep_active))
    try:
        model.compute_loss(samples).backward()
    finally:
        hook.remove()
    rows, cols, _ = seen[0]
    where = series_positions(model, samples, with_answers=True)
    assert torch.equal(torch.stack([rows, cols]).cpu(), where.nonzero().T)
    grads = [deep[1].weight.grad for deep in model.projector.deep]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    assert "deep.1.1.weight" in model.projector.state_dict()      # saved with the projector
    assert model._deep_batch is None                              # used once


def test_deepstack_rejects_levels_that_reach_nothing(make_model):
    with pytest.raises(ValueError):
        make_model(patch_size=4, layers=2).enable_deepstack((1, 3))   # level 1 would follow the last layer
    with pytest.raises(ValueError):
        make_model(patch_size=4, layers=3).enable_deepstack((6,))     # the encoder has layers 0-5

import torch

from efficient_tslm.data.synthetic import simulation_sample
from efficient_tslm.eval.flow import (
    ANSWER,
    CHANNEL_TEXT,
    KINDS,
    QUESTION,
    SERIES,
    attention_mass,
    forward_with_answer,
    generate_hiding,
    prompt_kinds,
)


def _sample(model, n=3, length=40):
    return simulation_sample(n, length, model.get_eos_token(), patch_size=model.patch_size, seed=1)


def test_layout_matches_the_assembled_prompt(make_model):
    model = make_model()
    sample = _sample(model)
    kinds, channels = prompt_kinds(model, sample)
    _, mask = model.pad_and_apply_batch([sample])
    assert len(kinds) == int(mask.sum())
    assert int((kinds == SERIES).sum()) == 3 * 40 // model.patch_size
    assert kinds[-1] == QUESTION and set(channels[kinds == SERIES].tolist()) == {0, 1, 2}
    # each channel's text comes right before its own series tokens
    first_series = int((kinds == SERIES).nonzero()[0])
    assert kinds[first_series - 1] == CHANNEL_TEXT and channels[first_series - 1] == channels[first_series]


def test_attention_mass_sums_to_one_and_respects_causality(make_model):
    model = make_model().eval()
    out = forward_with_answer(model, _sample(model))
    kinds = out["kinds"]
    assert kinds[out["answer_rows"][0]] == QUESTION and (kinds[out["answer_rows"][1:]] == ANSWER).all()
    assert len(out["hidden_states"]) == 3 and len(out["attentions"]) == 2
    answer_to, flow = attention_mass(out["attentions"][0][0], kinds, out["answer_rows"])
    assert answer_to.shape == (4, len(KINDS)) and flow.shape == (len(KINDS), len(KINDS))
    torch.testing.assert_close(answer_to.sum(-1), torch.ones(4), atol=1e-4, rtol=0)
    torch.testing.assert_close(flow.sum(-1), torch.ones(len(KINDS)), atol=1e-4, rtol=0)
    # the header comes first, so it can only attend to itself; nothing before the answer sees it
    assert flow[0, 0] > 0.999 and float(flow[:ANSWER, ANSWER].max()) == 0.0


def test_hiding_nothing_equals_plain_generation_and_hiding_changes_the_mask(make_model):
    model = make_model().eval()
    batch = [_sample(model), _sample(model, n=2)]
    assert generate_hiding(model, batch, (), 4) == model.generate_left_padded(batch, max_new_tokens=4)
    seen = {}
    original = model.llm.generate
    model.llm.generate = lambda **kw: seen.update(mask=kw["attention_mask"]) or original(**kw)
    generate_hiding(model, batch, (SERIES,), 4)
    kinds, _ = prompt_kinds(model, batch[0])
    assert int(seen["mask"][0].sum()) == int((kinds != SERIES).sum())

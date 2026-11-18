import importlib.util
from pathlib import Path

import pytest
import torch

from efficient_tslm.data.enginemt import QAPair
from efficient_tslm.data.synthetic import enginemt_like_sample
from efficient_tslm.eval.select import matched_donors
from efficient_tslm.interp import (
    AttentionEdgeKnockout,
    ResidualPatcher,
    ResidualRecorder,
    answer_logprobs,
    assemble,
    edge_mask,
    forward_hidden,
    knockout,
    with_answers,
)
from efficient_tslm.interp.segments import SEGMENT_ID

CHANNELS, LENGTH, PATCH = 3, 40, 4


def _batch(eos="", seed=0):
    a = enginemt_like_sample(LENGTH, eos, channels=CHANNELS, patch_size=PATCH, answer_words=8, seed=seed)
    b = enginemt_like_sample(LENGTH, eos, channels=CHANNELS, patch_size=PATCH, answer_words=16, seed=seed + 1)
    b["post_prompt"] = "What is the trend?\nAnswer:"  # a shorter row, so the batch is padded
    return [a, b]


def _other_series(batch, seed=7):
    g = torch.Generator().manual_seed(seed)
    return [dict(s, time_series=torch.randn(s["time_series"].shape, generator=g)) for s in batch]


def _readout_hidden(model, asm):
    h = forward_hidden(model, asm)
    return h[torch.arange(h.size(0)), asm.readout]


def test_assemble_matches_released_inputs_and_labels_segments(make_model):
    model = make_model(lora=False)
    batch = _batch()
    embeds, mask = model.pad_and_apply_batch(batch)
    asm = assemble(model, batch)
    torch.testing.assert_close(asm.embeds, embeds)
    assert torch.equal(asm.mask, mask)
    for row in range(len(batch)):
        seg = asm.segment[row]
        assert (seg == SEGMENT_ID["series"]).sum() == CHANNELS * LENGTH // PATCH
        assert (seg == SEGMENT_ID["cue"]).sum() == 2  # "Answer" ":" in the word-level vocab
        assert (seg[asm.lengths[row]:] == SEGMENT_ID["pad"]).all()
        # every channel's text comes right before that channel's series
        for c in range(CHANNELS):
            pos = (asm.channel[row] == c).nonzero().squeeze(1)
            kinds = seg[pos].tolist()
            assert kinds == sorted(kinds, key=lambda k: k == SEGMENT_ID["series"])


def test_answer_logprobs_match_packed_training_loss(make_model):
    model = make_model(lora=False)
    model.set_layout("packed")
    model.set_loss_mode("answer_only")
    batch = _batch(model.get_eos_token())
    asm = with_answers(model, assemble(model, batch), [s["answer"] for s in batch])
    total, _ = answer_logprobs(model, asm, forward_hidden(model, asm))
    n_tokens = (asm.labels != -100).sum()
    torch.testing.assert_close(-total.sum() / n_tokens, model.compute_loss(batch), rtol=1e-5, atol=1e-6)


def test_series_knockout_makes_readout_independent_of_the_series(make_model):
    model = make_model(lora=False)
    batch, other = _batch(), _other_series(_batch())
    plain = _readout_hidden(model, assemble(model, batch))
    plain_other = _readout_hidden(model, assemble(model, other))
    assert not torch.allclose(plain, plain_other)
    ko = _readout_hidden(model, knockout(assemble(model, batch), ["series"]))
    ko_other = _readout_hidden(model, knockout(assemble(model, other), ["series"]))
    torch.testing.assert_close(ko, ko_other)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_edge_knockout_to_series_in_all_layers_equals_segment_knockout(make_model, attn):
    model = make_model(attn=attn, lora=False)
    asm = assemble(model, _batch())
    series = asm.where("series")
    block = edge_mask(asm, ~series, series)
    with AttentionEdgeKnockout(model, block):
        edges = _readout_hidden(model, asm)
    torch.testing.assert_close(edges, _readout_hidden(model, knockout(asm, ["series"])), rtol=1e-5, atol=1e-5)
    # the hooks are gone afterwards
    assert not torch.allclose(_readout_hidden(model, asm), edges)


def test_patching_every_position_after_a_layer_transplants_the_other_run(make_model):
    model = make_model(lora=False)
    a, b = assemble(model, _batch()), assemble(model, _other_series(_batch()))
    with ResidualRecorder(model, layers=[0]) as rec:
        target = forward_hidden(model, b)
    everywhere = torch.ones_like(a.mask, dtype=torch.bool)
    with ResidualPatcher(model, {0: (everywhere, rec.states[0])}):
        patched = forward_hidden(model, a)
    torch.testing.assert_close(patched, target)


def test_matched_donors_share_the_question_not_the_signal():
    def pair(row, ids, q, a):
        return QAPair(row=row, ids=ids, stage=2, attribute="close", question=q, answer=a)

    chosen = [pair(0, (1,), "q1", "a"), pair(1, (2,), "q1", "b"), pair(2, (3,), "q1", "a"),
              pair(3, (1,), "q2", "a"), pair(4, (4,), "q3", "a")]
    groups = [1, 2, 3, 1, 4]
    donors = matched_donors(chosen, groups)
    assert donors[0] == 1 and donors[2] == 1  # same question, different answer preferred
    assert donors[1] in (0, 2)
    assert donors[3] is None and donors[4] is None


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "modality_ablation.py"
    spec = importlib.util.spec_from_file_location("modality_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_interaction_sign_separates_redundant_from_synergistic_parts():
    script = _script()

    def records(lp_by_cond):
        return [{"index": i, "stage": 1, "attribute": "open", "group": i, "condition": c, "lp": lp, "lp_donor": None}
                for c, lp in lp_by_cond.items() for i in range(20)]

    conds = ["full", "no_series", "no_stats", "no_series_stats"]
    # redundant: either part alone is enough
    red = script.summarize(records({"full": 0.0, "no_series": 0.0, "no_stats": 0.0, "no_series_stats": -2.0}), conds)
    # synergistic: both parts are needed
    syn = script.summarize(records({"full": 0.0, "no_series": -2.0, "no_stats": -2.0, "no_series_stats": -2.0}), conds)
    assert red["stage1_understanding"]["interactions"]["series x stats"]["lp"]["interaction"] == pytest.approx(-2.0)
    assert syn["stage1_understanding"]["interactions"]["series x stats"]["lp"]["interaction"] == pytest.approx(2.0)


def test_script_conditions_build_and_score_on_the_tiny_model(make_model):
    script = _script()
    model = make_model(lora=False)
    batch = _batch()
    donors = _other_series(_batch(seed=3))
    means = {False: torch.zeros(CHANNELS * LENGTH // PATCH, model.llm.config.hidden_size)}
    for cond in script.CONDITIONS:
        asm, built = script.build_inputs(model, batch, donors, [False, False], means, cond)
        lp, opt = script.score(model, asm, ["a", "b"], closed=True)
        assert len(lp) == 2 and len(opt[0]) == 5
        if script.CONDITIONS[cond][2] == "bare":
            assert built[0]["time_series_text"][0] == "Channel 1:"

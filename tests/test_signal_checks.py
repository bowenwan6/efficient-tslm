import gzip
import json

import h5py
import numpy as np
import pytest
import torch

from efficient_tslm.data.enginemt import dataset_from_config, read_pairs
from efficient_tslm.eval.paired import cluster_bootstrap, question_type, signal_groups
from efficient_tslm.eval.probe import token_change
from efficient_tslm.eval.select import choose_test_pairs, donor_indices, positions_of_records
from efficient_tslm.utils import read_jsonl


@pytest.fixture
def toy(tmp_path):
    rng = np.random.default_rng(0)
    seq = rng.standard_normal((40, 600, 33)) + rng.standard_normal((40, 1, 33))  # windows differ in level
    with h5py.File(tmp_path / "time_series_data.h5", "w") as f:
        f["seq_data"] = seq
    lines = []
    for w in range(1, 7):
        lines.append({"id": str(w), "name": [], "conversations": [
            {"from": "human", "stage": "2", "attribute": "close", "value": "What is the health status of fan of the given engine signal in one cycle? <ts> a: Health\n b: Fault\n"},
            {"from": "gpt", "value": "b"},
            {"from": "human", "stage": "2", "attribute": "close", "value": "What is the health status of LPC of the given engine signal in one cycle? <ts> a: Health\n b: Fault\n"},
            {"from": "gpt", "value": "b"},
            {"from": "human", "stage": "1", "attribute": "open", "value": "What does the signal show? <ts>"},
            {"from": "gpt", "value": "steady rise"}]})
    for start in (10, 12, 30):
        lines.append({"id": [str(i) for i in range(start, start + 10)], "name": [], "conversations": [
            {"from": "human", "stage": "3", "attribute": "close", "value": "what is the qualitative condition of the engine? <ts> a: Good\n b: Bad\n"},
            {"from": "gpt", "value": "a"}]})
    (tmp_path / "test_qa.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return tmp_path, seq, read_pairs(tmp_path / "test_qa.jsonl")


def test_prompt_and_scaling_switches(toy):
    root, seq, pairs = toy
    default = dataset_from_config(pairs, {"root": str(root)})[0]
    plain = dataset_from_config(pairs, {"root": str(root), "stats_text": False, "normalize": "none"})[0]
    assert "mean" in default["time_series_text"][0] and plain["time_series_text"][0] == "Channel 1:"
    assert abs(float(default["time_series"][0].mean())) < 1e-4
    np.testing.assert_allclose(plain["time_series"].numpy(), seq[0].T.astype(np.float32), rtol=1e-6)
    with pytest.raises(ValueError):
        dataset_from_config(pairs, {"root": str(root), "normalize": "channel"})


def test_question_selection_and_identity(toy):
    _, _, pairs = toy
    asked = choose_test_pairs(pairs, 0, 0)
    assert [p.stage for p in asked] == sorted(p.stage for p in pairs)
    assert {p.stage for p in choose_test_pairs(pairs, 0, 0, stages=[1, 2])} == {1, 2}
    # one record holds two stage-2 questions with the same answer: (row, stage, answer) is not a key
    assert len({(p.row, p.stage, p.answer) for p in asked}) < len(asked)
    written = [p for kind in ("close", "open") for p in asked if p.attribute == kind]
    records = [{"row": p.row, "stage": p.stage, "reference": p.answer.strip()} for p in written]
    positions = positions_of_records(records, asked)
    assert [asked[i] for i in positions] == written
    indexed = [{**r, "index": i} for r, i in zip(records, positions)]
    assert positions_of_records(indexed[::-1], asked) == positions[::-1]
    with pytest.raises(ValueError):
        positions_of_records(records[1:], asked)
    donors = donor_indices(asked)
    assert all(asked[d].stage == p.stage and asked[d].row != p.row for p, d in zip(asked, donors))


def test_groups_and_cluster_bootstrap(toy):
    _, _, pairs = toy
    groups = signal_groups(pairs)
    by_stage3 = [g for p, g in zip(pairs, groups) if p.stage == 3]
    assert by_stage3[0] == by_stage3[1] != by_stage3[2]          # histories 10-19 and 12-21 share windows
    assert question_type(pairs[0]) == "health of fan" and question_type(pairs[-1]) == "condition"
    mean, low, high = cluster_bootstrap([1.0, 1.0, 0.0, 0.0], [0, 0, 1, 1], resamples=2000)
    assert mean == 0.5 and low == 0.0 and high == 1.0             # two groups: the interval spans everything
    _, low_q, high_q = cluster_bootstrap([1.0, 1.0, 0.0, 0.0], [0, 1, 2, 3], resamples=2000)
    assert (high_q - low_q) <= (high - low)


def test_token_change_detects_a_constant_encoder(make_model):
    model = make_model(patch_size=4, lora=False)
    series = torch.randn(6, 3, 40)
    alive = token_change(model, series)
    assert alive > 0.05
    for layer in model.encoder.encoder.layers:                     # every layer outputs its normalised bias only
        torch.nn.init.zeros_(layer.norm2.weight)
    assert token_change(model, series) < 1e-6 < alive


def test_read_jsonl_plain_or_gzip(tmp_path):
    rows = [{"a": 1}, {"a": 2}]
    with gzip.open(tmp_path / "predictions.jsonl.gz", "wt") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    assert read_jsonl(tmp_path / "predictions.jsonl") == rows == read_jsonl(tmp_path / "predictions.jsonl.gz")


def test_statistics_text_dropout_is_per_sample_and_training_only(toy):
    root, _, pairs = toy
    cfg = {"root": str(root), "normalize": "none", "stats_text_dropout": 0.5}
    train = dataset_from_config(pairs, cfg, train=True)
    shown = [train[i]["stats_text_shown"] for i in range(len(train))]
    assert 0 < sum(shown) < len(shown)                                   # some with, some without
    assert shown == [train[i]["stats_text_shown"] for i in range(len(train))]   # the same choice every time
    assert all(("mean" in train[i]["time_series_text"][0]) == shown[i] for i in range(len(train)))
    evaluation = dataset_from_config(pairs, cfg)                          # evaluation ignores the dropout
    assert all(evaluation[i]["stats_text_shown"] for i in range(len(evaluation)))
    other_seed = dataset_from_config(pairs, cfg, train=True, seed=1)
    assert [other_seed[i]["stats_text_shown"] for i in range(len(pairs))] != shown


def test_fake_quant_levels_and_identity():
    from efficient_tslm.models.softprompt import fake_quant

    x = torch.linspace(-1.0, 3.0, 1001)
    assert fake_quant(x, -1.0, 3.0, 2).unique().numel() == 4
    assert fake_quant(x, 0.0, 1.0, 1).unique().tolist() == [0.0, 1.0]     # clipped to the range
    assert torch.allclose(fake_quant(x, -1.0, 3.0, 16), x, atol=1e-4)
    assert fake_quant(x, 1.0, 1.0, 8) is x                                 # empty range: left alone


def test_token_quantization_hooks(make_model):
    from efficient_tslm.data.synthetic import simulation_sample

    model = make_model(patch_size=4, lora=False)
    batch = [simulation_sample(2, 40, "")]
    plain, _ = model.pad_and_apply_batch(batch)
    low, high = model.series_token_range([batch])
    assert low < high
    info = model.set_token_quantization(1, "series", (low, high))
    coarse, _ = model.pad_and_apply_batch(batch)
    assert info["bits"] == 1 and not torch.allclose(coarse, plain)
    series_values = model.projector(model.encoder(batch[0]["time_series"].to(model.device))).unique()
    assert series_values.numel() <= 2                                      # one bit: two levels
    shared = model.set_token_quantization(8, "shared", (low, high))
    assert shared["series_range"] == shared["text_range"]
    assert model.set_token_quantization(None) is None
    restored, _ = model.pad_and_apply_batch(batch)
    assert torch.allclose(restored, plain)
    with pytest.raises(ValueError):
        model.set_token_quantization(8, "series")


def test_weight_rounding_stays_within_half_a_step_of_each_row_or_group():
    from efficient_tslm.models.softprompt import fake_quant_weight

    torch.manual_seed(0)
    w = torch.randn(6, 32)
    for bits, group in ((8, None), (4, 8), (2, 16)):
        q = fake_quant_weight(w, bits, group)
        assert q.dtype == w.dtype and q.shape == w.shape
        blocks, original = (q, w) if group is None else (q.reshape(-1, group), w.reshape(-1, group))
        step = (original.amax(1) - original.amin(1)) / (2**bits - 1)
        assert ((blocks - original).abs().amax(1) <= step / 2 + 1e-6).all()
        assert max(b.unique().numel() for b in blocks) <= 2**bits
    with pytest.raises(ValueError):
        fake_quant_weight(w, 4, 12)


def test_llm_weight_quantization_merges_lora_once_and_rounds_only_decoder_layers(make_model):
    from efficient_tslm.data.synthetic import simulation_sample

    model = make_model(patch_size=4, lora=True)
    for name, p in model.llm.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.05)      # LoRA B starts at zero; make the adapters count
    model.eval()
    batch = [simulation_sample(2, 40, "")]
    embedding = model.llm.get_input_embeddings().weight.detach().clone()
    with torch.no_grad():
        embeds, mask = model.pad_and_apply_batch(batch)
        before = model.llm(inputs_embeds=embeds, attention_mask=mask).logits
        info = model.quantize_llm_weights(16)       # 16 bits: the merge alone, rounding negligible
        after = model.llm(inputs_embeds=embeds, attention_mask=mask).logits
    assert info["lora_merged"] and info["layers"] == 2 * 7
    assert torch.allclose(after, before, atol=1e-3)  # the adapters count once
    model = make_model(patch_size=4, lora=True)
    info = model.quantize_llm_weights(4, group_size=16)
    rounded = [m.weight for n, m in model.llm.named_modules()
               if isinstance(m, torch.nn.Linear) and ".layers." in n and "lora_" not in n]
    assert len(rounded) == info["layers"] == 14
    assert all(g.unique().numel() <= 16 for w in rounded for g in w.detach().reshape(-1, 16))
    assert torch.equal(model.llm.get_input_embeddings().weight, embedding)


def test_statistics_text_mismatch_shows_another_samples_statistics(toy):
    root, seq, pairs = toy
    cfg = {"root": str(root), "normalize": "none", "stats_text_mismatch": 0.5}
    train = dataset_from_config(pairs, cfg, train=True)
    own = [train[i]["stats_text_own"] for i in range(len(train))]
    assert 0 < sum(own) < len(own)
    for i, sample in enumerate(train[j] for j in range(len(train))):
        true_mean = float(sample["time_series"][0].mean())
        stated = float(sample["time_series_text"][0].split("mean ")[1].split(",")[0])
        assert (abs(stated - true_mean) < 1e-3) == own[i]                 # the series is always the sample's own
        if not own[i]:
            assert pairs[train.stats_donor(i)].stage == pairs[i].stage
    assert all(dataset_from_config(pairs, cfg)[i]["stats_text_own"] for i in range(len(pairs)))
    with pytest.raises(ValueError):
        dataset_from_config(pairs, {"root": str(root), "stats_text_dropout": 0.6, "stats_text_mismatch": 0.6}, train=True)


def test_position_embedding_can_start_small(make_model):
    model = make_model()
    assert 0.8 < float(model.encoder.pos_embed.detach().std()) < 1.2
    model.reinit_position_embedding(0.02)
    assert 0.01 < float(model.encoder.pos_embed.detach().std()) < 0.03
    model.reinit_position_embedding(0.0)
    assert float(model.encoder.pos_embed.detach().abs().max()) == 0.0


def test_token_norm_fixes_the_length_of_series_tokens(make_model):
    model = make_model()
    out = model.projector(torch.randn(2, 5, model.encoder.patch_embed.out_channels))
    model.set_token_norm(0.9)
    fixed = model.projector(torch.randn(2, 5, model.encoder.patch_embed.out_channels))
    torch.testing.assert_close(fixed.norm(dim=-1), torch.full((2, 5), 0.9), rtol=1e-4, atol=1e-5)
    model.set_token_norm(None)
    assert model.projector(torch.zeros(2, 5, model.encoder.patch_embed.out_channels)).shape == out.shape
    assert model._token_norm_hook is None

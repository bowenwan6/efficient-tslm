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

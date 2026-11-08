import json

import h5py
import numpy as np
import pytest

from efficient_tslm.data.denoise import wavelet_denoise
from efficient_tslm.data.enginemt import EngineMTQADataset, clean_question, read_pairs, read_rows
from efficient_tslm.data.splits import clean_test_rows, overlapping_windows


@pytest.fixture
def toy_enginemt(tmp_path):
    rng = np.random.default_rng(0)
    seq = rng.standard_normal((30, 600, 33))
    with h5py.File(tmp_path / "time_series_data.h5", "w") as f:
        f["seq_data"] = seq
        f["data_ID"] = np.arange(1, 31)
    lines = [
        {"id": "3", "name": "3.csv", "conversations": [
            {"from": "human", "stage": "2", "attribute": "close", "value": "What is the health status of fan ? <ts> a: Health\n b: Fault\n"},
            {"from": "gpt", "value": "b"}]},
        {"id": [str(i) for i in range(11, 21)], "name": [], "conversations": [
            {"from": "human", "stage": "4", "attribute": "open", "value": "Given <ts>, what should be done?"},
            {"from": "gpt", "value": "Inspect the fan."}]},
    ]
    (tmp_path / "test_qa.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return tmp_path, seq


def test_read_pairs_and_samples(toy_enginemt):
    root, seq = toy_enginemt
    pairs = read_pairs(root / "test_qa.jsonl")
    assert [p.stage for p in pairs] == [2, 4] and pairs[1].ids == tuple(range(11, 21))
    ds = EngineMTQADataset(pairs, root / "time_series_data.h5", eos_token="</s>")
    single, history = ds[0], ds[1]
    assert single["time_series"].shape == (33, 600) and len(single["time_series_text"]) == 33
    # window id 3 is row 2; series are z-scored per channel
    expected = (seq[2, :, 0] - seq[2, :, 0].mean()) / seq[2, :, 0].std()
    np.testing.assert_allclose(single["time_series"][0].numpy(), expected, atol=1e-5)
    # a 10-window history keeps the first 60 steps of each window
    raw = np.concatenate([seq[i - 1, :60, 5] for i in range(11, 21)])
    np.testing.assert_allclose(history["time_series"][5].numpy(), (raw - raw.mean()) / raw.std(), atol=1e-5)
    assert "<ts>" not in single["post_prompt"] and single["post_prompt"].endswith("Answer:")
    assert single["answer"] == "b</s>" and single["reference"] == "b"


def test_question_only_and_denoise_options(toy_enginemt):
    root, _ = toy_enginemt
    pairs = read_pairs(root / "test_qa.jsonl")
    q_only = EngineMTQADataset(pairs, use_signal=False)[0]
    assert q_only["time_series"] == [] and q_only["time_series_text"] == []
    denoised = EngineMTQADataset(pairs, root / "time_series_data.h5", denoise={"wavelet": "db4"})[1]
    assert denoised["time_series"].shape == (33, 600)


def test_clean_question_keeps_option_lines():
    # released format: "...cycle?\n <ts> a: Health\n b: Fault\n"
    assert clean_question("Status?\n <ts> a: Health\n b:  Fault\n") == "Status?\na: Health\nb: Fault"


def test_clean_split_has_no_shared_windows():
    train = [(1,), (2,), (3, 4, 5)]
    test = [(1,), (6,), (5, 7), (8, 9), (9,)]
    kept, dropped = clean_test_rows(train, test)
    assert kept == [1, 3, 4] and dropped == [0, 2]
    assert overlapping_windows(train, [test[i] for i in kept]) == 0


def test_read_rows(toy_enginemt):
    root, _ = toy_enginemt
    assert read_rows(root / "test_qa.jsonl") == [(3,), tuple(range(11, 21))]


def test_wavelet_denoise_removes_noise_and_keeps_a_spike():
    rng = np.random.default_rng(0)
    t = np.arange(600)
    clean = np.sin(2 * np.pi * t / 600)
    clean[370:376] += 3.0
    noisy = clean + 0.2 * rng.standard_normal(600)
    out = wavelet_denoise(noisy[:, None])[:, 0]
    assert np.abs(out - clean).mean() < 0.6 * np.abs(noisy - clean).mean()
    # soft thresholding shrinks large coefficients too, but keeps most of the spike,
    # while a 60-sample average flattens it
    assert out[370:376].max() > 0.6 * clean[370:376].max()
    assert out[370:376].max() > noisy[360:420].mean() + 1.0


def test_wavelet_denoise_by_segment_shape():
    x = np.random.default_rng(1).standard_normal((600, 3))
    assert wavelet_denoise(x, segment_len=60).shape == (600, 3)

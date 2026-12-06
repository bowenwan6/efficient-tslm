"""Technique 4 benchmarks (profiling/attention_bench.py), the history sample and the dense-inference
switch, on CPU with the tiny Llama of conftest.py."""

from __future__ import annotations

import pytest
import torch

from efficient_tslm.data.synthetic import enginemt_history_sample, simulation_sample
from efficient_tslm.models import sparse
from efficient_tslm.profiling import attention_bench as bench

sparse.register()

# the row keys of scripts/memory_sweep.py, which plot_memory.py and the W&B import read
MEMORY_SWEEP_COLUMNS = (
    "config", "run", "input", "attn", "gradient_checkpointing", "loss_mode", "lora", "patch_size", "bf16_compute",
    "encoder_checkpointing", "tiled_mlp_chunk", "liger", "alloc_conf", "ts_tokens", "text_tokens", "total_tokens",
    "status", "peak_allocated_gib", "peak_reserved_gib", "step_ms", "last_loss", "error", "losses", "tokens_per_s",
    "warmup", "steps",
)


def small_runs(channels: int = 3, series: int = 20) -> list[sparse.Run]:
    row = [(sparse.HEADER, -1, 5)]
    for c in range(channels):
        row += [(sparse.LINE, c, 4), (sparse.SERIES, c, series)]
    return row + [(sparse.QUESTION, -1, 6), (sparse.ANSWER, -1, 2)]


def channel_model(make_model):
    model = make_model("flex_channel")
    model.set_layout("packed")
    model.set_loss_mode("answer_only")
    model.set_sparse_attention("channel", block_size=16, pad_multiple=16)
    return model


def test_attention_flops():
    assert bench.attention_flops(10, heads=2, head_dim=8) == 4 * 2 * 8 * 10
    assert bench.attention_flops(10, heads=2, head_dim=8, backward=True) == pytest.approx(3.5 * 4 * 2 * 8 * 10)


def test_kernel_rows_on_cpu():
    """Three variants on one layout: each runs, the two FlexAttention ones match SDPA, and the channel
    variant is credited only with the pairs it keeps."""
    rows = bench.kernel_rows(small_runs(channels=4, series=60), heads=4, kv_heads=2, head_dim=16,
                             dtype=torch.float32, device="cpu", block=16, warmup=1, iters=2)
    by = {r["variant"]: r for r in rows}
    assert list(by) == list(bench.VARIANTS) and all(r["status"] == "ok" for r in rows)
    assert {r["tokens"] for r in rows} == {5 + 4 * 64 + 8}
    assert by["flex_causal"]["max_abs_err"] < 1e-5 and by["flex_channel"]["max_abs_err"] < 1e-5
    assert by["sdpa"]["max_abs_err"] == "" and by["sdpa"]["speedup_fwd_bwd_vs_sdpa"] == 1.0
    assert by["sdpa"]["kept_pairs"] == by["flex_causal"]["kept_pairs"] == 1.0
    assert 0 < by["flex_channel"]["kept_pairs"] < by["flex_channel"]["kept_blocks"] < 1
    assert all(r["fwd_ms"] > 0 and r["fwd_bwd_ms"] > 0 for r in rows)


def test_kernel_rows_record_a_failing_kernel_and_go_on(monkeypatch):
    def broken(device):
        def fail(*args, **kwargs):
            raise RuntimeError("out of resource: shared memory\nmore detail")
        return fail

    monkeypatch.setattr(sparse, "flex_kernel", broken)
    rows = bench.kernel_rows(small_runs(), heads=4, kv_heads=2, head_dim=16, dtype=torch.float32, device="cpu",
                             block=16, warmup=1, iters=1)
    by = {r["variant"]: r for r in rows}
    assert by["sdpa"]["status"] == "ok"
    assert by["flex_channel"]["status"] == "error" and by["flex_channel"]["error"] == (
        "RuntimeError: out of resource: shared memory")
    with pytest.raises(ValueError, match="unknown variants"):
        bench.kernel_rows(small_runs(), variants=["flash"], device="cpu")


def test_step_rows_on_cpu(make_model):
    model = channel_model(make_model)
    eos = model.get_eos_token()
    inputs = [("short", [simulation_sample(3, 24, eos, seed=1)]), ("long", [simulation_sample(3, 48, eos, seed=2)])]
    columns = {"config": "test", "encoder_checkpointing": False, "tiled_mlp_chunk": "", "liger": False}
    groups = list(bench.step_rows(model, inputs, warmup=1, steps=1, repeats=2, columns=columns))
    assert [[r["input"] for r in g] for g in groups] == [["short", "short"], ["long", "long"]]
    rows = [r for g in groups for r in g]
    assert [(r["run"], r["input"]) for r in rows] == [
        ("dense", "short"), ("channel", "short"), ("dense", "long"), ("channel", "long")]
    for r in rows:
        assert set(MEMORY_SWEEP_COLUMNS) <= r.keys()
        assert r["status"] == "ok" and r["repeats"] == 2 and len(r["step_ms_repeats"].split(";")) == 2
        assert r["losses"].count("|") == 1 and r["step_ms"] > 0
    dense, channel = rows[0], rows[1]
    assert dense["attn"] == "sdpa" and dense["sparse_mask"] == "none" and dense["kept_blocks"] == 1.0
    assert channel["attn"] == "flex_channel" and channel["sparse_mask"] == "channel"
    assert channel["sequence_tokens"] % 16 == 0 and channel["sequence_tokens"] >= dense["sequence_tokens"]
    assert 0 < channel["kept_blocks"] < 1
    assert model.sparse_mask == "channel"  # left as it was


def test_step_rows_need_the_channel_model(make_model):
    with pytest.raises(ValueError, match="channel mask"):
        list(bench.step_rows(make_model("sdpa"), []))


def test_the_mask_off_is_the_sdpa_model(make_model):
    """The dense arm of the step benchmark and ``evaluate.py --dense-inference``: a flex_channel model
    with the mask off computes what the SDPA model with the same weights computes, for the loss and for
    batched generation with left padding."""
    model = channel_model(make_model)
    model.set_sparse_attention(None)
    ref = make_model("sdpa")
    ref.load_state_dict(model.state_dict())
    ref.set_layout("packed")
    ref.set_loss_mode("answer_only")
    eos = model.get_eos_token()
    batch = [simulation_sample(3, 40, eos, seed=1), simulation_sample(2, 24, eos, seed=2)]
    with torch.no_grad():
        torch.testing.assert_close(model.compute_loss(batch), ref.compute_loss(batch))
    model.eval()
    ref.eval()
    assert model.generate_left_padded(batch, max_new_tokens=4) == ref.generate_left_padded(batch, max_new_tokens=4)


def test_history_sample_has_the_real_prompt(make_model):
    tokenizer = make_model().tokenizer
    sample = enginemt_history_sample(12, "</s>")
    assert sample["time_series"].shape == (33, 120) and len(sample["time_series_text"]) == 33
    assert "10 operating cycles, 12 time steps from each" in sample["pre_prompt"]
    assert sample["time_series_text"][0].startswith("Channel 1, mean ") and sample["answer"] == "b</s>"
    runs = sparse.segment_runs(tokenizer, 4, [sample], with_answers=True)[0]
    assert sum(n for k, _, n in runs if k == sparse.SERIES) == 33 * 30
    again = enginemt_history_sample(12, "</s>")
    assert torch.equal(again["time_series"], sample["time_series"])  # same seed, same sample

import pytest

from efficient_tslm.config import load_config
from efficient_tslm.eval import closed_metrics, open_metrics, parse_options
from efficient_tslm.profiling import Setting, estimate_bytes


def test_parse_options():
    assert parse_options("b: Fault") == frozenset("b")
    assert parse_options(" d") == frozenset("d")
    assert parse_options("a, c") == frozenset("ac")
    assert parse_options("unclear") == frozenset()


def test_closed_and_open_metrics():
    m = closed_metrics(["a", "b", "x"], ["a", "c", "b"])
    assert m["accuracy"] == pytest.approx(1 / 3) and m["invalid_rate"] == pytest.approx(1 / 3)
    o = open_metrics(["the fan is healthy"], ["the fan is healthy"])
    assert o["rougeL"] == pytest.approx(1.0) and o["bleu4"] > 0.99


def test_estimate_orders_the_fixes():
    s = 5100
    released = estimate_bytes(Setting(s))["total"]
    sdpa = estimate_bytes(Setting(s, attn="sdpa"))["total"]
    answer = estimate_bytes(Setting(s, attn="sdpa", loss="answer_only"))["total"]
    ckpt = estimate_bytes(Setting(s, attn="sdpa", loss="answer_only", checkpointing=True))["total"]
    assert released > sdpa > answer > ckpt
    assert released / 1e9 == pytest.approx(112.8, abs=0.2)
    assert ckpt / 1e9 == pytest.approx(5.4, abs=0.2)


def test_config_inherit_and_override(tmp_path):
    (tmp_path / "base.yaml").write_text("name: base\ntrain: {lr: 1.0e-4, steps: 10}\n")
    (tmp_path / "child.yaml").write_text("inherit: base.yaml\nname: child\ntrain: {steps: 20}\n")
    cfg = load_config(tmp_path / "child.yaml", ["train.lr=3.0e-4"])
    assert cfg == {"name": "child", "train": {"lr": 3.0e-4, "steps": 20}}

"""Questions with answers computed from the series: balance, margins, the dataset and the rules."""

import random
from collections import Counter

import h5py
import numpy as np
import pytest
import torch

from efficient_tslm.data import computed
from efficient_tslm.eval.computed import donor_windows, run_conditions, summarize, verdict

CHANNELS = computed.NUM_CHANNELS


def fake_windows(n: int = 600, seed: int = 0) -> np.ndarray:
    """[n, 600, 33]: eleven independent channel families, each with a level and a step in the middle."""
    rng = np.random.default_rng(seed)
    family = np.arange(CHANNELS) % 11
    level = rng.normal(size=(n, 11))[:, family]
    step = rng.normal(scale=0.3, size=(n, 11))[:, family]
    noise = rng.normal(scale=0.02, size=(n, 600, CHANNELS))
    ramp = np.concatenate([np.full(300, -0.5), np.full(300, 0.5)])[None, :, None]
    return (level[:, None] + step[:, None] * ramp + noise).astype(np.float32)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    windows = fake_windows()
    path = tmp_path_factory.mktemp("h5") / "time_series_data.h5"
    with h5py.File(path, "w") as f:
        f["seq_data"] = windows
    features = {i + 1: computed.window_features(w) for i, w in enumerate(windows)}
    bank = computed.build_bank(features)
    questions = computed.make_questions(features, bank, {"level": 3, "highest": 3, "change": 2})
    return path, features, bank, questions


def test_near_copies_are_grouped_and_one_channel_per_group_is_asked(setup):
    _, _, bank, questions = setup
    assert len(bank["groups"]) == 11 and all(len(g) == 3 for g in bank["groups"])
    assert {c for q in questions for c in q["channels"]} <= set(bank["channels"])


def test_answers_are_balanced_for_everything_the_question_shows(setup):
    _, _, _, questions = setup
    assert {q["type"] for q in questions} == set(computed.TYPES)
    by_key = {}
    for q in questions:
        by_key.setdefault(computed._key(q), Counter())[computed._correct(q)] += 1
    checked = 0
    for key, counts in by_key.items():
        if sum(counts.values()) >= 60:  # thinning is random, so small groups are noisy
            checked += 1
            assert max(counts.values()) - min(counts.values()) <= 0.25 * sum(counts.values()), key
    assert checked >= 10


def test_no_question_is_too_close_to_call(setup):
    _, features, bank, questions = setup
    for q in questions:
        f = features[q["window"]]
        assert computed.answer(q, f, bank) == q["answer"]
        if q["type"] == "highest":
            top = np.sort(f["mean"][q["channels"]])
            assert top[-1] - top[-2] >= computed.HIGHEST_MARGIN
        elif q["type"] == "level":
            c = q["channels"][0]
            assert min(abs(f["mean"][c] - e) for e in bank["level_edges"][c]) >= computed.LEVEL_MARGIN


def test_the_question_alone_does_not_give_the_answer(setup):
    from sklearn.linear_model import LogisticRegression

    _, _, _, questions = setup
    x, y = computed.question_only_features(questions), np.array([q["answer"] for q in questions])
    half = np.arange(len(y)) % 2 == 0
    for kind in computed.TYPES:
        m = np.array([q["type"] == kind for q in questions])
        acc = (LogisticRegression(max_iter=500).fit(x[m & half], y[m & half]).predict(x[m & ~half]) == y[m & ~half]).mean()
        assert acc <= computed.CHANCE[kind] + 0.12, (kind, acc)


def test_dataset_recomputes_the_reference_for_the_series_it_shows(setup):
    path, features, bank, questions = setup
    ds = computed.ComputedQADataset(questions, bank, path, eos_token="</s>")
    i = next(k for k, q in enumerate(questions) if q["type"] == "level")
    q, s = questions[i], ds[i]
    assert s["reference"] == q["answer"] and s["answer"] == q["answer"] + "</s>"
    assert s["time_series"].shape == (CHANNELS, 600) and len(s["time_series_text"]) == CHANNELS
    assert "mean" not in " ".join(s["time_series_text"])
    other = next(w for w in features if computed.answer(q, features[w], bank) not in (None, q["answer"]))
    assert ds.sample(i, series_from=other)["reference"] == computed.answer(q, features[other], bank)
    shifted = ds.sample(i, shift=ds.shift_for(i))
    assert shifted["reference"] is not None and shifted["reference"] != q["answer"]
    assert abs(computed.LETTERS.index(shifted["reference"]) - computed.LETTERS.index(q["answer"])) == 1
    blind = computed.ComputedQADataset(questions, bank, None, use_signal=False)[i]
    assert blind["time_series"] == [] and blind["post_prompt"] == s["post_prompt"]


class _Oracle:
    """Answers from the series it is shown (reads) or always with the question's stored answer (does not)."""

    def __init__(self, dataset, reads: bool):
        self.dataset, self.reads = dataset, reads

    def generate_left_padded(self, batch, max_new_tokens=4):
        if self.reads:
            return [s["reference"] for s in batch]
        stored = {(q["window"], computed.question_text(q, self.dataset.bank)): q["answer"] for q in self.dataset.questions}
        return [stored[(s["row"], s["post_prompt"].rsplit("\n", 1)[0])] for s in batch]


def test_rules_pass_for_a_reader_and_fail_for_a_model_that_ignores_the_series(setup):
    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:300], bank, path)
    donors = donor_windows(ds, list(range(len(ds))))
    assert all(donors[i] != ds.questions[i]["window"] for i in donors)
    reader = summarize(run_conditions(_Oracle(ds, True), ds))
    deaf = summarize(run_conditions(_Oracle(ds, False), ds))
    passing = {"A1": {"pass": True}, "A2": {"pass": True}}
    at_chance = {"own": {"pooled": {"accuracy": 0.29, "chance": 0.27}}}
    v = verdict(reader, at_chance, passing)
    assert v["main"]["pass"] and v["fix"]["shift_follows"] and v["fix"]["highest_above_chance"]
    assert reader["far"]["level"]["follows_new_series"] == 1.0 and reader["swap"]["pooled"]["follows_new_series"] == 1.0
    assert deaf["own"]["pooled"]["accuracy"] == 1.0  # right on its own windows, but not by reading
    v = verdict(deaf, at_chance, passing)
    assert not v["main"]["R3_follows_the_series"] and not v["main"]["pass"] and not v["fix"]["shift_follows"]
    assert deaf["swap"]["pooled"]["keeps_original_answer"] == 1.0
    # a missing input counts as not passed; a question-only model above chance fails R1
    assert not verdict(reader, at_chance)["main"]["pass"] and not verdict(reader, None, passing)["main"]["pass"]
    leaky = {"own": {"pooled": {"accuracy": 0.47, "chance": 0.27}}}
    assert not verdict(reader, leaky, passing)["main"]["R1_question_only_at_chance"]


def test_training_shifts_change_one_channel_and_keep_the_answers_balanced(setup):
    path, features, bank, questions = setup
    shifted = computed.add_shifts(questions, features, bank, share=0.5, seed=3)
    with_shift = [q for q in shifted if "shift" in q]
    assert len(with_shift) > 200 and all(q["type"] != "change" for q in with_shift)
    counts = {}
    for q in shifted:
        counts.setdefault(computed._key(q), Counter())[computed._correct(q)] += 1
    for c in counts.values():
        if sum(c.values()) >= 60:
            assert max(c.values()) / sum(c.values()) < 1.5 / len(c)
    ds = computed.ComputedQADataset(shifted, bank, path)
    original = {(q["window"], q["type"], tuple(q["channels"])): q["answer"] for q in questions}
    for i, q in enumerate(shifted):
        if "shift" not in q or i % 7:
            continue
        sample = ds[i]
        window = sample["time_series"].numpy().T
        assert sample["reference"] == q["answer"] == computed.answer(q, computed.window_features(window), bank)
        before = original[(q["window"], q["type"], tuple(q["channels"]))]
        assert before != q["answer"]
        if q["type"] == "level":  # training only ever moves into a neighbouring range
            assert abs(computed.LETTERS.index(before) - computed.LETTERS.index(q["answer"])) == 1
        own = ds.reader.read((q["window"],))
        changed = np.abs(window - own).max(0) > 1e-6
        assert changed.sum() == 1 and changed[q["shift"]["channel"]]


def test_test_time_changes_are_of_kinds_training_never_makes(setup):
    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions, bank, path)
    seen = Counter()
    for i, q in enumerate(questions[:400]):
        now = computed.LETTERS.index(q["answer"])
        for name in computed.PERTURBATIONS:
            change = ds.perturbation(i, name)
            if change is None:
                continue
            reference = ds.sample(i, change=change)["reference"]
            if reference is None:
                continue
            seen[name] += 1
            assert reference != q["answer"]
            if name == "far":
                assert abs(computed.LETTERS.index(reference) - now) >= 2
            if name == "scale":
                assert 0.25 <= change["mul"] <= 4 and "add" not in change
            if name == "lower":
                assert change["add"] < 0 and change["channel"] == q["channels"][now]
    assert all(seen[name] > 10 for name in computed.PERTURBATIONS), seen


@pytest.fixture(scope="module")
def standin(setup):
    from efficient_tslm.models.standin import build_standin, standin_texts

    path, _, bank, questions = setup
    torch.set_num_threads(2)
    return build_standin(standin_texts(bank), hidden=32, layers=2, heads=2, level_bypass=True).eval()


def test_level_bypass_tells_a_series_from_twice_that_series(setup, standin):
    from efficient_tslm.models.standin import build_standin, standin_texts

    plain = build_standin(standin_texts(setup[2]), hidden=32, layers=2, heads=2).eval()
    x = torch.randn(4, 600)

    def change(model):
        with torch.no_grad():
            a, b = (model.projector(model.encoder(v)) for v in (x, 2 * x))
        return float(((b - a).norm(dim=-1) / a.norm(dim=-1)).mean())

    assert change(plain) < 0.15 < change(standin)
    assert "level.weight" in standin.projector.state_dict()


def test_series_mask_cuts_every_path_from_the_series_to_the_answer(setup, standin):
    from efficient_tslm.eval import attention as att

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:6], bank, path)
    jobs = [(i, ds.sample(i)) for i in range(6)]
    other = [(i, ds.sample(i, series_from=ds.questions[(i + 3) % 6]["window"] + 7)) for i in range(6)]

    def logits(pairs, mask, layers=None):
        embeds, lengths, kinds = att._prompts(standin, [s for _, s in pairs])
        base = att.additive_mask(lengths, embeds.shape[1])
        blocks = [(k != att.SERIES, att.block_columns(k, ch, ds.questions[i]["channels"], mask, random.Random(0)))
                  for (i, _), (k, ch) in zip(pairs, kinds)] if mask != "none" else None
        cut = att.additive_mask(lengths, embeds.shape[1], blocks)
        n_layers = len(standin.llm.model.layers)
        return att._forward(standin, embeds, lengths, base, {i: cut for i in (layers or range(n_layers))})[0]

    assert not torch.allclose(logits(jobs, "none"), logits(other, "none"), atol=1e-4)      # the series matters
    assert torch.allclose(logits(jobs, "series"), logits(other, "series"), atol=1e-5)      # until it is masked
    assert not torch.allclose(logits(jobs, "series", [0]), logits(other, "series", [0]), atol=1e-5)  # one layer is not enough
    assert not torch.allclose(logits(jobs, "text"), logits(jobs, "none"), atol=1e-5)        # the control does cut something
    # the first-token read-out is what generation gives
    first = att.masked_predictions(standin, jobs, ds.questions, "none")
    generated = standin.generate_left_padded([s for _, s in jobs], max_new_tokens=1)
    assert [r["prediction"] for r in first] == [g.strip() if g.strip() in tuple("abcd") else "" for g in generated]


def test_attention_shares_and_the_paired_comparison(setup, standin):
    from efficient_tslm.eval import attention as att

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:8], bank, path)
    jobs = [(i, ds.sample(i)) for i in range(8)]
    shares = att.attention_shares(standin, jobs, ds.questions, batch_size=4)
    for r in shares["per_question"]:
        assert 0 < r["no_top"] < r["plain"] < 1 and r["plain"] <= r["no_first"] <= 1 and 0 <= r["asked_share"] <= 1
        assert abs(shares["distribution"][r["index"]].sum() - 1) < 1e-4
    assert len(shares["layer_head"]) == 2 and len(shares["layer_head"][0]) == 2
    same = att.paired_bootstrap([0.5, 0.6, 0.7] * 20, [0.5, 0.6, 0.7] * 20, samples=500)
    more = att.paired_bootstrap([0.6, 0.7, 0.9] * 20, [0.5, 0.6, 0.7] * 20, samples=500)
    assert same["low"] == same["high"] == 0 and more["low"] > 0
    rules = att_rules()
    report = att.attention_report(standin, standin, jobs, ds.questions, rules, batch_size=4, log=lambda m: None)
    assert not report["A1"]["pass"] and report["A1"]["plain"]["difference"] == 0      # a model against itself
    assert set(report["layers"]["segments"]) == {"0-0", "1-1"} and "pass" in report["A2"]


def att_rules():
    from efficient_tslm.eval.computed import load_rules

    rules = load_rules()
    rules["main"]["A1_bootstrap_samples"] = 200
    return rules


def test_a_config_with_task_computed_gets_the_question_file(setup, tmp_path):
    import json

    from efficient_tslm.data.enginemt import dataset_from_config

    path, _, bank, questions = setup
    stored = tmp_path / "questions.json"
    stored.write_text(json.dumps({"bank": bank, "train": questions[:50], "test": questions[50:60]}))
    data = {"task": "computed", "questions": str(stored), "root": str(path.parent)}
    train = dataset_from_config([], data, eos_token="</s>", train=True)
    assert len(train) == 50 and train[0]["answer"].endswith("</s>") and train.use_signal
    assert len(dataset_from_config([], data)) == 10
    blind = dataset_from_config([], {**data, "use_signal": False}, train=True)
    assert not blind.use_signal and blind[0]["time_series"] == []

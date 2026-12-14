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


def _standin(bank, **kwargs):
    from efficient_tslm.models.standin import build_standin, standin_texts

    torch.set_num_threads(2)
    return build_standin(standin_texts(bank), hidden=32, layers=2, heads=2, **kwargs).eval()


@pytest.fixture(scope="module")
def standin(setup):
    model = _standin(setup[2], level_bypass=True)
    torch.nn.init.normal_(model.projector.level.linear.weight, std=0.5)   # as if trained: the bypass starts at zero
    return model


def test_level_bypass_starts_as_the_plain_model_and_carries_the_scale_once_trained(setup, standin):
    path, _, bank, questions = setup
    plain, fresh = _standin(bank), _standin(bank, level_bypass=True)
    ds = computed.ComputedQADataset(questions[:4], bank, path)
    batch = [ds[i] for i in range(4)]
    with torch.no_grad():
        assert torch.equal(plain.pad_and_apply_batch(batch)[0], fresh.pad_and_apply_batch(batch)[0])   # zero at the start
    x = torch.randn(4, 600)

    def change(model):
        with torch.no_grad():
            a, b = (model.projector(model.encoder(v)) for v in (x, 2 * x))
        return float(((b - a).norm(dim=-1) / a.norm(dim=-1)).mean())

    assert change(plain) < 0.15 < change(standin)
    state = fresh.projector.state_dict()
    assert {"level.linear.weight", "level.center", "level.scale", "level.fitted"} <= set(state)
    assert not bool(state["level.fitted"])
    fresh.fit_level_statistics(batch)
    level = fresh.projector.level
    feats = level.features(torch.cat([b["time_series"] for b in batch]))
    z = (feats - level.center) / level.scale
    assert bool(level.fitted) and z.mean((0, 1)).abs().max() < 1e-4 and (z.std((0, 1)) - 1).abs().max() < 0.05


def _condition_windows(n=300, seed=0):
    """Channels 4.. are a function of the four condition channels plus a small own part."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 1, 4)) + 0.1 * rng.normal(size=(n, 600, 4))
    mix = np.random.default_rng(99).normal(size=(4, CHANNELS - 4))
    own = 0.3 * rng.normal(size=(n, 1, CHANNELS - 4))
    rest = np.tanh(w @ mix) + own
    return np.concatenate([w, rest], axis=2).astype(np.float32), own[:, 0]


def test_condition_model_explains_the_shared_part_and_leaves_the_own_part():
    from efficient_tslm.models.bypass import ConditionModel

    train, _ = _condition_windows(300, 0)
    test, own = _condition_windows(100, 1)
    model = ConditionModel.fit(train, steps=600, hidden=32)
    assert not any(p.requires_grad for p in model.parameters())
    assert model.explained(test)[4:].min() > 0.5
    series = torch.as_tensor(test).transpose(1, 2)                       # [n, channels, steps]
    residual = model.residual(series)
    assert residual[:, :4].abs().max() == 0                              # condition channels predict themselves
    got = residual[:, 4:].mean(-1).numpy()
    assert np.corrcoef(got.ravel(), own.ravel())[0, 1] > 0.8             # the own part is what is left
    shifted = series.clone()
    shifted[:, 10] += 0.7                                                # a shift of one channel shows up one to one
    delta = model.residual(shifted) - residual
    assert torch.allclose(delta[:, 10], torch.full_like(delta[:, 10], 0.7), atol=1e-5) and delta[:, :10].abs().max() == 0
    padded = train.copy()
    padded[:50, 300:] = 0                                                # padding steps are left out of the fit
    again = ConditionModel.fit(padded, steps=50, hidden=32)
    assert float(again.in_scale.min()) > 0.5


def test_residual_reaches_the_tokens_of_the_channel_it_belongs_to(setup):
    from efficient_tslm.models.bypass import ConditionModel

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:40], bank, path)
    windows = np.stack([ds.reader.read((q["window"],)) for q in ds.questions])
    condition = ConditionModel.fit(windows, steps=200, hidden=16)
    model = _standin(bank, level_bypass=True, condition=condition)
    assert model.projector.level.linear.in_features == 4
    model.fit_level_statistics([ds[i] for i in range(8)])
    torch.nn.init.zeros_(model.projector.level.linear.weight)
    with torch.no_grad():
        model.projector.level.linear.weight[:, 2:].normal_(std=0.5)     # only the residual features count
    from efficient_tslm.eval.flow import SERIES, prompt_kinds

    i = next(k for k, q in enumerate(ds.questions) if q["type"] == "level" and q["channels"][0] >= 4)
    c = ds.questions[i]["channels"][0]
    own, moved = ds.sample(i), ds.sample(i, shift=0.8)
    kinds, channels = prompt_kinds(model, own)
    with torch.no_grad():
        a, b = model.pad_and_apply_batch([own])[0][0], model.pad_and_apply_batch([moved])[0][0]
        base = _standin(bank).pad_and_apply_batch([own, moved])[0]
    diff = (b - a).norm(dim=-1)
    encoder_only = (base[1] - base[0]).norm(dim=-1)
    touched = (kinds == SERIES) & (channels == c)
    assert (diff[touched] > encoder_only[touched] + 1e-3).all() and diff[~touched].max() < 1e-5
    # a batch of two is lined up sample by sample
    with torch.no_grad():
        both = model.pad_and_apply_batch([own, moved])[0]
    assert torch.allclose(both[0, : len(a)], a, atol=1e-5) and torch.allclose(both[1, : len(b)], b, atol=1e-5)


def test_engine_blocks_keep_runs_of_rows_together():
    flags = {i: 0.5 for i in range(1, 40)} | {i: -1.2 for i in range(40, 55)} | {i: 0.5 for i in range(55, 100)} | {i: 0.0 for i in range(100, 130)}
    blocks = computed.engine_blocks(flags)
    assert [(b[0], b[-1]) for b in blocks] == [(1, 39), (40, 54), (55, 99), (100, 129)]
    train, test = computed.split_blocks(blocks, 0.3, seed=1)
    assert set(train) | set(test) == set(flags) and not set(train) & set(test) and len(test) >= 0.3 * len(flags)
    for b in blocks:
        assert set(b) <= set(train) or set(b) <= set(test)
    window = np.ones((600, CHANNELS), dtype=np.float32)
    assert not computed.is_padded(window)
    window[400:] = 0
    assert computed.is_padded(window)


def test_arms_are_compared_per_question(tmp_path):
    import json

    from efficient_tslm.eval.computed import compare_arms, load_rules

    def write(name, far_follow, drop, share, level_accuracy):
        d = tmp_path / name
        d.mkdir()
        with (d / "predictions.jsonl").open("w") as f:
            for i in range(400):
                f.write(json.dumps({"index": i, "condition": "far", "type": "level", "asked_channel": 0 if i % 4 == 0 else 7,
                                    "own_reference": "a", "reference": "c", "prediction": "c" if i % 100 < far_follow * 100 else "a"}) + "\n")
        with (d / "attention_rows.jsonl").open("w") as f:
            for i in range(400):
                f.write(json.dumps({"index": i, "type": "level", "asked_share": share + 0.001 * (i % 7), "correct": True,
                                    "correct_asked_series_masked": i % 100 >= drop * 100}) + "\n")
        own = {k: {"accuracy": level_accuracy, "chance": 0.25} for k in ("level", "highest", "change", "pooled")}
        (d / "metrics.json").write_text(json.dumps({"summary": {"own": own}}))
        return d

    rules = load_rules()
    a = write("a", 0.20, 0.10, 0.10, 0.55)
    better = compare_arms(a, write("b1", 0.50, 0.30, 0.20, 0.55), rules, condition_channels=(0, 1, 2, 3))
    assert better["verdict"] == "works" and better["far_shift_follow"]["B_minus_A"] == pytest.approx(0.30)
    assert better["far_shift_follow_not_a_condition_channel"]["questions"] == 300
    same = compare_arms(a, write("b2", 0.20, 0.10, 0.10, 0.55), rules)
    assert same["verdict"] == "does not work" and not same["checks"]["far_shift_gain"]
    worse_accuracy = compare_arms(a, write("b3", 0.50, 0.30, 0.20, 0.40), rules)
    assert worse_accuracy["verdict"] == "unclear" and not worse_accuracy["checks"]["accuracy_kept"]
    assert worse_accuracy["reason"].endswith("checks not passed: accuracy_kept")
    far_only = compare_arms(a, write("b5", 0.50, 0.10, 0.10, 0.55), rules)
    assert far_only["verdict"] == "unclear" and far_only["checks"]["far_shift_gain"]
    assert far_only["reason"].endswith("checks not passed: asked_mask_drop_gain, asked_share_gain")
    nothing_learned = compare_arms(write("a4", 0.2, 0.1, 0.1, 0.27), write("b4", 0.5, 0.3, 0.2, 0.30), rules)
    assert nothing_learned["verdict"] == "unclear"


def test_quantized_evaluation_is_judged_by_its_loss_against_the_same_model(tmp_path):
    import json

    from efficient_tslm.eval.computed import compare_quantized, load_rules

    def write(name, wrong_own, far_follow):
        d = tmp_path / name
        d.mkdir()
        with (d / "predictions.jsonl").open("w") as f:
            for i in range(1000):
                kind = ("level", "highest", "change")[i % 3]
                f.write(json.dumps({"index": i, "condition": "own", "type": kind, "own_reference": "b", "reference": "b",
                                    "prediction": "a" if i < wrong_own else "b"}) + "\n")
            for i in range(0, 1000, 3):
                f.write(json.dumps({"index": i, "condition": "far", "type": "level", "own_reference": "b", "reference": "d",
                                    "prediction": "d" if i % 100 < far_follow * 100 else "b"}) + "\n")
        return d

    rules = load_rules()
    ref = write("ref", 100, 0.5)
    same = compare_quantized(ref, write("same", 100, 0.5), rules)
    assert same["verdict"] == "no loss" and same["loss"]["point"] == 0 and same["answers_changed"] == 0
    lost = compare_quantized(ref, write("lost", 250, 0.2), rules)
    assert lost["verdict"] == "loss" and lost["loss"]["point"] == pytest.approx(0.15)
    assert lost["answers_changed"] == pytest.approx(0.15) and lost["far_shift_follow"]["B_minus_A"] < 0
    assert set(lost["accuracy_by_type"]) == {"level", "highest", "change"}
    small = compare_quantized(ref, write("small", 110, 0.5), rules)
    assert small["verdict"] == "unclear" and small["loss"]["low"] <= rules["quant_runs"]["loss_tolerance"] < small["loss"]["high"]


def test_bypass_norms_split_each_token_into_the_bypass_and_the_projector_part(setup):
    from efficient_tslm.eval.computed import bypass_token_norms

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:20], bank, path)
    model = _standin(bank, level_bypass=True)
    model.fit_level_statistics([ds[i] for i in range(8)])
    i = next(k for k, q in enumerate(ds.questions) if q["type"] == "level")
    channel, series = ds.questions[i]["channels"][0], ds.sample(i)["time_series"]
    zero = bypass_token_norms(model, series, channel)
    assert zero["bypass"].abs().max() == 0 and (zero["token"] > 0).all()    # the bypass starts at zero
    torch.nn.init.normal_(model.projector.level.linear.weight, std=0.5)
    torch.nn.init.normal_(model.projector.level.linear.bias, std=0.5)
    once = bypass_token_norms(model, series, channel)
    assert torch.allclose(once["token"], zero["token"], atol=1e-5)         # the projector part is unchanged
    with torch.no_grad():
        model.projector.level.linear.weight.mul_(2)
        model.projector.level.linear.bias.mul_(2)
    twice = bypass_token_norms(model, series, channel, once["real"])
    assert torch.allclose(twice["bypass"], 2 * once["bypass"], rtol=1e-4)
    assert torch.allclose(twice["ratio"], twice["bypass"] / twice["token"])
    padded = series.clone()
    padded[:, -2 * model.patch_size:] = 0                                    # two patches of padding
    assert len(bypass_token_norms(model, padded, channel)["ratio"]) == len(once["ratio"]) - 2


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


def test_bypass_and_condition_model_survive_a_checkpoint(setup, make_model, tmp_path):
    from efficient_tslm.models.bypass import ConditionModel

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:12], bank, path)
    windows = np.stack([ds.reader.read((q["window"],)) for q in ds.questions])
    condition = ConditionModel.fit(windows, steps=50, hidden=16)
    condition.save(tmp_path / "condition.pt")

    def build(fitted):
        model = make_model(patch_size=60)   # same base language model; the checkpoint holds the rest
        model.enable_level_bypass(ConditionModel.load(tmp_path / "condition.pt") if fitted else ConditionModel(CHANNELS, hidden=16).freeze())
        return model

    first = build(True)
    first.fit_level_statistics([ds[i] for i in range(6)])
    with torch.no_grad():
        first.projector.level.linear.weight.normal_(std=0.3)
    names = {n for g in first.parameter_groups() for n, p in first.named_parameters() if any(p is q for q in g["params"])}
    assert "projector.level.linear.weight" in names and not any("condition" in n for n in names)   # the condition model stays frozen
    first.store_to_file(str(tmp_path / "checkpoint.pt"))
    second = build(False)
    with torch.no_grad():   # everything the checkpoint must restore starts out different
        for p in [*second.encoder.parameters(), *second.projector.parameters()]:
            p.add_(0.1)
    second.load_from_file(str(tmp_path / "checkpoint.pt"))
    level = second.projector.level
    assert bool(level.fitted) and torch.equal(level.center, first.projector.level.center)
    batch = [ds[i] for i in range(3)]
    with torch.no_grad():
        assert torch.allclose(first.pad_and_apply_batch(batch)[0], second.pad_and_apply_batch(batch)[0], atol=1e-6)
    loss = first.compute_loss([{**b, "answer": b["answer"] + "</s>"} for b in batch])
    loss.backward()
    assert first.projector.level.linear.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in first.projector.level.condition.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: devices and bf16 of the attention checks")
def test_attention_checks_run_on_a_gpu_in_bf16(setup, make_model, tmp_path):
    from efficient_tslm.eval import attention as att
    from efficient_tslm.models.bypass import ConditionModel

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:6], bank, path)
    windows = np.stack([ds.reader.read((q["window"],)) for q in ds.questions])
    model = make_model(patch_size=60, device="cuda", attn="sdpa")
    model.enable_level_bypass(ConditionModel.fit(windows, steps=20, hidden=16))
    model.fit_level_statistics([ds[i] for i in range(4)])
    model.set_bf16_compute(True)
    model.eval()
    jobs = [(i, ds.sample(i)) for i in range(6)]
    report = att.attention_report(model, model, jobs, ds.questions, att_rules(), batch_size=3, log=lambda m: None)
    assert report["A1"]["plain"]["difference"] == 0 and len(report["per_question"]) == 6
    loss = model.compute_loss([{**s, "answer": s["answer"] + "</s>"} for _, s in jobs[:2]])
    assert torch.isfinite(loss)


def test_bypass_leaves_initial_weights_and_batch_order_alone(setup, make_model, tmp_path):
    from efficient_tslm.models.bypass import ConditionModel

    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:12], bank, path)
    windows = np.stack([ds.reader.read((q["window"],)) for q in ds.questions])
    ConditionModel.fit(windows, steps=20, hidden=16).save(tmp_path / "condition.pt")
    draws = []
    for arm in ("plain", "bypass", "residual"):
        model = make_model(patch_size=60, seed=0)
        if arm != "plain":
            model.enable_level_bypass(ConditionModel.load(tmp_path / "condition.pt") if arm == "residual" else None)
        draws.append((torch.cat([p.detach().flatten() for p in model.encoder.parameters()]), torch.rand(4)))
    for weights, after in draws[1:]:
        assert torch.equal(weights, draws[0][0]) and torch.equal(after, draws[0][1])


def test_mixed_windows_change_only_the_channels_not_asked_about(setup):
    path, _, bank, questions = setup
    plain = computed.ComputedQADataset(questions, bank, path)
    mixed = computed.ComputedQADataset(questions, bank, path, mix_others_share=0.5, seed=3)
    again = computed.ComputedQADataset(questions, bank, path, mix_others_share=0.5, seed=3)
    picks = range(0, len(questions), max(1, len(questions) // 80))
    used = 0
    for idx in picks:
        q, other = questions[idx], mixed.mix_window(idx)
        assert other == again.mix_window(idx)  # depends on (seed, idx) only
        a, b = plain[idx], mixed[idx]
        assert b["answer"] == a["answer"] and b["reference"] == q["answer"]
        asked = q["channels"]
        assert torch.equal(b["time_series"][asked], a["time_series"][asked])
        if other is None:
            assert torch.equal(b["time_series"], a["time_series"])
            continue
        used += 1
        assert other != q["window"]
        rest = [c for c in range(CHANNELS) if c not in asked]
        source = torch.as_tensor(mixed.reader.read((other,)).T.copy(), dtype=torch.float32)
        assert torch.equal(b["time_series"][rest], source[rest])
        shown = b["time_series"].T.numpy().astype(np.float64)
        assert computed.answer(q, computed.window_features(shown), bank) == q["answer"]
    assert 0.3 < used / len(picks) < 0.7


def test_mixed_windows_reach_training_samples_only(setup, tmp_path):
    import json

    from efficient_tslm.data.enginemt import dataset_from_config

    path, _, bank, questions = setup
    qfile = tmp_path / "questions.json"
    qfile.write_text(json.dumps({"train": questions[:40], "test": questions[40:80], "bank": bank}))
    data = {"task": "computed", "questions": str(qfile), "root": str(path.parent), "mix_others_share": 0.5}
    train = dataset_from_config([], data, train=True, seed=1)
    test = dataset_from_config([], data, train=False, seed=1)
    assert train.mix_others_share == 0.5 and test.mix_others_share == 0.0
    assert all(test.mix_window(i) is None for i in range(len(test)))
    assert any(train.mix_window(i) is not None for i in range(len(train)))


def test_a_channel_masked_model_is_evaluated_under_its_mask(setup):
    path, _, bank, questions = setup
    ds = computed.ComputedQADataset(questions[:5], bank, path)
    calls = {"sparse": 0, "batched": 0}

    class Masked:
        sparse_mask = "channel"

        def generate_sparse(self, sample, max_new_tokens=4):
            calls["sparse"] += 1
            return "a"

        def generate_left_padded(self, batch, max_new_tokens=4):
            calls["batched"] += 1
            return ["a"] * len(batch)

    records = run_conditions(Masked(), ds, ("own",), batch_size=2)
    assert len(records) == 5 and calls == {"sparse": 5, "batched": 0}

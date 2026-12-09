"""Multiple-choice questions whose answers are computed from the series itself.

EngineMT-QA's perception labels can be predicted from which stretch of the recording a window
comes from, so they cannot show whether a model answers from the series. These questions can:
the answer is a function of the window that is asked about, a model that sees only the question
can do no better than chance, and swapping the series changes the correct answer.

Three types, each about one 600-step window:

* ``level``    which of four ranges the mean of one channel falls in (the channel's quartiles
               over the training windows);
* ``highest``  which of four channels has the highest mean;
* ``change``   whether one channel's mean falls, stays or rises from the first to the second
               half of the window (``CHANGE_THRESHOLD``).

Many of the 33 channels are near copies of one another, so questions only ask about one
representative per group of channels whose window means correlate above ``GROUP_CORRELATION``.
Questions with an answer too close to call are not asked (``LEVEL_MARGIN``, ``HIGHEST_MARGIN``,
``CHANGE_MARGIN``).

The level of one channel can mostly be guessed from the other channels (the engine's operating
condition moves them together). ``add_shifts`` therefore gives part of the training questions a
constant added to one channel, with the answer recomputed, so the answer can only come from the
channel that is asked about. Training shifts move a ``level`` channel into a neighbouring range
and raise one channel of a ``highest`` set to the top. The test-time changes in ``perturbation``
are of kinds the training shifts never produce.

What the question shows (the channel, or the set of four channels) must not hint at the answer.
So ``highest`` only uses sets of channels in which each one is the highest reasonably often
(``HIGHEST_MIN_SHARE`` of the training windows), and within every channel or set the questions are
thinned until each answer is equally frequent. The option order of ``highest`` is random.
"""

from __future__ import annotations

import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from efficient_tslm.data.enginemt import NUM_CHANNELS, WINDOW_STEPS, WindowReader

TYPES = ("level", "highest", "change")
LETTERS = "abcd"
CHANCE = {"level": 0.25, "highest": 0.25, "change": 1 / 3}
GROUP_CORRELATION = 0.95
LEVEL_MARGIN = 0.05      # distance of the mean from the nearest range edge
HIGHEST_MARGIN = 0.25    # lead of the highest mean over the second highest
CHANGE_THRESHOLD = 0.1   # a change of the mean beyond this counts as a fall or a rise
CHANGE_MARGIN = 0.03     # distance of the change from the nearest threshold
HIGHEST_MIN_SHARE = 0.15 # every channel of a set wins at least this share of the training windows
MIN_ANSWER_SHARE = 0.10  # a channel is asked about only if each answer has this share


UNIT_FLAG_CHANNEL = 32   # constant over an engine (it takes three evenly spaced values per source file)


def is_padded(window: np.ndarray) -> bool:
    """The last window of a flight is filled up with zeros in every channel."""
    return bool((window == 0).all(axis=1).any())


def engine_blocks(flags: dict[int, float]) -> list[list[int]]:
    """Window ids grouped into runs of neighbouring ids with the same unit flag.

    EngineMT-QA has no engine ids. Its rows are in time order (a row continues the row before it
    until a flight ends), and channel ``UNIT_FLAG_CHANNEL`` is constant over an engine, so a run
    of rows with one value holds one or more whole engines and no engine is in two runs."""
    blocks: list[list[int]] = []
    last = None
    for i in sorted(flags):
        value = round(float(flags[i]), 3)
        if value != last:
            blocks.append([])
            last = value
        blocks[-1].append(i)
    return blocks


def split_blocks(blocks: list[list[int]], test_frac: float, seed: int = 0) -> tuple[list[int], list[int]]:
    """Whole blocks to the test side, in random order, until it holds ``test_frac`` of the windows."""
    order = list(range(len(blocks)))
    random.Random(seed).shuffle(order)
    total, test = sum(len(b) for b in blocks), set()
    count = 0
    for k in order:
        if count >= test_frac * total:
            break
        test.add(k)
        count += len(blocks[k])
    train_ids = [i for k, b in enumerate(blocks) if k not in test for i in b]
    test_ids = [i for k, b in enumerate(blocks) if k in test for i in b]
    return train_ids, test_ids


def window_features(window: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel mean, and second-half mean minus first-half mean, of a [steps, channels] window."""
    half = window.shape[0] // 2
    return {"mean": window.mean(0), "change": window[half:].mean(0) - window[:half].mean(0)}


def channel_groups(means: np.ndarray, threshold: float = GROUP_CORRELATION) -> list[list[int]]:
    """Channels (0-based) grouped greedily: a channel joins the first group whose first member it
    correlates with above ``threshold``."""
    corr = np.corrcoef(means.T)
    groups: list[list[int]] = []
    for c in range(means.shape[1]):
        for g in groups:
            if abs(corr[g[0], c]) > threshold:
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def _askable(features: dict[int, dict[str, np.ndarray]], bank: dict, kind: str, channels: tuple[int, ...]) -> Counter:
    q = {"type": kind, "channels": list(channels)}
    return Counter(a for a in (answer(q, f, bank) for f in features.values()) if a is not None)


def build_bank(features: dict[int, dict[str, np.ndarray]]) -> dict:
    """Everything the questions need from the training windows: channel groups, range edges, and
    which channels and sets of channels are asked about."""
    means = np.stack([f["mean"] for f in features.values()])
    groups = channel_groups(means)
    channels = [g[0] for g in groups]
    bank = {
        "groups": groups,
        "channels": channels,
        "level_edges": np.quantile(means, [0.25, 0.5, 0.75], axis=0).T.round(2).tolist(),
    }
    n = len(features)

    def usable(kind: str, chans: tuple[int, ...], options: int, share: float) -> bool:
        counts = _askable(features, bank, kind, chans)
        return len(counts) == options and min(counts.values()) >= share * n

    bank["change_channels"] = [c for c in channels if usable("change", (c,), 3, MIN_ANSWER_SHARE)]
    bank["highest_sets"] = [list(s) for s in combinations(channels, 4) if usable("highest", s, 4, HIGHEST_MIN_SHARE)]
    return bank


def answer(question: dict, feats: dict[str, np.ndarray], bank: dict) -> str | None:
    """The correct option letter for this window, or None when it is too close to call."""
    kind, channels = question["type"], question["channels"]
    if kind == "highest":
        values = feats["mean"][channels]
        order = np.argsort(values)
        if values[order[-1]] - values[order[-2]] < HIGHEST_MARGIN:
            return None
        return LETTERS[int(order[-1])]
    c = channels[0]
    if kind == "level":
        value, edges, margin = float(feats["mean"][c]), bank["level_edges"][c], LEVEL_MARGIN
    else:
        value, edges, margin = float(feats["change"][c]), (-CHANGE_THRESHOLD, CHANGE_THRESHOLD), CHANGE_MARGIN
    if min(abs(value - e) for e in edges) < margin:
        return None
    return LETTERS[sum(value > e for e in edges)]


def question_text(question: dict, bank: dict) -> str:
    kind, channels = question["type"], question["channels"]
    if kind == "highest":
        options = "\n".join(f"{LETTERS[i]}: channel {c + 1}" for i, c in enumerate(channels))
        return f"Which of these channels has the highest mean over this cycle?\n{options}"
    c = channels[0]
    if kind == "level":
        e = bank["level_edges"][c]
        return (f"What range does the mean of channel {c + 1} over this cycle fall in?\n"
                f"a: below {e[0]:.2f}\nb: {e[0]:.2f} to {e[1]:.2f}\nc: {e[1]:.2f} to {e[2]:.2f}\nd: above {e[2]:.2f}")
    t = CHANGE_THRESHOLD
    return (f"How does the mean of channel {c + 1} change from the first half of this cycle to the second half?\n"
            f"a: it falls by more than {t:.2f}\nb: it changes by less than {t:.2f}\nc: it rises by more than {t:.2f}")


def _key(q: dict) -> tuple:
    """What the question shows, without the option order."""
    return (q["type"], tuple(sorted(q["channels"])))


def _correct(q: dict):
    """The answer in a form that does not depend on the option order."""
    return q["channels"][LETTERS.index(q["answer"])] if q["type"] == "highest" else q["answer"]


def make_questions(
    features: dict[int, dict[str, np.ndarray]], bank: dict, per_window: dict[str, int], seed: int = 0
) -> list[dict]:
    """Up to ``per_window[type]`` questions of each type per window. Every askable question is listed,
    each channel (or set of channels) is thinned until its answers are equally frequent, a random few
    are kept per window, and the result is thinned once more."""
    rng = random.Random(seed)
    candidates = []
    for w in sorted(features):
        asks = [("level", [c]) for c in bank["channels"]] + [("change", [c]) for c in bank["change_channels"]]
        asks += [("highest", rng.sample(s, 4)) for s in bank["highest_sets"]]
        for kind, channels in asks:
            q = {"window": w, "type": kind, "channels": channels}
            q["answer"] = answer(q, features[w], bank)
            if q["answer"] is not None:
                candidates.append(q)
    def thin(qs: list[dict]) -> list[dict]:
        return balance(qs, rng)

    by_window: dict[tuple, list[dict]] = {}
    for q in thin(candidates):
        by_window.setdefault((q["window"], q["type"]), []).append(q)
    questions = []
    for (_, kind), pool in sorted(by_window.items(), key=lambda kv: (kv[0][0], TYPES.index(kv[0][1]))):
        questions += rng.sample(pool, min(per_window.get(kind, 0), len(pool)))
    return thin(questions)  # keeping a few per window tilts the answers again


OPTIONS = {"level": 4, "highest": 4, "change": 3}
OUTER_RANGE = 0.3        # where a change lands in the lowest or highest range, beyond its edge
PERTURBATIONS = ("near", "far", "scale", "lower")


def balance(questions: list[dict], rng: random.Random) -> list[dict]:
    """Thin the questions until every channel (or set of channels) has its answers equally often."""
    counts: dict[tuple, Counter] = {}
    for q in questions:
        counts.setdefault(_key(q), Counter())[_correct(q)] += 1
    kept = []
    for q in questions:
        c = counts[_key(q)]
        if len(c) == OPTIONS[q["type"]] and rng.random() < min(c.values()) / c[_correct(q)]:
            kept.append(q)
    return kept


def shifted_features(feats: dict[str, np.ndarray], change: dict) -> dict[str, np.ndarray]:
    """Window features after ``change`` (channel, add, mul) is applied to one channel."""
    mean, delta = feats["mean"].copy(), feats["change"].copy()
    c, mul = change["channel"], change.get("mul", 1.0)
    mean[c] = mean[c] * mul + change.get("add", 0.0)
    delta[c] = delta[c] * mul
    return {"mean": mean, "change": delta}


def add_shifts(questions: list[dict], features: dict[int, dict[str, np.ndarray]], bank: dict,
               share: float, seed: int = 0) -> list[dict]:
    """Give ``share`` of the ``level`` and ``highest`` questions a constant added to one channel and
    recompute their answers, then balance the answers again.

    ``level``: the asked channel moves into a neighbouring range (up or down at random), to a mean
    drawn from the training windows that lie in that range. ``highest``: one of the other three
    channels, chosen at random, is raised above the current highest by 0.3 to 0.8."""
    rng = random.Random(seed)
    means = np.stack([f["mean"] for f in features.values()])
    out = []
    for q in questions:
        q = dict(q)
        if q["type"] != "change" and rng.random() < share:
            feats = features[q["window"]]
            now = LETTERS.index(q["answer"])
            if q["type"] == "level":
                c = q["channels"][0]
                target = rng.choice([t for t in (now - 1, now + 1) if 0 <= t < 4])
                edges = [-np.inf, *bank["level_edges"][c], np.inf]
                pool = means[:, c][(means[:, c] > edges[target] + LEVEL_MARGIN) & (means[:, c] < edges[target + 1] - LEVEL_MARGIN)]
                change = {"channel": c, "add": round(float(rng.choice(pool.tolist()) - feats["mean"][c]), 4)}
            else:
                c = rng.choice([ch for i, ch in enumerate(q["channels"]) if i != now])
                top = float(feats["mean"][q["channels"]].max())
                change = {"channel": c, "add": round(top + rng.uniform(0.3, 0.8) - float(feats["mean"][c]), 4)}
            q["shift"] = change
            q["answer"] = answer(q, shifted_features(feats, change), bank)
            if q["answer"] is None:
                continue
        out.append(q)
    return balance(out, rng)


def question_only_features(questions: list[dict]) -> np.ndarray:
    """What a model sees without the series: the type, which channel sits at each option, and
    which channels are offered at all."""
    x = np.zeros((len(questions), len(TYPES) + 5 * NUM_CHANNELS), dtype=np.float32)
    for i, q in enumerate(questions):
        x[i, TYPES.index(q["type"])] = 1
        for pos, c in enumerate(q["channels"]):
            x[i, len(TYPES) + pos * NUM_CHANNELS + c] = 1
            x[i, len(TYPES) + 4 * NUM_CHANNELS + c] = 1
    return x


class ComputedQADataset(Dataset):
    """The questions as samples for the SoftPrompt model: the stored series (no statistics text, no
    per-window scaling), then the question. ``sample(idx, series_from=window_id)`` gives the same
    question another window's series and ``shift=value`` adds a constant to the asked channel; the
    reference is recomputed for the series the model is shown."""

    def __init__(self, questions: list[dict], bank: dict, h5_path: str | Path | None, *,
                 use_signal: bool = True, eos_token: str = "", mix_others_share: float = 0.0, seed: int = 0):
        self.questions, self.bank = questions, bank
        self.reader = WindowReader(h5_path) if h5_path is not None else None
        self.use_signal = use_signal
        self.eos_token = eos_token
        # mix_others_share (training only): in this share of the samples every channel the question
        # does not ask about comes from another window of the same side, so the other channels no
        # longer tell the asked channel's level. Which samples and which window depend on (seed, idx).
        self.mix_others_share, self.seed = float(mix_others_share), int(seed)
        self.windows = sorted({q["window"] for q in questions})

    def __len__(self) -> int:
        return len(self.questions)

    def sample(self, idx: int, series_from: int | None = None, shift: float | None = None,
               change: dict | None = None, others_from: int | None = None) -> dict:
        """The question with its own series, or with another window's (``series_from``), or with one
        channel changed: ``shift`` adds a constant to the asked channel, ``change`` is a dict
        (channel, add, mul). A shift stored with a training question applies to its own series.
        ``others_from``: every channel the question does not ask about comes from that window (the
        answer depends on the asked channels only, so it stays)."""
        q = self.questions[idx]
        reference, window = q["answer"], None
        if shift is not None:
            change = {"channel": q["channels"][0], "add": shift}
        if change is None and not series_from:
            change = q.get("shift")
        if self.use_signal:
            window = self.reader.read((series_from or q["window"],)).copy()
            if others_from is not None:
                others = np.ones(window.shape[1], dtype=bool)
                others[q["channels"]] = False
                window[:, others] = self.reader.read((others_from,))[:, others]
            if change is not None:
                c = change["channel"]
                window[:, c] = window[:, c] * change.get("mul", 1.0) + change.get("add", 0.0)
            if series_from or change is not q.get("shift"):
                reference = answer(q, window_features(window), self.bank)
        out = {
            "pre_prompt": (f"The following are sensor signals from one turbofan engine during one cycle: "
                           f"{NUM_CHANNELS} channels, {WINDOW_STEPS} time steps each."),
            "time_series_text": [],
            "time_series": [],
            "post_prompt": f"{question_text(q, self.bank)}\nAnswer:",
            "answer": (reference or "") + self.eos_token,
            "reference": reference,
            "stage": 0,
            "attribute": "close",
            "row": q["window"],
            "type": q["type"],
        }
        if self.use_signal:
            out["time_series_text"] = [f"Channel {c + 1}:" for c in range(window.shape[1])]
            out["time_series"] = torch.as_tensor(window.T.copy(), dtype=torch.float32)
        return out

    def mix_window(self, idx: int) -> int | None:
        """The window the other channels of sample ``idx`` come from under ``mix_others_share``, or None."""
        if self.mix_others_share <= 0 or not self.use_signal or len(self.windows) < 2:
            return None
        rng = random.Random(f"mix:{self.seed}:{idx}")
        if rng.random() >= self.mix_others_share:
            return None
        own = self.questions[idx]["window"]
        other = own
        while other == own:
            other = rng.choice(self.windows)
        return other

    def __getitem__(self, idx: int) -> dict:
        return self.sample(idx, others_from=self.mix_window(idx))

    def shift_for(self, idx: int) -> float | None:
        """A constant that moves a ``level`` question's channel mean to the middle of a neighbouring range."""
        change = self.perturbation(idx, "near")
        return None if change is None else change["add"]

    def perturbation(self, idx: int, name: str) -> dict | None:
        """A change of one channel that changes the answer, or None if it does not apply.

        ``level`` questions: ``near`` adds a constant that moves the mean to the middle of a
        neighbouring range; ``far`` moves it two or three ranges away; ``scale`` multiplies the
        channel (between 0.25 and 4 times, same sign) so that its mean lands in the middle of
        another range. ``highest`` questions: ``lower`` subtracts a constant from the highest
        channel so that the runner-up leads by 0.5."""
        q = self.questions[idx]
        means = self.reader.read((q["window"],)).mean(0)
        now = LETTERS.index(q["answer"])
        if name == "lower":
            if q["type"] != "highest":
                return None
            values = means[q["channels"]]
            runner_up = float(np.sort(values)[-2])
            return {"channel": q["channels"][now], "add": runner_up - 0.5 - float(values[now])}
        if q["type"] != "level":
            return None
        c = q["channels"][0]
        e = self.bank["level_edges"][c]
        centres = [e[0] - OUTER_RANGE, (e[0] + e[1]) / 2, (e[1] + e[2]) / 2, e[2] + OUTER_RANGE]
        mean = float(means[c])
        if name == "near":
            target = now + 1 if now < 3 and (now == 0 or idx % 2 == 0) else now - 1
            return {"channel": c, "add": centres[target] - mean}
        if name == "far":
            far = [t for t in range(4) if abs(t - now) >= 2]
            return {"channel": c, "add": centres[far[idx % len(far)]] - mean}
        if name == "scale":
            ok = [t for t in range(4) if t != now and mean * centres[t] > 0 and 0.25 <= centres[t] / mean <= 4]
            return {"channel": c, "mul": centres[ok[idx % len(ok)]] / mean} if ok else None
        raise ValueError(name)


def load_computed(data: dict, side: str, eos_token: str = "", mix_others_share: float = 0.0,
                  seed: int = 0) -> ComputedQADataset:
    """The dataset of one side ("train" or "test") of the question file a ``data:`` section names.
    ``mix_others_share`` is passed by the training loader only (``data.mix_others_share``)."""
    import json

    stored = json.loads(Path(data["questions"]).read_text())
    use_signal = bool(data.get("use_signal", True))
    return ComputedQADataset(
        stored[side], stored["bank"], Path(data["root"]) / "time_series_data.h5" if use_signal else None,
        use_signal=use_signal, eos_token=eos_token, mix_others_share=mix_others_share, seed=seed,
    )

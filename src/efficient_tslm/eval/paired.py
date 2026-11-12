"""Paired comparisons of two evaluations of the same questions.

Questions that share a signal are not independent: one window carries about seven stage-2
questions, and 10-cycle histories overlap heavily. Intervals therefore resample *groups*: a
window for one-window questions, and for histories every set of histories connected through a
shared window.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from efficient_tslm.data.enginemt import clean_question


def signal_groups(pairs: list) -> list[int]:
    """One group label per question: questions whose inputs share any window get the same label."""
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in pairs:
        for i in p.ids[1:]:
            parent[find(i)] = find(p.ids[0])
    return [find(p.ids[0]) for p in pairs]


def cluster_bootstrap(values, groups, resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``values`` and its 95% interval, resampling whole groups with replacement."""
    by_group = defaultdict(list)
    for v, g in zip(values, groups):
        by_group[g].append(float(v))
    sums = np.array([sum(v) for v in by_group.values()])
    counts = np.array([len(v) for v in by_group.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(resamples, len(sums)))
    estimates = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def question_type(pair) -> str:
    """Stage-2 and stage-3 question templates of EngineMT-QA; the stage name otherwise."""
    q = clean_question(pair.question).split("\n")[0]
    if pair.stage == 2:
        if "health status of" in q:
            return "health of " + q.split("health status of ")[1].split(" of the")[0]
        if "potential health state" in q:
            return "health state"
        return "faulty components"
    if pair.stage == 3:
        return "condition" if "qualitative condition" in clean_question(pair.question) else "failure probability"
    return f"stage {pair.stage}"

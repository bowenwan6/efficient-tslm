"""Which test questions an evaluation answers, and in which order.

Every script that pairs results question by question uses this one function, and identifies a
question by its position in the returned list. (Record line, stage and reference answer are not
a unique key: one record can hold several questions with the same answer.)
"""

from __future__ import annotations

import random
from collections import defaultdict


def choose_test_pairs(
    pairs: list, closed_per_stage: int, open_per_stage: int, seed: int = 0, stages: list[int] | None = None
) -> list:
    """Pairs with a non-empty answer, stage by stage; ``0`` keeps every question of that kind.
    ``stages`` keeps only those stages (``None``: all)."""
    by_stage = defaultdict(list)
    for p in pairs:
        if stages and p.stage not in set(stages):
            continue
        if p.answer.strip():  # some released answers are empty
            by_stage[p.stage].append(p)
    rng = random.Random(seed)
    chosen = []
    for stage in sorted(by_stage):
        group = by_stage[stage]
        n = closed_per_stage if group[0].attribute == "close" else open_per_stage
        chosen += group if not n or len(group) <= n else rng.sample(group, n)
    return chosen

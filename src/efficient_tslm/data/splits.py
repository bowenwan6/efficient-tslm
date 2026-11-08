"""Train/test splits of EngineMT-QA with no signal window on both sides.

The released test set shares windows with the training set (ITFormer issue #34: 66.7% of
test QA pairs also appear verbatim in training). There are no engine ids, and 10-window
histories link windows together, so windows are grouped into connected components (two
windows are connected when one jsonl line uses both). Two rules:

* ``component_split`` (default): pool all lines and assign whole components to train or test
  at random until the test side holds ``test_frac`` of the QA pairs. All four stages stay in
  the test set.
* ``clean_test_rows``: keep the released training set and drop every test line whose
  component has a training line. Every 10-window history shares windows with training, so
  this leaves stages 1-2 only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


class _UnionFind:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def clean_test_rows(
    train_rows: Sequence[tuple[int, ...]], test_rows: Sequence[tuple[int, ...]]
) -> tuple[list[int], list[int]]:
    """Return (kept, dropped) indices into ``test_rows``."""
    uf = _UnionFind()
    for ids in list(train_rows) + list(test_rows):
        for w in ids[1:]:
            uf.union(ids[0], w)
        uf.find(ids[0])
    train_roots = {uf.find(ids[0]) for ids in train_rows}
    kept, dropped = [], []
    for i, ids in enumerate(test_rows):
        (dropped if uf.find(ids[0]) in train_roots else kept).append(i)
    return kept, dropped


def components(rows: Sequence[tuple[int, ...]]) -> list[int]:
    """Component id (a representative window) of every line."""
    uf = _UnionFind()
    for ids in rows:
        for w in ids[1:]:
            uf.union(ids[0], w)
        uf.find(ids[0])
    return [uf.find(ids[0]) for ids in rows]


def component_split(
    rows: Sequence[tuple[int, ...]], pairs_per_row: Sequence[int], test_frac: float = 0.2, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Return (train, test) indices into ``rows`` with no component on both sides."""
    import random

    comp = components(rows)
    weight: dict[int, int] = {}
    for c, n in zip(comp, pairs_per_row):
        weight[c] = weight.get(c, 0) + n
    order = sorted(weight)
    random.Random(seed).shuffle(order)
    target, taken, test_comps = test_frac * sum(weight.values()), 0, set()
    for c in order:
        if taken >= target:
            break
        test_comps.add(c)
        taken += weight[c]
    train = [i for i, c in enumerate(comp) if c not in test_comps]
    test = [i for i, c in enumerate(comp) if c in test_comps]
    return train, test


def overlapping_windows(
    train_rows: Sequence[tuple[int, ...]], test_rows: Sequence[tuple[int, ...]]
) -> int:
    train_windows = {w for ids in train_rows for w in ids}
    return sum(1 for w in {w for ids in test_rows for w in ids} if w in train_windows)


def verbatim_duplicates(train_pairs, test_pairs) -> int:
    """Test QA pairs whose (windows, question, answer) also occur in training."""
    seen = {(p.ids, p.question, p.answer) for p in train_pairs}
    return sum((p.ids, p.question, p.answer) in seen for p in test_pairs)


def stage_counts(pairs) -> dict[str, int]:
    counts = Counter(p.stage for p in pairs)
    return {str(k): counts[k] for k in sorted(counts)}

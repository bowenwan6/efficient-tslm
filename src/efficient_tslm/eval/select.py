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


def positions_of_records(records: list[dict], asked: list) -> list[int]:
    """Position in ``asked`` of each prediction record, checked against the record's own fields.

    Records carry ``index`` since it was introduced; older files are in the order evaluate.py
    writes them, closed questions first and open ones after.
    """
    written = [i for kind in ("close", "open") for i, p in enumerate(asked) if p.attribute == kind]
    if len(records) != len(asked):
        raise ValueError(f"{len(records)} records for {len(asked)} questions: not the same evaluation")
    positions = [int(r["index"]) if "index" in r else written[line] for line, r in enumerate(records)]
    for pos, r in zip(positions, records):
        p = asked[pos]
        if (p.row, p.stage, p.answer.strip()) != (r["row"], r["stage"], r["reference"]):
            raise ValueError("the predictions do not match the evaluation order of this split")
    return positions


def matched_donors(chosen: list, groups: list, seed: int = 0) -> list[int | None]:
    """For each question, another question with the *same* stage and question text whose signal
    shares no window with it (different ``groups`` label), preferring one with a different
    reference answer; ``None`` when there is none.

    Because the question is the same, the donor's reference is the correct answer for the
    donor's signal, so a swap of one modality can be scored against both answers: does the
    model follow its own signal or the donor's?
    """
    from efficient_tslm.data.enginemt import clean_question

    by_key: dict[tuple, list[int]] = defaultdict(list)
    for i, p in enumerate(chosen):
        by_key[(p.stage, clean_question(p.question))].append(i)
    rng = random.Random(seed)
    out: list[int | None] = []
    for i, p in enumerate(chosen):
        same = [j for j in by_key[(p.stage, clean_question(p.question))] if groups[j] != groups[i]]
        differ = [j for j in same if chosen[j].answer.strip() != p.answer.strip()]
        pool = differ or same
        out.append(rng.choice(pool) if pool else None)
    return out


def donor_indices(chosen: list, seed: int = 0) -> list[int]:
    """For each question, the index of a question of the same stage from a different jsonl line."""
    rng = random.Random(seed)
    donors = list(range(len(chosen)))
    first_by_stage: dict[int, dict[int, int]] = defaultdict(dict)
    for i, p in enumerate(chosen):
        first_by_stage[p.stage].setdefault(p.row, i)
    for stage, first in first_by_stage.items():
        rows = list(first)
        rng.shuffle(rows)
        following = {row: rows[(k + 1) % len(rows)] for k, row in enumerate(rows)}
        for i, p in enumerate(chosen):
            if p.stage == stage:
                donors[i] = first[following[p.row]]
    return donors

"""PDF's model-independent JSONL contract; no normalization or prompt statistics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

FIELDS = ('id', 'dataset', 'series', 'channel_names', 'sample_rate_hz',
          'question', 'options', 'answer', 'task', 'group', 'split')


def validate_sample(row: dict) -> None:
    if set(row) != set(FIELDS):
        raise ValueError('Sample must contain exactly the 11 schema fields')
    for key in ('id', 'dataset', 'question', 'answer', 'task', 'group', 'split'):
        if not isinstance(row[key], str):
            raise ValueError(f'{key} must be a string')
    if not row['id'] or not row['group'] or row['dataset'] not in {'sentsr', 'cwru', 'enginemt'}:
        raise ValueError('Invalid identity/dataset')
    if row['split'] not in {'train', 'test', *(f'fold{i}' for i in range(5))}:
        raise ValueError('Invalid split')
    rate = row['sample_rate_hz']
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid sample rate')
    series, names = row['series'], row['channel_names']
    if not isinstance(series, list) or not series or not isinstance(names, list) or len(series) != len(names):
        raise ValueError('Channel mismatch')
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError('Invalid channel names')
    if not all(isinstance(c, list) and c for c in series) or len({len(c) for c in series}) != 1:
        raise ValueError('Series must be rectangular [channel][time]')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for c in series for v in c):
        raise ValueError('Series must contain finite numbers')
    options = row['options']
    if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
        raise ValueError('Invalid options')
    if options and (len(options) != 4 or any(not o.startswith(f'{k}: ') for k, o in zip('abcd', options))
                    or row['answer'] not in 'abcd' or len(row['answer']) != 1):
        raise ValueError('MCQ requires four a-d options and an answer letter')


def group_folds(groups, seed: int = 0, folds: int = 5) -> dict[str, int]:
    """Balanced, input-order-independent assignment of whole groups."""
    if folds < 2:
        raise ValueError('At least two folds required')
    ordered = sorted(set(groups), key=lambda g: (hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest(), g))
    if len(ordered) < folds:
        raise ValueError('Fewer groups than folds')
    return {g: i % folds for i, g in enumerate(ordered)}


def write_jsonl(path: str | Path, rows) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count, seen = 0, set()
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            validate_sample(row)
            if row['id'] in seen:
                raise ValueError(f'Duplicate sample id: {row["id"]}')
            seen.add(row['id'])
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            count += 1
    return count

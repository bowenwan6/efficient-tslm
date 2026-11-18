"""Read the official SenTSR release (CC BY-NC 4.0), preserving published values."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from efficient_tslm.data.schema import group_folds, validate_sample

REPO_ID = 'ZLHe0/SenTSR-Bench'
REVISION = '92c64e050b6d87bc45087aae9642589c236f5554'
FILENAME = 'SenTSR-Bench_evaluation.json'
TASKS = {'what_happened', 'how_happened', 'suggested_fix'}


def download_sentsr(root: str | Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO_ID, FILENAME, repo_type='dataset',
                               revision=REVISION, local_dir=root))


def read_sentsr(path: str | Path, *, seed: int = 0, strict: bool = True) -> list[dict]:
    entries = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = []
    for entry in entries:
        # The release has no sequence IDs. Hash the complete signal AND channel ordering;
        # all three questions and even reordered input share the same group.
        signal = json.dumps([entry['cols'], entry['timeseries']], separators=(',', ':'), allow_nan=False)
        group = 'sequence_' + hashlib.sha256(signal.encode()).hexdigest()
        task, index = entry['question_type'], entry['correct_index']
        options = entry['options']
        if task not in TASKS or type(index) is not int or index not in range(4) or len(options) != 4:
            raise ValueError('Invalid SenTSR task/options/correct_index')
        if options[index] != entry['answer']:
            raise ValueError('SenTSR answer disagrees with correct_index')
        # Official questions embed the choices after this marker (literal \\n in release).
        question = entry['question'].replace('\\n', '\n').split('Choose from:', 1)[0].strip()
        row = dict(id=f'sentsr/{group}/{task}', dataset='sentsr',
                   series=[[float(v) for v in c] for c in entry['timeseries']],
                   channel_names=entry['cols'], sample_rate_hz=1 / 3600,
                   question=question, options=[f'{k}: {v}' for k, v in zip('abcd', options)],
                   answer='abcd'[index], task=task, group=group, split='fold0')
        validate_sample(row)
        rows.append(row)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate sequence/task')
    groups = {r['group'] for r in rows}
    if strict:
        counts = Counter(r['group'] for r in rows)
        if len(rows) != 330 or len(groups) != 110 or set(counts.values()) != {3}:
            raise ValueError('Expected official 330 questions / 110 sequences / 3 tasks each')
        if any({r['task'] for r in rows if r['group'] == g} != TASKS for g in groups):
            raise ValueError('Missing question type')
    assignment = group_folds(groups, seed)
    for row in rows:
        row['split'] = f'fold{assignment[row["group"]]}'
    return rows

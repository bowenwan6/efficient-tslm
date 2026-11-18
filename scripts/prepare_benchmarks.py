"""Prepare independent benchmark JSONL and ten real samples per dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from efficient_tslm.data.cwru import download_cwru, iter_cwru, recording_manifest, recording_split
from efficient_tslm.data.schema import write_jsonl
from efficient_tslm.data.sentsr import FILENAME, REVISION, download_sentsr, read_sentsr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['sentsr', 'cwru', 'all'], default='all')
    p.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    p.add_argument('--out-dir', type=Path, default=Path('data/processed'))
    p.add_argument('--download', action='store_true', help='Fetch original official files')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test-load', type=int, default=3)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset in {'sentsr', 'all'}:
        root = args.raw_dir / 'sentsr'
        path = download_sentsr(root) if args.download else root / FILENAME
        rows = read_sentsr(path, seed=args.seed)
        write_jsonl(args.out_dir / 'sentsr.jsonl', rows)
        write_jsonl(args.out_dir / 'sentsr.samples10.jsonl', rows[:10])
        report = dict(revision=REVISION, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      questions=len(rows), sequences=len({r['group'] for r in rows}),
                      folds=dict(Counter(r['split'] for r in rows)), seed=args.seed)
        (args.out_dir / 'sentsr.audit.json').write_text(json.dumps(report, indent=2) + '\n')
        print('SenTSR:', report)
    if args.dataset in {'cwru', 'all'}:
        root = args.raw_dir / 'cwru'
        manifest = download_cwru(root) if args.download else recording_manifest()
        splits = recording_split(manifest, test_load=args.test_load)
        (args.out_dir / 'cwru.recordings.json').write_text(json.dumps(
            [{**r, 'split': splits[r['recording']]} for r in manifest], indent=2) + '\n')
        samples, seen, counts = [], set(), Counter()

        def audited_rows():
            for row in iter_cwru(root, manifest, test_load=args.test_load):
                counts[row['split']] += 1
                if row['group'] not in seen and len(samples) < 10:
                    samples.append(row)
                    seen.add(row['group'])
                yield row

        total = write_jsonl(args.out_dir / 'cwru.jsonl', audited_rows())
        write_jsonl(args.out_dir / 'cwru.samples10.jsonl', samples)
        report = dict(windows=total, split_windows=dict(counts),
                      recordings=len(manifest), split_recordings=dict(Counter(splits.values())),
                      test_load=args.test_load, window_points=2048, stride=2048)
        (args.out_dir / 'cwru.audit.json').write_text(json.dumps(report, indent=2) + '\n')
        print('CWRU:', report)


if __name__ == '__main__':
    main()

"""Original CWRU MATLAB recordings; DE-only, no resampling or normalization."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

BASE_URL = 'https://engineering.case.edu/sites/default/files'
SOURCE = 'https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data'
LABELS = {'normal': 'a', 'inner_race': 'b', 'outer_race': 'c', 'ball': 'd'}


def recording_manifest() -> list[dict]:
    """40 recordings: normal + 3 diameters x 3 faults, four motor loads.

    Outer-race subset uses only 6 o'clock position. Normal DE is 48 kHz;
    faulty DE is 12 kHz. FE is deliberately excluded (mixed channel rates).
    """
    rows = []
    for label, diameter, first in [
        ('normal', 0, 97),
        ('inner_race', .007, 105), ('ball', .007, 118), ('outer_race', .007, 130),
        ('inner_race', .014, 169), ('ball', .014, 185), ('outer_race', .014, 197),
        ('inner_race', .021, 209), ('ball', .021, 222), ('outer_race', .021, 234),
    ]:
        for load in range(4):
            number = first + load
            rows.append(dict(recording=f'recording_{number}', file=f'{number}.mat',
                             url=f'{BASE_URL}/{number}.mat', label=label,
                             mat_key=f'X{number:03d}_DE_time',
                             answer_letter=LABELS[label], fault_diameter_in=diameter,
                             load_hp=load, outer_race_position=6 if label == 'outer_race' else None,
                             sample_rate_hz=48000 if label == 'normal' else 12000,
                             channel_names=['drive_end']))
    return rows


def read_recording(path: str | Path, mat_key: str | None = None) -> np.ndarray:
    """Return [1,time] from exactly one DE_time variable (prefixes vary)."""
    mat = loadmat(path)
    keys = [mat_key] if mat_key is not None and mat_key in mat else (
        [] if mat_key is not None else [k for k in mat if k.endswith('_DE_time')])
    if len(keys) != 1:
        raise ValueError(f'{path}: expected exactly one *_DE_time variable')
    raw = np.asarray(mat[keys[0]])
    if raw.ndim != 2 or 1 not in raw.shape or not raw.size:
        raise ValueError(f'{path}: DE channel must be a nonempty vector')
    values = raw.reshape(1, -1).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'{path}: nonfinite signal')
    return values


def download_cwru(root: str | Path, manifest: list[dict] | None = None) -> list[dict]:
    """Download atomically, parse-check even cached files, record SHA256 provenance."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    audited = []
    for rec in recording_manifest() if manifest is None else manifest:
        path = root / rec['file']
        if not path.exists():
            tmp = path.with_suffix('.mat.part')
            try:
                with urlopen(rec['url'], timeout=60) as response, tmp.open('wb') as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                read_recording(tmp, rec.get('mat_key'))
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        read_recording(path, rec.get('mat_key'))
        audited.append({**rec, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / 'download_manifest.json').write_text(json.dumps(audited, indent=2) + '\n')
    return audited


def recording_split(manifest: list[dict], *, test_load: int = 3) -> dict[str, str]:
    """Hold out one motor load across every condition, before any windowing."""
    if test_load not in range(4):
        raise ValueError('test_load must be 0..3')
    groups = [r['recording'] for r in manifest]
    if len(groups) != len(set(groups)) or len({r['file'] for r in manifest}) != len(manifest):
        raise ValueError('Duplicate recording/file')
    result = {r['recording']: 'test' if r['load_hp'] == test_load else 'train' for r in manifest}
    if set(result.values()) != {'train', 'test'}:
        raise ValueError('Need recordings on both sides of the split')
    return result


def iter_cwru(root: str | Path, manifest: list[dict] | None = None, *,
              test_load: int = 3, stride: int = 2048):
    """Full 2048-point windows; discard tail, never pad. QA awaits Xin's template.

    Labels are in recording_manifest(), keyed by the JSONL group, not injected into
    question/answer or added as a twelfth field.
    """
    if type(stride) is not int or stride < 1:
        raise ValueError('stride must be a positive integer')
    manifest = recording_manifest() if manifest is None else manifest
    splits = recording_split(manifest, test_load=test_load)
    for rec in manifest:
        values = read_recording(Path(root) / rec['file'], rec.get('mat_key'))
        if values.shape[1] < 2048:
            raise ValueError(f'{rec["file"]}: shorter than one window')
        for start in range(0, values.shape[1] - 2048 + 1, stride):
            yield dict(id=f'cwru/{rec["recording"]}/{start:08d}', dataset='cwru',
                       series=values[:, start:start + 2048].tolist(),
                       channel_names=rec['channel_names'], sample_rate_hz=rec['sample_rate_hz'],
                       question='', options=[], answer='', task='fault_type',
                       group=rec['recording'], split=splits[rec['recording']])

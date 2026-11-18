"""Network-free fixtures follow the real release layouts; no real signals in Git."""
import copy
import json

import numpy as np
import pytest
from scipy.io import savemat

from efficient_tslm.data.cwru import (
    download_cwru,
    iter_cwru,
    read_recording,
    recording_manifest,
    recording_split,
)
from efficient_tslm.data.schema import FIELDS, group_folds, validate_sample, write_jsonl
from efficient_tslm.data.sentsr import TASKS, read_sentsr


@pytest.fixture
def sentsr_file(tmp_path):
    rows = []
    for i in range(110):
        for task in sorted(TASKS):
            rows.append(dict(timeseries=[[float(i), 2.25], [3., 4.], [5., 6.]],
                             cols=['Acceleration', 'Velocity', 'Temperature'],
                             question='Read the signal.\\nWhat happened?\\nChoose from: ["X"]',
                             question_type=task, options=['X', 'Y', 'Z', 'W'],
                             correct_index=i % 4, answer=['X', 'Y', 'Z', 'W'][i % 4]))
    path = tmp_path / 'sentsr.json'
    path.write_text(json.dumps(rows))
    return path, rows


def test_sentsr_release_layout_and_folds(sentsr_file, tmp_path):
    path, original = sentsr_file
    rows = read_sentsr(path)
    assert len(rows) == 330
    assert len({r['group'] for r in rows}) == 110
    for fold in range(5):
        test = {r['group'] for r in rows if r['split'] == f'fold{fold}'}
        train = {r['group'] for r in rows if r['split'] != f'fold{fold}'}
        assert len(test) == 22 and test.isdisjoint(train)
    assert rows[0]['series'] == original[0]['timeseries']
    assert rows[0]['sample_rate_hz'] == 1 / 3600
    assert rows[1]['answer'] == 'a'
    assert rows[0]['options'] == ['a: X', 'b: Y', 'c: Z', 'd: W']
    assert rows[0]['question'] == 'Read the signal.\nWhat happened?'
    assert write_jsonl(tmp_path / 'sample.jsonl', rows) == 330
    before = {r['id']: r['split'] for r in rows}
    path.write_text(json.dumps(original[::-1]))
    assert {r['id']: r['split'] for r in read_sentsr(path)} == before


@pytest.mark.parametrize('change', ['index', 'answer', 'duplicate', 'count'])
def test_sentsr_rejects_bad_release(sentsr_file, change):
    path, rows = sentsr_file
    if change == 'index':
        rows[0]['correct_index'] = -1
    elif change == 'answer':
        rows[0]['answer'] = 'wrong'
    elif change == 'duplicate':
        rows[1] = rows[0]
    else:
        rows.pop()
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        read_sentsr(path)


@pytest.fixture
def cwru_files(tmp_path):
    manifest = [r for r in recording_manifest() if r['load_hp'] in {0, 3}]
    signal = np.arange(4099, dtype=float) / 17 - 20
    for rec in manifest:
        savemat(tmp_path / rec['file'], {rec['mat_key']: signal[:, None],
                                       'X999_FE_time': (signal + 100)[:, None]})
    return tmp_path, manifest, signal


def test_cwru_windows_labels_rates_and_recording_split(cwru_files):
    root, manifest, signal = cwru_files
    rows = list(iter_cwru(root, manifest))
    assert len(rows) == len(manifest) * 2
    assert len({r['id'] for r in rows}) == len(rows)
    for r in rows:
        validate_sample(r)
        assert set(r) == set(FIELDS)
        assert len(r['series']) == 1 and len(r['series'][0]) == 2048
        assert r['question'] == r['answer'] == '' and r['options'] == []
    np.testing.assert_array_equal(rows[0]['series'][0], signal[:2048])
    np.testing.assert_array_equal(rows[1]['series'][0], signal[2048:4096])
    train = {r['group'] for r in rows if r['split'] == 'train'}
    test = {r['group'] for r in rows if r['split'] == 'test'}
    assert train and test and train.isdisjoint(test)
    assert {r['label']: r['answer_letter'] for r in manifest} == {
        'normal': 'a', 'inner_race': 'b', 'outer_race': 'c', 'ball': 'd'}
    assert {r['sample_rate_hz'] for r in manifest if r['label'] == 'normal'} == {48000}
    assert recording_split(manifest) == recording_split(manifest[::-1])
    assert next(r for r in manifest if r['file'] == '105.mat')['label'] == 'inner_race'


def test_cwru_99_selects_own_signal_not_embedded_98(tmp_path):
    path = tmp_path / '99.mat'
    savemat(path, {'X098_DE_time': np.zeros((4096, 1)),
                   'X099_DE_time': np.ones((4096, 1)) * 9})
    np.testing.assert_array_equal(read_recording(path, 'X099_DE_time'), np.full((1, 4096), 9.))
    with pytest.raises(ValueError):
        read_recording(path)
    with pytest.raises(ValueError):
        read_recording(path, 'X100_DE_time')


def test_cwru_cache_is_parsed_and_hashed(cwru_files, monkeypatch):
    root, manifest, _ = cwru_files
    monkeypatch.setattr('efficient_tslm.data.cwru.urlopen', lambda *a, **k: pytest.fail('network'))
    audited = download_cwru(root, manifest)
    assert all(len(r['sha256']) == 64 for r in audited)
    (root / manifest[0]['file']).write_text('<html>bad response</html>')
    with pytest.raises((ValueError, IndexError)):
        download_cwru(root, manifest)


def test_bad_mat_and_short_window(cwru_files):
    root, manifest, _ = cwru_files
    savemat(root / manifest[0]['file'], {manifest[0]['mat_key']: np.ones((10, 1))})
    with pytest.raises(ValueError, match='shorter'):
        list(iter_cwru(root, manifest))
    with pytest.raises(ValueError):
        list(iter_cwru(root, manifest, stride=0))
    with pytest.raises(ValueError):
        recording_split(manifest + manifest[:1])


@pytest.mark.parametrize('field,value', [
    ('series', [[float('nan')]]), ('series', [[1.], [2., 3.]]),
    ('channel_names', []), ('sample_rate_hz', 0), ('answer', 'e'), ('split', 'random'),
])
def test_schema_rejects_invalid(sentsr_file, field, value):
    row = copy.deepcopy(read_sentsr(sentsr_file[0])[0])
    row[field] = value
    with pytest.raises(ValueError):
        validate_sample(row)


def test_seed_and_duplicate_ids(sentsr_file, tmp_path):
    assert group_folds([str(i) for i in range(110)], 0) != group_folds([str(i) for i in range(110)], 1)
    row = read_sentsr(sentsr_file[0])[0]
    with pytest.raises(ValueError, match='Duplicate'):
        write_jsonl(tmp_path / 'duplicate.jsonl', [row, row])


def test_download_atomic_success_and_failure(tmp_path, monkeypatch):
    from io import BytesIO

    rec = recording_manifest()[0]
    payload = BytesIO()
    savemat(payload, {rec['mat_key']: np.ones((2048, 1))})
    monkeypatch.setattr('efficient_tslm.data.cwru.urlopen',
                        lambda *a, **k: BytesIO(payload.getvalue()))
    result = download_cwru(tmp_path, [rec])
    assert len(result) == 1 and (tmp_path / rec['file']).exists()
    assert not list(tmp_path.glob('*.part'))
    (tmp_path / rec['file']).unlink()
    monkeypatch.setattr('efficient_tslm.data.cwru.urlopen',
                        lambda *a, **k: BytesIO(b'<html>not a mat file</html>'))
    with pytest.raises((ValueError, IndexError)):
        download_cwru(tmp_path, [rec])
    assert not (tmp_path / rec['file']).exists()
    assert not list(tmp_path.glob('*.part'))

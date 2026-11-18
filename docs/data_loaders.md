# Yuetong: independent data handoff (11/19)

These tools implement pages 1-2 of the Team 11 plan without a checkpoint or Xin's
QA template. The existing EngineMT training adapter is unchanged; it uses a
separate normalized model-input format. New loaders return plain Python dicts,
not model prompts or tensors. Importing the data package no longer eagerly loads
EngineMT's training dependencies; its existing public exports remain available.

## Run

From the repository root, in the project's Python environment:

```bash
python -m pip install -e '.[dev]'
python scripts/prepare_benchmarks.py --dataset all --download
# Reuse downloaded files offline:
python scripts/prepare_benchmarks.py --dataset all
pytest
ruff check src scripts tests
```

For data preparation alone, `numpy scipy huggingface_hub` suffice; set
`PYTHONPATH=src` when the project is not installed. `--dataset sentsr` or `cwru`
selects one loader. `--raw-dir`, `--out-dir`, `--seed` (SenTSR only), and
`--test-load` (CWRU, 0..3, default 3) are explicit configuration switches.
Downloads happen only with `--download`. CWRU downloads use temporary files and
validate MATLAB signals before rename. Cached files are also parsed and hashed.
Missing, ambiguous, nonfinite, and short recordings fail visibly.

Outputs under ignored `data/processed/`:

- `sentsr.jsonl`, `cwru.jsonl`: full datasets.
- `sentsr.samples10.jsonl`, `cwru.samples10.jsonl`: ten real samples each; CWRU
  takes one complete window from each of the first ten recordings.
- `cwru.recordings.json`: true labels and provenance keyed by `recording`, which
  equals the JSONL `group`. Includes label, answer letter, diameter, load,
  outer-race position, MATLAB variable, rate, source URL, split and downloaded
  SHA256 when `--download` was used. Raw cache also holds `download_manifest.json`.
- `sentsr.audit.json`, `cwru.audit.json`: counts and split configuration.

## Exact 11-field contract

| Field | Meaning |
| --- | --- |
| `id` | Unique within dataset; sequence/task or recording/window start |
| `dataset` | `sentsr` or `cwru` |
| `series` | Finite floats, rectangular `[channel][time]`; no loader normalization |
| `channel_names` | Ordered names corresponding to channels |
| `sample_rate_hz` | Positive number; SenTSR `1/3600`, CWRU DE 12000 or 48000 |
| `question` | Stem without embedded options; CWRU empty string |
| `options` | Four strings `a: ...` through `d: ...`; CWRU empty list |
| `answer` | SenTSR correct letter `a`-`d`; CWRU empty string |
| `task` | Official SenTSR question type, or CWRU `fault_type` |
| `group` | Content-based sequence ID or `recording_N` |
| `split` | `fold0`..`fold4`, or `train`/`test` |

`schema.validate_sample` checks exact keys, shape, rates, finite values, and MCQ
mapping. `write_jsonl` also rejects duplicate sample IDs. No means, variances,
label text, or other computed statistics are added to questions.

## SenTSR source and fold policy

Official data: https://huggingface.co/datasets/ZLHe0/SenTSR-Bench

Pinned revision: `92c64e050b6d87bc45087aae9642589c236f5554`, file
`SenTSR-Bench_evaluation.json`, CC BY-NC 4.0. Authors: Zelin He et al.,
*SenTSR-Bench: Thinking with Injected Knowledge for Time-Series Reasoning*.
Honor attribution/noncommercial terms for downloaded data and derived samples.

The official release contains 330 rows, 110 distinct three-channel sequences,
with three question types per sequence. It has **already been standardized by
its publisher using median/MAD**. We retain the published values exactly; the
unstandardized physical sensor measurements are not present in the release.
Hourly sampling is represented by exact `1/3600` Hz rather than a rounded value.
The release embeds choices after `Choose from:`; those are removed from the stem
and mapped to PDF-style options using `correct_index`, checked against the
published answer text.

There are no official sequence IDs. Hash the full published waveform and ordered
channel names using SHA256. This groups repeated signals even if rows are
reordered. Sort groups by SHA256(seed:group), then assign round-robin to five
folds. With seed 0 this yields exactly 22 sequences / 66 questions per fold.
For cross-validation iteration k, use fold k as test and the other four as train.
Never split individual questions. Assignment is deterministic for the same input
set and seed, independent of row order; changing the dataset can change folds.
Strict count/task validation is on by default; `strict=False` is only for small
fixtures/custom subsets with at least five groups.

## CWRU scope, labels and leakage prevention

Original MATLAB data and label tables:

- https://engineering.case.edu/bearingdatacenter/normal-baseline-data
- https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
- https://engineering.case.edu/bearingdatacenter/download-data-file

The initial manifest is an explicit **40-recording subset**, not the complete
CWRU archive: four normal loads, plus inner-race/ball/outer-race defects at
0.007/0.014/0.021 inches and four loads (0/1/2/3 HP). Outer race is only the
6 o'clock position. No 0.028-inch, other outer positions, FE-fault or 48k-fault
experiments are claimed. Only drive-end signal is exported, avoiding channels
with different rates in a single array. Normal baseline DE uses 48 kHz; fault DE
uses 12 kHz. Do not compare durations by point count without using these rates.
No downsampling, denoising, padding or normalization occurs.

Label-to-future-option mapping follows the PDF's example:
`normal -> a`, `inner_race -> b`, `outer_race -> c`, `ball -> d`.
This mapping is in `cwru.LABELS` and the recording sidecar. Pending Xin's template,
all three QA fields remain empty; a sample is not yet an evaluable QA pair.
Xin should join `sample['group']` to `recording['recording']` for the true label,
then fill question/options/answer together. Labels must not become prompt hints.

The split holds out **motor load 3 HP** in every condition, before windowing:
30 recordings train, 10 test. It is a load-generalization protocol rather than a
random window split. Full windows have 2048 points, default stride 2048; trailing
partial windows are dropped. Custom stride remains within each recording.

Each record explicitly selects `XNNN_DE_time`. In particular, official `99.mat`
contains both X098 and X099 arrays; selecting the first matching channel would
silently duplicate recording 98. The loader selects X099 and tests this case.
Hashes establish downloaded-byte provenance, not an independently authenticated
upstream checksum: the CWRU website does not expose a versioned release here.

## Verification and handoff

Network-free unit tests synthesize the actual JSON/MAT layouts and cover field
validation, raw-value preservation, a-d mapping, strict counts, five-fold group
disjointness, ordering determinism, recording split, label/rate mapping, window
boundaries/tail removal, ambiguous MAT variables and cached-file validation.
Real data is additionally exercised by the preparation command and its audits.

Do not commit raw data, generated sample waveforms or weights. All signals and
ten-sample files stay in ignored directories and can be reproduced by the command
above; share them outside Git with the accompanying source/license information.
Only source code, synthetic tests, docs and small signal-free audit summaries
belong in the PR. Zero-shot/model evaluation, final QA templates and wavelet
experiments are outside this independent task.

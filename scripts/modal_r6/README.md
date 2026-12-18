# R6 Dense training and evaluation on Modal A10

These scripts are the source snapshot for the [R6 A10 run][results]. The run
used one NVIDIA A10, seed 0, batch size 8, and up to 15 epochs. Epoch 14 was
selected by validation loss. The [release][release] contains the selected
checkpoint, resolved configuration, and run evidence.

| File | Purpose |
| --- | --- |
| `app.py` | Modal CPU staging and single-GPU smoke, train, and test entry points |
| `runner.py` | Resumable training, epoch validation, checkpoint selection, and formal evaluation |
| `evaluate_handoff.py` | Evaluate an exported checkpoint on a single BF16-capable NVIDIA GPU |
| `compare_banks.py` | Compare the contents and order of two computed-v3 question banks |
| `watch.py` | Monitor a deployed pipeline and resume after supported Modal failures |

## Run on Modal

Install and authenticate the Modal CLI. The launcher expects a directory named
`L4-R6-handoff` next to the repository checkout, containing
`3090-r6-seed0-config.json`, `computed_v3.json`, `validation.json`,
`prior-validation.manifest.json`, `clean_v1.json`, and `SHA256SUMS`. Use the
original R6 handoff bundle for the same question bank and held-out engine split.
The runner stages the pinned EngineMT HDF5 and Llama-3.2-1B revisions into a
Modal Volume.

From the repository root, check the inputs and stage them before launching
training. Choose a budget that fits the available GPU allocation. The following
uses a 15-epoch schedule and demonstrates a six-hour training session.

```bash
modal run scripts/modal_r6/app.py --action check
modal run scripts/modal_r6/app.py --action stage
modal run --detach scripts/modal_r6/app.py --action train --name r6-a10-seed0-v3 \
  --schedule-epochs 15 --target-epochs 15 --budget-minutes 360 --stop-stable-after 10
```

Continue with the same run name and schedule to resume from the saved optimizer
step. The Volume stores `resume.pt`, `epoch-NN.pt`, and validation records in
`runs/<name>/`. After selecting an epoch from validation, run the official
computed-v3 evaluation. For the published checkpoint:

```bash
modal run scripts/modal_r6/app.py --action test --name r6-a10-seed0-v3 --epoch 14
```

## Evaluate an exported checkpoint

Install the repository dependencies with `pip install -e .`. Prepare a run
directory containing `run-config.json` and `epoch-14.pt`. Pass directories for
the pinned base model and EngineMT HDF5, and the official v3 question file.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/modal_r6/evaluate_handoff.py \
  --run /path/to/run --epoch 14 --model /path/to/base-model \
  --data-root /path/to/enginemt --questions /path/to/computed_v3.json \
  --out /path/to/evaluation
```

The evaluator measures Own, Far, and Swap and benchmarks four configurations
with the same weights: Eager, SDPA, Eager with LoRA merge, and SDPA with LoRA
merge. The [final acceptance report][results] also documents a later timing
bench with a separate warm-up protocol.

[results]: ../../results/2026-12-17_modal_r6_acceptance/final-epoch-14/README.md
[release]: https://github.com/bowenwan6/efficient-tslm/releases/tag/r6-a10-interim-20261217

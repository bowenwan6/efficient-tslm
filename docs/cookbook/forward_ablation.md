# Forward ablation on two RTX 3090s

Each trial compares the last passing configuration with a candidate that changes one setting.
Start at Fix 1 R0 and try SDPA, answer-only logits, LLM gradient checkpointing, BF16 LoRA,
encoder checkpointing, then a 128-token tiled MLP. Failed and unclear trials leave the parent
unchanged. All runs use the 60-sample patch and the fixed TSLM data path.

## Run the full screen

From the repo root, prepare the model and computed QA files as in the cookbook. Use two idle
physical GPUs.

```bash
python scripts/run_cookbook_forward.py --out runs/cookbook-forward/screen \
  --model /path/to/cached/Llama-3.2-1B --gpus 1 2
```

If screening stops after writing `screening.json`, use the same command with `--resume` once
the previous launcher has exited. The driver resumes from the first unrecorded trial and
preserves completed measurements and interrupted logs. It waits when an assigned GPU is busy.

The script runs the cookbook loss/gradient check for each proposed change. Both arms of
the 300-step controlled profile run on the first card at micro-batch 4 (the largest R0 batch
that passed the capacity probe). The second card tests batch 8 for 20 steps, including the
known R0 OOM. Each comparison uses one physical card per benchmark. An OOM has no measured
peak memory or throughput. Throughput uses the end-of-run sample rate from the trainer.

The controlled resource gate requires both arms to complete 300 steps with finite logged
loss and gradients and `token_change > 0.05`. A candidate must save at least 0.25 GiB of peak
PyTorch reserved VRAM or improve throughput by at least 5% while increasing peak reserved
VRAM by at most 0.25 GiB. The batch 8 test records fit separately.

For every numerical and resource pass, train both arms for one epoch with seed 0, micro-batch
4 and gradient accumulation 2. Completed runs can be reused for an identical configuration
and split. `validation.manifest.json` identifies the original training engines held out for
these decisions. Questions use the frozen cookbook v3 task definitions. The original
cookbook test engines are held for the final evaluation.

The quality gate compares paired predictions for `own` accuracy and `far` follow rate on
questions whose reference changes. A result passes if the lower bound of the candidate-minus-parent
95% paired bootstrap interval is at least −3 percentage points for `own` and −5 for `far`.
An interval entirely below the margin fails. An interval crossing it is unclear. Both own
accuracies must clear the pooled chance floor by more than 5 percentage points.

## Read the results

- `screening.json` lists retained components and the gate evidence for each trial.
- Each trial keeps resolved configs, gradient comparisons, profile reports, training logs,
  and the validation predictions and paired intervals when quality training was run.
- `final/result.json` compares R0 and the retained stack on the controlled and target profiles and
  the held-out test. It includes `own`, `far`, `swap`, and the accuracy drop from hiding sensor
  tokens for the requested channels using the cookbook first-token masking check.

For a single trial, use `cookbook_forward.py plan`, then
`cookbook_forward.py run --profile controlled --gpu 1`. The single-trial profiling command
prints a plan until passed `--execute`.

## Cumulative ladder and R3 retests

`scripts/run_cookbook_ladder.py` measures the cumulative R0–R9 ladder. The A4000 and TITAN RTX
runners record the hardware used for their runs. Use `--help` on each runner for its required
inputs. Compare runtime and memory on the same GPU model.

The R3 retest runner evaluates Liger, encoder checkpointing and the expandable-segments allocator
one at a time against R3. It measures the R3 resource baseline on each selected A4000 so the
candidate's profiling comparison uses the same card. The queue uses up to two physical GPUs
from the listed candidates and waits for them to become idle.

```bash
python scripts/run_cookbook_r3_retests.py --out runs/cookbook-forward/r3-retests \
  --model /path/to/cached/Llama-3.2-1B \
  --validation runs/cookbook-forward/screen/validation.json --gpus 1 2
```

Use `--prepare-only` to write the resolved configs without starting CUDA work. The run writes
per-variant profiles and quality results, then records the paired intervals and gate decisions
in `results.json`.

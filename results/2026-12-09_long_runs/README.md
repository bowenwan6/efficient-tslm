# Computed questions on Llama-3.2-1B: fix 1 trained for 8 epochs, seeds 0 and 1

December 9, 2026, one H200. The released encoder and the level bypass (fix 1), each with seeds 0
and 1, trained for 8 epochs (27,792 steps) instead of 4. Everything else is as in
[`../2026-12-09_computed_gpu/`](../2026-12-09_computed_gpu/README.md): the same questions, split
by engine block, batch 8, a learning rate that rises over the first 3% of steps and falls linearly
to zero, the final checkpoint, and the same evaluation on all 3,362 test questions. The four arms
ran one after another on the same GPU.

| Arm | Config | Seed |
|---|---|---|
| `llama_released_seed0_e8` | `sp_computed_qa.yaml`, `train.epochs=8` | 0 |
| `llama_bypass_seed0_e8` | `sp_computed_qa_bypass.yaml`, `train.epochs=8` | 0 |
| `llama_released_seed1_e8` | `sp_computed_qa.yaml`, `train.epochs=8`, `train.seed=1` | 1 |
| `llama_bypass_seed1_e8` | `sp_computed_qa_bypass.yaml`, `train.epochs=8`, `train.seed=1` | 1 |

**Why 8 epochs.** At 4 epochs the second seed swapped the arms: the released encoder read the
asked channel and the bypass hardly did
([`../2026-12-09_replicate_mix/`](../2026-12-09_replicate_mix/README.md)). But by the convergence check of these
rules (the loss fell by at most 0.02 over the last six tenths of the steps), no 4-epoch run trained
with the series had converged. Bypass seed 0 had broken away from the others only after about 60% of its
steps. So "does not read" after 4 epochs could mean "has not read yet".

**Code and rules.** Code: branch `feature/deepstack` (PR #17) at `06ad823`. For these arms it runs
the same model, data and evaluation code as `main`. PR #17 adds DeepStack as an option, and both
configs leave it off. The rules are `long_runs` in `configs/eval/computed_rules.yaml` on that
branch. They were committed before any arm was trained and changed while the runs went on, each
time before the result the change could affect:

| Commit (UTC) | Change | Results known at the time |
|---|---|---|
| `06ad823` (09:57) | 8-epoch arms of seeds 1, 0, 2 and 3, then DeepStack (seeds 1, 0) and mixed windows (seed 1); the verdicts below | none |
| `cbbbc54` (12:02) | verdicts over four seeds, a minimum number of runs for the loss rule, a note on GPUs | none |
| `4b7d5f0` (16:18) | three seeds. Convergence check on the training loss. A run that neither reads nor has converged is left out, and its seed is re-run for 16 epochs | bypass seed 1 |
| `dfd3123` (18:39) | no 16-epoch re-runs: a left-out seed stays out | seed 1 |
| `ae9f78a` (19:47) | no DeepStack or mixed-windows arms | seed 1, bypass seed 0 |
| `665e22d` (19:58) | two seeds, 0 and 1: seed 2 stopped in training, seed 3 never started | seed 1, bypass seed 0 |

The later changes cut the plan to free the GPUs. `bypass_seed2_e8` was stopped at step 20,800 of
27,792 and is not used.

## Four arms

| | Released, seed 0 | Bypass, seed 0 | Released, seed 1 | Bypass, seed 1 |
|---|---:|---:|---:|---:|
| Accuracy, pooled (chance 0.279) | 0.694 | **0.980** | 0.719 | **0.955** |
| Level / highest / change (chance 0.25 / 0.25 / 0.33) | 0.685 / 0.665 / 0.729 | 0.992 / 0.989 / 0.962 | 0.662 / 0.753 / 0.749 | 0.970 / 0.980 / 0.919 |
| R3: swapped series, follows / keeps old answer | 0.728 / 0.100 | 0.980 / 0.010 | 0.723 / 0.096 | 0.953 / 0.019 |
| A1: attention on series tokens, trained vs untrained | 0.053 vs 0.177 | 0.066 vs 0.177 | **0.651 vs 0.118** | 0.167 vs 0.118 |
| A2: every series token masked / random half of the text masked | 0.278 / 0.680 | 0.279 / 0.975 | 0.268 / 0.708 | 0.274 / 0.916 |
| Accuracy lost when only the asked channels are masked | 0.106 | **0.364** | 0.099 | **0.373** |
| ... level / highest / change | 0.172 / 0.142 / 0.008 | 0.510 / 0.587 / 0.027 | 0.191 / 0.099 / 0.005 | 0.545 / 0.590 / 0.014 |
| Reads the asked channel (loss of at least 0.10) | yes | yes | **no** | yes |
| **Main verdict** (R1, R3, A1, A2) | fail (A1) | fail (A1) | pass | pass |
| Near shift (one range, as in training): follows / keeps | 0.400 / 0.553 | 1.000 / 0.000 | 0.416 / 0.523 | 0.984 / 0.014 |
| **Far shift** (two or three ranges, never in training): follows / keeps | 0.211 / 0.137 | **0.968** / 0.000 | 0.230 / 0.132 | **0.738** / 0.017 |
| Scale the asked channel by 0.25-4: follows / keeps | 0.316 / 0.652 | 0.948 / 0.049 | 0.345 / 0.624 | 0.897 / 0.098 |
| Lower the top channel of a "highest" question: follows / keeps | 0.303 / 0.576 | 0.649 / 0.275 | 0.415 / 0.517 | 0.511 / 0.469 |
| **Fix checks** (far shift ≥ 0.45, highest ≥ 0.45) | fail | **pass** | fail | **pass** |
| Training loss, last tenth of the steps (L10) | 0.412 | 0.026 | 0.285 | 0.039 |
| Fall of the loss over the last six tenths (L5 - L10) | 0.151 | 0.243 | 0.130 | 0.311 |
| Converged (L5 - L10 ≤ 0.02) | no | no | no | no |

The question-only control (R1) is the seed-0 one: 0.281. The masking read-outs and A2 come from the
attention pass (`attention_rows.jsonl`), whose unmasked accuracy differs from the pooled accuracy
by at most 0.003. The checks of every run, with its loss by tenth of the steps, are in
`checks.jsonl`.

How far the answer moves under a far shift of two ranges (890 questions; -1 is one range the wrong
way):

| Moves by | -1 | 0 | 1 | 2 (the full shift) | 3 |
|---|---:|---:|---:|---:|---:|
| Released, seed 0 | 0.013 | 0.166 | 0.563 | 0.243 | 0.015 |
| Bypass, seed 0 | 0.000 | 0.000 | 0.025 | **0.975** | 0.000 |
| Released, seed 1 | 0.009 | 0.171 | 0.537 | 0.266 | 0.017 |
| Bypass, seed 1 | 0.000 | 0.008 | 0.180 | **0.812** | 0.000 |

## Paired comparisons

Paired per question, B minus A, 95% bootstrap intervals, by `gpu_comparison`.

| A → B | Far shift followed | Accuracy lost when the asked channels are masked | Attention on the asked channel | Accuracy | Verdict of `gpu_comparison` |
|---|---|---|---|---|---|
| released s0 → bypass s0 | +0.756 [+0.731, +0.780] | +0.259 [+0.237, +0.280] | -0.0162 [-0.0178, -0.0147] | 0.694 → 0.980 | works |
| released s1 → bypass s1 | +0.508 [+0.478, +0.538] | +0.274 [+0.253, +0.295] | +0.0370 [+0.0317, +0.0421] | 0.719 → 0.955 | works |

Each arm and seed at 4 and at 8 epochs, paired the same way (A = 4 epochs). By the rule these carry
no verdict; the `verdict` field in the `budget_*.json` files is the tool's and does not apply:

| 4 → 8 epochs | Far shift followed | Accuracy lost when the asked channels are masked | Accuracy |
|---|---|---|---|
| released s0 | -0.057 [-0.076, -0.038] | +0.088 [+0.068, +0.107] | 0.488 → 0.694 |
| bypass s0 | +0.499 [+0.470, +0.528] | +0.076 [+0.057, +0.095] | 0.877 → 0.980 |
| released s1 | +0.067 [+0.044, +0.091] | -0.118 [-0.140, -0.095] | 0.751 → 0.719 |
| bypass s1 | +0.637 [+0.609, +0.665] | +0.331 [+0.311, +0.350] | 0.643 → 0.955 |

## Verdicts by the rules set before the runs (`long_runs`)

- **Seed 1 is left out.** `released_seed1_e8` neither reads the asked channel (0.0993, below 0.10)
  nor has converged (its loss fell by 0.130 over the last six tenths). By the rule a seed with
  such a run enters no verdict. Its pair still says "works", and its runs are reported above.
- **Fix 1 at 8 epochs, seeds 0 and 1: too few seeds.** Seed 0 says "works"; seed 1 is left out.
- **Too short.** Released seed 0 did not read the asked channel at 4 epochs (0.018) and reads it
  at 8 (0.106): **4 epochs were too short to show it.** Bypass seed 1 went from 0.042 to 0.373, but
  seed 1 is left out, so it gets no verdict.
- **Training loss as a sign of reading: too few runs on one side.** The rule needs at least two
  runs that read and two that do not, and only seed 0's two runs enter. Both of them read.
- **Not run:** DeepStack, mixed windows with seed 1, and seeds 2 and 3.

## What 8 epochs show

Each point below is a reading of the numbers, not a verdict.

1. **The bypass reads the asked channel with both seeds.** Masking it costs 0.364 and 0.373.
   Both bypass models follow a shift they never saw in training (0.968 and 0.738) and pass the fix
   checks. At 4 epochs only seed 0 did. On a two-range shift they move the full distance 97.5% and
   81.2% of the time.
2. **The released encoder stays near 0.7 with both seeds, and its reading of the asked channel is
   unstable.** Seed 1 read it at 4 epochs (0.217) and hardly at 8 (0.099; for "highest" the cost
   fell by 0.444). Seed 0 went the other way (0.018 → 0.106). Neither follows a far shift (0.211,
   0.230). Released seed 1 gives the series tokens most of its attention (0.651) and passes all
   four main rules, yet it relies on the asked channel least.
3. **No run has converged by the check, and the bypass runs least of all.** Their loss broke away
   late: by tenth of the steps, bypass seed 1 went 0.322, 0.200, 0.118, 0.076, 0.039 over the last
   five tenths. The released seed-0 loss jumped in the eighth tenth (0.476 → 0.644) and came back.
4. **Change questions hardly use the asked channel in any arm.** Masking it costs 0.027 or less.
   The gain of the bypass is in level and highest questions.

## Limits

- Two seeds, and by the rules set before the runs only seed 0 counts.
- No run passed the convergence check, so accuracy may still change with longer training.
- Released seed 0 reads by 0.006 over the threshold.
- One GPU type; all four arms ran on the same card.

## Files

- `llama_released_seed0_e8/`, `llama_bypass_seed0_e8/`, `llama_released_seed1_e8/`,
  `llama_bypass_seed1_e8/`. Each has:
  - `metrics.json`: all rules and read-outs;
  - `summary.json`;
  - `predictions.jsonl`: every test question under every condition;
  - `attention_rows.jsonl`;
  - `config.json`;
  - `train_log.csv`.
- `fix1_seed0_e8.json`, `fix1_seed1_e8.json`: released against bypass, same seed.
- `budget_released_seed0.json`, `budget_bypass_seed0.json`, `budget_released_seed1.json`,
  `budget_bypass_seed1.json`: 4 against 8 epochs, same arm and seed. The 4-epoch runs are in
  `../2026-12-09_computed_gpu/` (seed 0) and `../2026-12-09_replicate_mix/` (seed 1).
- `checks.jsonl`: whether each run reads the asked channel, its convergence check, and its loss
  by tenth of the steps.

Checkpoints are not in the repository.

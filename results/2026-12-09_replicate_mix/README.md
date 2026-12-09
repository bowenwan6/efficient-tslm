# Computed questions on Llama-3.2-1B: a second seed, and mixed windows

December 9, 2026, one H200. Code and rules: `main` at cdf9983 (committed 05:49 UTC; training started
05:51 UTC). Same questions, split, batch (8), 4 epochs (13,896 steps), final checkpoint and
evaluation as [`../2026-12-09_computed_gpu/`](../2026-12-09_computed_gpu/README.md), all 3,362 test
questions.

| Arm | Config | What differs from the seed-0 runs |
|---|---|---|
| `llama_released_seed1` | `sp_computed_qa.yaml`, `train.seed=1` | seed only |
| `llama_bypass_seed1` | `sp_computed_qa_bypass.yaml`, `train.seed=1` | seed only |
| `llama_mix` | `sp_computed_qa_bypass_mix.yaml` (seed 0) | bypass, and in half of the training samples every channel the question does not ask about comes from another training window (`data.mix_others_share=0.5`); the asked channels, the answer and all test samples are unchanged |

The saved configs differ from the seed-0 configs only in these keys. The seed sets the initial
weights of the encoder, projector and LoRA, and the order of the batches.

> **4 epochs were too short for these comparisons.** By the convergence check fixed later for the
> 8-epoch runs (the loss fell by at most 0.02 over the last six tenths of the steps), no run here had
> converged; the smallest fall is 0.031 (mixed windows). Trained for 8
> epochs under rules set before those runs ([`../2026-12-09_long_runs/`](../2026-12-09_long_runs/README.md)),
> the bypass reads the asked channel with both seeds (masking it costs 0.364 and 0.373) and passes
> the fix checks with both. With seed 1 the released encoder hardly reads it any more (0.099). The
> verdicts on this page are those of the 4-epoch runs.

## Five arms

Seed-0 columns are from the earlier page.

| | Released, seed 0 | Released, seed 1 | Bypass, seed 0 | Bypass, seed 1 | Bypass + mixed windows |
|---|---:|---:|---:|---:|---:|
| Accuracy, pooled (chance 0.279) | 0.488 | 0.751 | **0.877** | 0.643 | 0.432 |
| Level / highest / change (chance 0.25 / 0.25 / 0.33) | 0.632 / 0.244 / 0.544 | 0.725 / 0.730 / 0.797 | 0.870 / 0.909 / 0.856 | 0.729 / 0.517 / 0.661 | 0.469 / 0.262 / 0.538 |
| R3: swapped series, follows / keeps old answer | 0.524 / 0.177 | 0.757 / 0.088 | 0.880 / 0.040 | 0.672 / 0.124 | 0.470 / 0.198 |
| A1: attention on series tokens, trained vs untrained | 0.059 vs 0.177 | **0.541 vs 0.118** | 0.093 vs 0.177 | 0.109 vs 0.118 | 0.060 vs 0.177 |
| A1 without the first token / without each question's top token | -0.120 / -0.118 | +0.430 / +0.415 | -0.086 / -0.087 | -0.009 / -0.011 | -0.118 / -0.127 |
| Attention on the asked channel's tokens, trained vs untrained (uniform 0.057) | 0.084 vs 0.067 | 0.088 vs 0.075 | 0.096 vs 0.067 | 0.075 vs 0.075 | 0.092 vs 0.067 |
| A2: every series token masked / random half of the text masked | 0.280 / 0.488 | 0.280 / 0.732 | 0.283 / 0.830 | 0.279 / 0.628 | 0.272 / 0.430 |
| Accuracy lost when only the asked channels are masked | 0.018 | 0.217 | **0.288** | 0.042 | 0.024 |
| Accuracy with only the asked channels masked: level / highest / change | 0.579 / 0.239 / 0.550 | 0.572 / 0.182 / 0.788 | 0.507 / 0.396 / 0.835 | 0.661 / 0.478 / 0.655 | 0.424 / 0.259 / 0.517 |
| **Main verdict** (R1, R3, A1, A2) | fail (A1) | **pass** | fail (A1) | fail (A1) | fail (A1) |
| Near shift (one range, as in training): follows / keeps | 0.413 / 0.522 | 0.354 / 0.607 | 0.735 / 0.259 | 0.303 / 0.624 | 0.245 / 0.420 |
| **Far shift** (two or three ranges, never in training): follows / keeps | 0.268 / 0.136 | 0.162 / 0.243 | **0.468** / 0.001 | 0.101 / 0.386 | 0.212 / 0.374 |
| Scale the asked channel by 0.25-4: follows / keeps | 0.370 / 0.596 | 0.296 / 0.689 | 0.555 / 0.439 | 0.322 / 0.633 | 0.346 / 0.386 |
| Lower the top channel of a "highest" question: follows / keeps | 0.250 / 0.230 | 0.356 / 0.489 | 0.384 / 0.492 | 0.257 / 0.498 | 0.262 / 0.253 |
| **Fix checks** (far shift ≥ 0.45, highest ≥ 0.45) | fail | fail | pass | fail | fail |
| Training loss, last 10% of steps (the 10% before) | 0.507 (0.513) | 0.351 (0.367) | 0.180 (0.231) | 0.475 (0.496) | 0.607 (0.616) |

The question-only control (R1) is the seed-0 one: 0.281.

How far the answer moves under a far shift of two ranges (890 questions; -1 is one range the wrong
way):

| Moves by | -1 | 0 | 1 | 2 (the full shift) | 3 |
|---|---:|---:|---:|---:|---:|
| Released, seed 0 | 0.009 | 0.164 | 0.511 | 0.297 | 0.019 |
| Released, seed 1 | 0.024 | 0.260 | 0.511 | 0.185 | 0.020 |
| Bypass, seed 0 | 0.000 | 0.001 | 0.458 | 0.537 | 0.003 |
| Bypass, seed 1 | 0.072 | 0.374 | 0.430 | 0.116 | 0.008 |
| Bypass + mixed windows | 0.257 | 0.310 | 0.157 | 0.225 | 0.051 |

## Paired comparisons

Paired per question, B minus A, 95% bootstrap intervals, by `gpu_comparison`. Attention on the
asked channel is given to four places because it is small.

| A → B | Far shift followed | Accuracy lost when the asked channels are masked | Attention on the asked channel | Accuracy | Verdict |
|---|---|---|---|---|---|
| released s1 → bypass s1 (the replicate) | -0.062 [-0.084, -0.040] | -0.175 [-0.194, -0.157] | -0.0125 [-0.0166, -0.0085] | 0.751 → 0.643 | does not work |
| released s0 → bypass s1 | -0.167 [-0.193, -0.141] | +0.024 [+0.008, +0.041] | -0.0085 [-0.0102, -0.0068] | 0.488 → 0.643 | does not work |
| released s0 → released s1 (spread) | -0.106 [-0.129, -0.082] | +0.199 [+0.179, +0.219] | +0.0040 [+0.0009, +0.0073] | 0.488 → 0.751 | no verdict |
| bypass s0 → bypass s1 (spread) | -0.368 [-0.399, -0.337] | -0.246 [-0.266, -0.227] | -0.0211 [-0.0231, -0.0191] | 0.877 → 0.643 | no verdict |
| bypass s0 → mixed windows | -0.256 [-0.292, -0.221] | -0.264 [-0.284, -0.244] | -0.0041 [-0.0077, -0.0005] | 0.877 → 0.432 | does not work |
| bypass s1 → mixed windows | +0.112 [+0.084, +0.139] | -0.018 [-0.033, -0.003] | +0.0170 [+0.0140, +0.0200] | 0.643 → 0.432 | unclear |

For seed 0, bypass against released gave far shift +0.200 [+0.172, +0.230] and asked-channel mask
cost +0.270 [+0.250, +0.291]: **works**.

## Verdicts by the rules set before training (`mix_runs`)

- **Replicate: not replicated.** With A = released_seed1 and B = bypass_seed1 the rule says "does
  not work".
- **Mixed windows: depends on the reference seed.** "Does not work" against the bypass with seed 0,
  "unclear" against the bypass with seed 1.
- The prediction for mixed windows (masking the asked channels costs more, the far shift is
  followed more often) did not hold for seed 0: masking costs 0.024 against 0.288.

## What the second seed shows

1. **The seeds swap roles.** With seed 1 the released arm reads the asked channel (masking it
   costs 0.217) and the bypass arm hardly does (0.042). With seed 0 it was the other way round
   (0.018 and 0.288).
2. **The released seed-1 model is the first 1B model on these questions to pass all four main
   rules.** At the answer position it gives the series tokens 0.541 of its attention, against
   0.118 before training (+0.424 [+0.418, +0.431]). The gain stays without the first token or each
   question's top token. Most of what it reads is used for "highest". In the same evaluation pass,
   masking the four asked channels takes that type from 0.726 to 0.182, below chance. Level falls
   from 0.724 to 0.572, and change hardly moves (0.797 to 0.788). In no arm does masking the asked
   channel cost a change question more than 0.03.
3. **Neither seed-1 model follows a shift it never saw in training.** Far shift followed: 0.162 and
   0.101. On a two-range shift the released seed-1 model moves one range 51% of the time and two
   ranges 19%. The bypass seed-1 model does not move at all 37% of the time.
4. **The spread between two seeds of one arm is as large as the bypass effect at seed 0.** For the
   bypass the seeds differ by -0.368 in far shift followed and -0.246 in mask cost. The seed-0 fix-1
   effect was +0.200 and +0.270.
5. **Mixed windows, seed 0, neither reads nor fits as well.** Its mask cost is 0.024. Its training
   loss ends highest of all five arms (0.607). On a two-range shift it moves the wrong way 26% of
   the time.

With one seed per arm, the seed-0 gain cannot be credited to the bypass. Whether a run learns to
read the asked channel depends on the seed in both arms.

At 8 epochs both bypass runs read the asked channel
([`../2026-12-09_long_runs/`](../2026-12-09_long_runs/README.md)), so at that budget the bypass
no longer depends on the seed in this way.

## After these runs

Both arms of seeds 0 and 1 were trained again for 8 epochs, with rules fixed before those runs
(`long_runs`): [`../2026-12-09_long_runs/`](../2026-12-09_long_runs/README.md). A run reads the
asked channel if masking it costs at least 0.10. The mixed-windows arm with seed 1 and further
seeds were planned there but not run.

## Files

- `llama_released_seed1/`, `llama_bypass_seed1/`, `llama_mix/`. Each has:
  - `metrics.json`: all rules and read-outs;
  - `summary.json`;
  - `predictions.jsonl`: every test question under every condition;
  - `attention_rows.jsonl`;
  - `config.json`;
  - `train_log.csv`.
- `replicate_released1_bypass1.json`, `replicate_released0_bypass1.json`: the replicate.
- `spread_released0_released1.json`, `spread_bypass0_bypass1.json`: seed 1 minus seed 0 within an
  arm.
- `mix_vs_bypass0.json`, `mix_vs_bypass1.json`: mixed windows against each bypass seed.

Checkpoints are not in the repository.

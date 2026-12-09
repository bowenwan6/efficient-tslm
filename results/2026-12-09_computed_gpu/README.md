# Computed questions on Llama-3.2-1B: level bypass and operating-condition residual

December 9, 2026, one H200. Code: `main` after #13 (the GPU runs used the same files). Questions:
`computed_v3.json`, split by engine block: test windows come from other engines than the training
windows (73 blocks, 14 for test; 27,796 training and 3,362 test questions;
[`questions_v3_report.json`](questions_v3_report.json)).

Rules, committed before any of these runs were trained (`configs/eval/computed_rules.yaml`):
`main` and `fix` for each arm, `gpu_runs` and `gpu_comparison` for the 1B arms (538cffb),
`residual_experiment` for the stand-in pair (90842ee). One departure: `gpu_runs` says the 1B
residual arm runs only if the stand-in comparison does not end in "does not work". It did end so,
and the arm was run anyway on request (the GPU was free); its result is reported below and does
not change the stand-in verdict.

| Arm | Config | What differs |
|---|---|---|
| `llama_question_only` | `sp_computed_qa.yaml`, `data.use_signal=false` | no series (rule R1) |
| `llama_released` | `sp_computed_qa.yaml` | encoder and projector as released |
| `llama_bypass` | `sp_computed_qa_bypass.yaml` | + level bypass (fix 1) |
| `llama_residual` | `sp_computed_qa_residual.yaml` | + level bypass + operating-condition residual (fix 2) |

All 1B arms: LoRA, seed 0, batch 8, 4 epochs (13,896 steps), final checkpoint, all 3,362 test
questions. The arms start from identical weights and see the same batches in the same order (the
bypass starts at zero).

## Fix 1: level bypass

| | Released | Bypass |
|---|---:|---:|
| Accuracy, pooled (chance 0.279) | 0.488 | **0.877** |
| Level / highest / change (chance 0.25 / 0.25 / 0.33) | 0.632 / 0.244 / 0.544 | 0.870 / 0.909 / 0.856 |
| R1: question-only model | 0.281 | (same control) |
| R3: swapped series, follows / keeps old answer | 0.524 / 0.177 | 0.880 / 0.040 |
| A1: attention on series tokens, trained vs untrained | 0.059 vs 0.177 | 0.093 vs 0.177 |
| A1 without the first token / without each question's top token | -0.120 / -0.118 | -0.086 / -0.087 |
| Attention on the asked channel's tokens, trained vs untrained (uniform 0.057) | 0.084 vs 0.067 | 0.096 vs 0.067 |
| A2: every series token masked / random half of the text masked | 0.280 / 0.488 | 0.283 / 0.830 |
| Only the asked channel's series masked | 0.469 | 0.588 |
| **Main verdict** (R1, R3, A1, A2) | fail (A1) | fail (A1) |
| Near shift (one range, as in training): follows / keeps | 0.413 / 0.522 | 0.735 / 0.259 |
| **Far shift** (two or three ranges, never in training): follows / keeps | 0.268 / 0.136 | **0.468** / 0.001 |
| Scale the asked channel by 0.25-4 (never in training): follows / keeps | 0.370 / 0.596 | 0.555 / 0.439 |
| Lower the top channel of a "highest" question (never in training): follows / keeps | 0.250 / 0.230 | 0.384 / 0.492 |
| **Fix checks** (far shift ≥ 0.45, highest ≥ 0.45) | fail | pass |

Paired per question, bypass minus released (`llama_fix1_comparison.json`), 95% bootstrap intervals:

| | Difference | Interval |
|---|---:|---|
| Far shift followed | +0.200 | [+0.172, +0.230] |
| Far shift followed, channels 5-33 only | +0.251 | [+0.213, +0.287] |
| Accuracy lost when only the asked channel is masked | +0.270 | [+0.250, +0.291] |
| ... level / highest / change | +0.310 / +0.509 / +0.028 | |
| Attention on the asked channel | +0.013 | [+0.011, +0.015] |

**Verdict by `gpu_comparison`: works.** At 4 epochs a second seed did not replicate this
([`../2026-12-09_replicate_mix/`](../2026-12-09_replicate_mix/README.md)). At 8 epochs the bypass
reads the asked channel with both seeds and the comparison says "works" with both. By the rules
set before those runs, only seed 0 counts
([`../2026-12-09_long_runs/`](../2026-12-09_long_runs/README.md)).

Where the far shift goes wrong. The bypass model moves its answer toward the new range in every
case but one, and stops one range short in 53% of them:

| Shift | Arm | Moved 0 | 1 | 2 | 3 ranges |
|---|---|---:|---:|---:|---:|
| 2 ranges (890 questions) | released | 0.164 | 0.511 | **0.297** | 0.019 |
| | bypass | 0.001 | 0.458 | **0.537** | 0.003 |
| 3 ranges (312 questions) | released | 0.058 | 0.240 | 0.516 | **0.186** |
| | bypass | 0 | 0.006 | 0.721 | **0.272** |

(0.7% of the released arm's answers move the wrong way; not shown.)

Masking the series in four groups of decoder layers (accuracy, unmasked 0.877 with the bypass):

| Layers | Released: masked only here / visible only here | Bypass: masked only here / visible only here |
|---|---:|---:|
| 0-3 | 0.488 / 0.283 | 0.831 / 0.411 |
| 4-7 | 0.490 / 0.300 | 0.692 / 0.523 |
| 8-11 | 0.310 / 0.486 | 0.597 / 0.547 |
| 12-15 | 0.493 / 0.276 | 0.869 / 0.293 |

What this shows and what it does not:

- With the bypass the 1B model answers all three question types from the series, follows a swapped
  series almost always, and loses a third of its accuracy when only the asked channel is hidden.
  Without it, "highest of four" stays at chance and a far shift is mostly ignored.
- A1 fails in both arms: training lowers the share of attention on series tokens. The share on the
  asked channel goes up. A1 asks for more attention on the series as a whole, which these models
  do not need once the level arrives through the bypass.
- The far-shift and "lower the top channel" results show the model has partly learned the moves
  the shifted training questions taught (one range up or down; a raised channel wins), not a full
  comparison of values.
- The bypass run's training loss was still falling at the end (mean of the last 10% of steps 0.180,
  the 10% before 0.231; `gpu_runs` counts a run as converged below a gap of 0.01). Released: 0.507
  vs 0.513. One seed per arm.

## Fix 2: operating-condition residual

A small MLP, fit on training windows only, predicts every channel from the four condition channels
(1-4: altitude, Mach number, throttle angle and inlet temperature, judged from correlations; the
dataset does not name its channels). On test engines it explains the window means of channels 5-28
and 32 with R² 0.98-1.0 ([`condition_model_report.json`](condition_model_report.json)). With
`condition_residual`, each token also carries the mean and std of its patch's residual (measured
minus predicted), so the part of a channel that the flight condition explains is separated from the
part only that channel has.

Prior work: the usual N-CMAPSS preprocessing fits such a map from the flight condition to the
sensors on healthy data and uses the residual as the input. We found no time-series language model
that gives the residual alongside the raw tokens. EngineMT-QA has no health or cycle labels, so our
fit uses all training windows.

**CPU stand-in** (4-layer Llama from random weights; run on this GPU, same numbers as on the CPU for
the first 100 steps; 6,000 steps, best validation checkpoint). A = bypass, B = bypass + residual:

| | A | B |
|---|---:|---:|
| Level / highest / change | 0.414 / 0.244 / 0.560 | 0.453 / 0.245 / 0.544 |
| Swap: follows / keeps | 0.427 / 0.210 | 0.423 / 0.204 |
| Far shift: follows / keeps | 0.265 / 0.339 | 0.199 / 0.407 |
| Main verdict | fail (R3, A1) | fail (R3, A1) |

B minus A: far shift followed -0.067 [-0.093, -0.040] (channels 5-33: -0.085 [-0.115, -0.055]);
accuracy lost when the asked channel is masked +0.011 [-0.000, +0.022]; attention on the asked
channel +0.002 [-0.002, +0.006]. **Verdict by `residual_experiment`: does not work**
(`standin_fix2_comparison.json`).

**Llama-3.2-1B** (`llama_bypass` against `llama_residual`; same questions, seed and steps):

| | Bypass | Bypass + residual |
|---|---:|---:|
| Accuracy, pooled (chance 0.279) | 0.877 | **0.931** |
| Level / highest / change | 0.870 / 0.909 / 0.856 | 0.958 / 0.943 / 0.894 |
| Swap: follows / keeps | 0.880 / 0.040 | 0.931 / 0.026 |
| Near shift: follows / keeps | 0.735 / 0.259 | 0.986 / 0.012 |
| Far shift: follows / keeps | 0.468 / 0.001 | **0.726** / 0.003 |
| Scale: follows / keeps | 0.555 / 0.439 | 0.920 / 0.077 |
| Lower the top channel: follows / keeps | 0.384 / 0.492 | 0.495 / 0.402 |
| Only the asked channels' series masked (for "highest", the four it names): pooled | 0.588 | 0.658 |
| ... level / highest / change | 0.507 / **0.396** / 0.834 | 0.459 / **0.629** / 0.886 |
| A1: series attention, trained minus untrained | -0.084 | -0.092 |
| A2 | pass | pass |
| Main verdict / fix checks | fail (A1) / pass | fail (A1) / pass |

Residual minus bypass (`llama_fix2_comparison.json`): far shift followed +0.257 [+0.226, +0.290]
(channels 5-33: +0.200 [+0.161, +0.239]); accuracy lost when the asked channels are masked -0.014
[-0.032, +0.004] (level +0.134 [+0.098, +0.170], highest -0.195 [-0.233, -0.158], change -0.013
[-0.027, +0.002]); attention on the asked channels -0.009 [-0.011, -0.007]. **Verdict by
`gpu_comparison`: unclear.** The far-shift gain and the accuracy check pass, neither reliance
read-out does, so neither "works" nor "does not work" holds. (The run on the GPU printed a generic
reason; `compare` now names the checks that did not pass. Recomputed from the saved predictions,
the file is identical apart from that line.)

How far the answer moves on a far shift:

| Shift | Arm | Moved 0 | 1 | 2 | 3 ranges |
|---|---|---:|---:|---:|---:|
| 2 ranges (890 questions) | bypass | 0.001 | 0.458 | **0.537** | 0.003 |
| | bypass + residual | 0.003 | 0.181 | **0.807** | 0.009 |
| 3 ranges (312 questions) | bypass | 0 | 0.006 | 0.721 | **0.272** |
| | bypass + residual | 0 | 0.083 | 0.420 | **0.497** |

(One residual answer to a 2-range question is not a letter; that row is of the other 889.)

What this shows and what it does not:

- The stand-in and the 1B model disagree. The stand-in reaches 0.41-0.45 on level questions, the 1B
  arms 0.87-0.96.
- On the 1B model the residual moves the answer the full distance far more often (2 ranges 0.807
  against 0.537, 3 ranges 0.497 against 0.272), never the wrong way, and follows a scaled channel
  (never in training) 0.920 against 0.555. So the gain is not only the one-range move the shifted
  training questions taught.
- It does not make the model rely more on the asked channels. With the four channels of a
  "highest" question hidden, the residual arm still answers 0.629 of them (bypass 0.396): it infers
  the highest channel from the other channels more than before, which is the cross-channel route
  the residual was meant to close. On level questions it relies on the asked channel more (0.459
  against 0.507 with it hidden). Attention on the asked channels falls slightly.
- A shift shows directly in the residual: channels 5-28 and 32 follow the flight condition closely
  (R² 0.98-1.0, above), so a moved channel stands out, and about half of the level and highest
  training questions were shifted (3,962 of 8,540 and 4,624 of 9,086). Part of the gain under
  perturbation may come from the size of the residual rather than the channel's level; these tests
  cannot separate the two. Accuracy on unperturbed questions also rises (0.877 to 0.931).
- The residual run's loss was still falling at the end (last 10% of steps 0.103, the 10% before
  0.132). One seed per arm.

## Files

`llama_*/`: `metrics.json` (summary, verdicts, attention checks), `predictions.jsonl` (one row per
question and condition), `attention_rows.jsonl` (per question: attention on the asked channel,
correct with and without its series), `train_log.csv`, `config.json`. `standin_*/`: the same for
the stand-in (`train_log.jsonl`, `run.json`). `*_comparison.json`: paired comparisons
(`python scripts/analysis/standin_computed.py compare --out A --against B --section ...`).
`placement.json`: where the bypass can enter the encoder (README, "How the computed-question runs
differ from released OpenTSLM").

GPU time: the three fix-1 trainings ran side by side with the stand-in pair (five processes take
turns on one GPU): 1 h 48 min, the question-only arm done after 25 min. Alone, a signal arm trains
at 53-55 samples/s (about 34 min). Evaluation of the two fix-1 signal arms: 47 min, side by side with
the residual training. Residual arm: training 42 min (its first 19 min beside those evaluations),
evaluation 16.5 min alone.

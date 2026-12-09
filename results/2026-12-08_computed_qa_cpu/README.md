# Computed questions on a CPU stand-in, 2026-12-08

Does the model answer from the time-series tokens, and from the channel that is asked about?
Everything here ran on a laptop CPU with a **stand-in**: the repository's encoder, projector,
prompt layout, loss and evaluation, with a 4-layer Llama (hidden 256, 5.6M parameters) trained
from random weights and a word-level tokenizer. It is not Llama-3.2-1B. It shows what can be
learned through this pipeline and whether the checks work, not how the 1B model will train.

The rules (`rules.yaml`, the copy of `configs/eval/computed_rules.yaml` at commit `46f250c`) were
committed before the two models below were trained.

## Limits to keep in mind

- **The test windows are a random draw of single windows.** The clean split assigns single
  windows to either side at random, and rows of EngineMT-QA continue one another in time, so a
  test window usually has a neighbour from the same flight in training. The next runs use a
  split by engine.
- **Neither model had converged.** "After" ran into the 3.75 h limit at 8,041 steps with the loss
  still falling. "Before" was stopped by hand at 5,950 steps; its evaluated checkpoint is from
  step 5,500. The two columns do not have the same number of steps.
- One seed each.

## 1. Old labels do not carry over to unseen stretches of the recording (`first_run/label_holdout.json`)

Gradient-boosted trees on per-channel mean and std, 5 folds, random folds against contiguous
folds (sorted by window id):

| Label | Majority | Random folds | Contiguous folds |
|---|---:|---:|---:|
| Stage 2 faulty components | 0.291 | 0.968 | 0.240 |
| Stage 2 health of HPC / HPT / LPC / LPT / fan | 0.713 / 0.607 / 0.709 / 0.687 / 0.740 | 0.855 / 0.827 / 0.846 / 0.860 / 0.882 | 0.531 / 0.547 / 0.469 / 0.627 / 0.737 |
| Stage 2 health state | 0.503 | 0.615 | 0.598 |
| Stage 3 condition | 0.432 | 1.000 | 0.309 |
| Stage 3 failure probability | 0.316 | 1.000 | 0.218 |

These labels are predictable from where in the recording a window lies, not from what a new
window looks like, so they cannot show whether a model reads the series. Hence the computed
questions: level range of one channel, highest of four channels, change within the window.

## 2. Diagnosis without training (`diagnosis.json`)

| Question | Finding |
|---|---|
| Is the level normalised away? | No per-window normalisation anywhere. A constant added to one channel changes that channel's tokens by 27-62% and no other channel's (0.0). But the scale is lost: the patch embedding has no bias and is followed by a LayerNorm, so with `pos_init_std: 0.02` multiplying a channel by 0.5 or 2 changes its tokens by 3-4.5%. Linear read-out of the channel mean from its tokens: R² 0.857 (with the released position embedding, std 1.0: 0.9997, but that setting makes the encoder collapse). |
| One channel per token? | Yes. |
| Can channels be told apart? | Only by the text label before each channel ("Channel 12:"). Two channels given the same series get identical tokens. |
| Can the answer be guessed without the asked channel? | Yes. From the other channels' window means alone the level range of 7 of the 10 asked channels is guessed 81-96% of the time (chance 25%). |

## 3. Two changes

1. **Level bypass** (`model.level_bypass`): each patch's mean and standard deviation, through a
   linear layer, added to the projected token. Why: the scale finding above. Effect before
   training: a channel times 2 changes its tokens by 48% instead of 3%; mean read-out R² 1.0.
2. **Shifted training questions** (`make_computed_questions.py --shift-share 0.5`): half of the
   "level" and "highest" training questions get a constant added to one channel and the answer
   recomputed. Why: the guessing finding above. A level shift only ever moves the channel into a
   neighbouring range, so the far shift used in testing is never seen in training.
   `questions_v2_report.json`: question-only classifier 0.26 / 0.24 / 0.35 (chance 0.25 / 0.25 /
   0.33); guessing the level range from the other channels falls from 0.91 to 0.29 on shifted
   questions.

The channel labels were left as they are.

## 4. Before and after, same evaluation (`before_fix/`, `after_fix/`)

"Before": original questions, no bypass. "After": both changes. Three question types pooled
unless a type is named. Chance pooled: 0.278.

| | Before (step 5,500) | After (step 8,041) | Rule |
|---|---:|---:|---|
| **R1** question-only model, accuracy | 0.271 | 0.274 | within 0.05 of chance: pass / pass |
| **R3** swapped series: new answer / original answer | 0.543 / 0.179 | 0.456 / 0.217 | ≥ 0.45 / ≤ 0.30: pass / pass |
| **A1** series attention share, trained minus initial [95% interval] | −0.079 [−0.082, −0.075] | +0.106 [+0.105, +0.108] | lower end > 0: **fail** / pass |
| A1 without the first token | −0.079 | +0.105 | |
| A1 without each question's top series token | −0.145 | +0.016 [+0.014, +0.018] | |
| **A2** accuracy, unmasked → series masked in all layers | 0.507 → 0.275 | 0.478 → 0.271 | to chance: pass / pass |
| A2 control (random text tokens masked), accuracy lost | 0.007 | 0.012 | ≤ half of the series loss: pass / pass |
| **Main verdict** (R1, R3, A1, A2) | **fail** (A1) | **pass** | |
| Far shift, level questions: follows the new answer | 0.120 | 0.183 | ≥ 0.45: **fail / fail** |
| "Highest of four", accuracy | 0.319 | 0.291 | ≥ 0.45: **fail / fail** |
| Accuracy: level / highest / change | 0.658 / 0.319 / 0.528 | 0.518 / 0.291 / 0.617 | chance 0.25 / 0.25 / 0.33 |

Other read-outs:

| | Before | After |
|---|---:|---:|
| Far shift: answer moves in the direction of the shift / stays / moves the other way | 0.431 / 0.486 / 0.083 | 0.615 / 0.327 / 0.058 |
| Far shift: answer lands between the old and the new range | 0.294 | 0.412 |
| Near shift (neighbouring range): new answer / original answer | 0.261 / 0.612 | 0.329 / 0.423 |
| Scaling the channel: new answer / original answer | 0.275 / 0.629 | 0.382 / 0.390 |
| Only the asked channels' series tokens masked: level | 0.658 → 0.562 | 0.518 → 0.433 |
| ... highest | 0.319 → 0.257 | 0.291 → 0.217 |
| ... change | 0.528 → 0.535 | 0.617 → 0.606 |
| Share of the series attention on the asked channels (even spread: 0.059) | 0.145 | 0.135 |
| Same window, two different questions: distance between the attention distributions (0 same, 1 disjoint; untrained 0.008) | 0.897 | 0.932 |
| Series masked in one layer only, layers 0 / 1 / 2 / 3 | 0.405 / 0.410 / 0.488 / 0.484 | 0.474 / 0.455 / 0.457 / 0.394 |

What this says:

- Both models need the series (A2, R3), and their attention follows the question (the same
  window with another question gives a different attention pattern), so it is not a fixed sink.
- Neither reads the level of the asked channel. After the fix, a far shift moves the answer in
  the right direction 61.5% of the time and in the wrong direction 5.8%, but 41% of the answers
  stop between the old and the new range: the model takes the range the other channels suggest
  and moves it one step, which is all the neighbouring-range training shifts ask for.
- "Change" is not answered from the asked channel at all: masking its tokens changes nothing.
- A1 is biased on this stand-in. Random weights spread attention evenly, so the initial share is
  the series tokens' part of the prompt (0.62). "Before" reads the series in layers 0-1 through
  other positions and ends below 0.62 at the answer position while still depending on the series.
  Most of the gain "after" sits on one series token per question (+0.016 without it).

## Files

`rules.yaml`, `diagnosis.json`, `questions_v1_report.json` (original questions),
`questions_v2_report.json` (with shifts); per run `metrics.json`, `run.json`, `train_log.jsonl`,
`predictions.jsonl`. `before_question_only/` is the question-only model of the first run (not
repeated). `first_run/` is the first CPU run of the morning (3,637 steps, older rules in
`first_run/rules.txt`): level 0.637, highest 0.243, change 0.612; swap follows 0.491; near shift
follows 0.233.

Reproduce: `scripts/make_computed_questions.py` (add `--shift-share 0.5` for the second file),
`scripts/analysis/computed_diagnose.py`, `scripts/analysis/standin_computed.py train|evaluate`.

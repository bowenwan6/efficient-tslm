<div align="center">

# Two Tales of One Model

### Modality fusion and training efficiency in a time-series language model

**A model that reads its sensor channels · 125.7 → 4.0 GiB of training memory · batch 8 on a 24 GB RTX 3090**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
[![Python 3.10+](assets/badges/python.svg)](pyproject.toml)
[![PyTorch 2.9](assets/badges/pytorch.svg)](https://pytorch.org)
[![Transformers 4.57](assets/badges/transformers.svg)](https://github.com/huggingface/transformers)
[![SGLang for serving](assets/badges/sglang.svg)](https://github.com/sgl-project/sglang)
[![W&B dashboards](assets/badges/wandb.svg)](#experiment-tracking)
![Status: complete](assets/badges/status.svg)

HPML (COMS E6998-006) · Columbia University · Fall 2026 · Team 11<br>
Mentored project Dhaval_7 · Dr. Dhaval Patel, IBM Research ([AssetOpsBench](https://github.com/IBM/AssetOpsBench))

[Overview](#overview) · [Model](#the-model) · [**Part 1: reading the series**](#part-1-make-the-model-read-the-series) · [**Part 2: a 24 GB GPU**](#part-2-fine-tune-on-a-24-gb-gpu) · [**Part 3: the final model**](#part-3-test-for-harm-and-train-the-final-model) · [Limitations](#limitations) · [Dashboards](#experiment-tracking) · [Reproduce](#reproduce) · [Team](#team) · [AI use](#ai-use-disclosure)

</div>

---

## Overview

Machines such as aircraft engines carry many sensors, and the people who maintain them ask
questions in plain language [3]: which sensor is abnormal, is its level rising or falling? A
**time-series language model (TSLM)** turns each signal into tokens that a language model reads
together with the question. Machines and sites differ, so an operator may need to fine-tune such a
model on its own data, on the GPU it has.

We fine-tune **OpenTSLM-SoftPrompt** [1] with **Llama-3.2-1B** and LoRA [4] on **EngineMT-QA** [2],
turbofan-engine data with 33 sensor channels × 600 time steps per window. The project works in
three steps:

| | Question | Answer |
|---|---|---|
| **[1. Repair](#part-1-make-the-model-read-the-series)** | Does the fine-tuned model read the sensor series? | **No.** It answered from the mean and standard deviation written in the prompt, and its encoder gave the same tokens for every input. We remove that text, start the position embedding smaller and add a **level bypass**. The bypass alone takes accuracy from 0.694 to **0.980**, and hiding the asked channel then costs 0.364 of accuracy instead of 0.106. |
| **[2. Optimize](#part-2-fine-tune-on-a-24-gb-gpu)** | Can the repaired model be fine-tuned on a 24 GB GPU? | **Yes.** Six standard techniques take one engine window from **125.7 to 4.0 GiB** on an H200. Added one at a time on short questions, they bring batch 8 down to **3.4 GiB** on an RTX 3090, where the unoptimized model runs out of memory. |
| **[3. Test for harm](#part-3-test-for-harm-and-train-the-final-model)** | Do the optimizations cost accuracy? | One-epoch tests cannot tell: accuracy varies between seeds by more than our 3-point margin. Trained for 15 epochs, the model with all six reaches **98.25%** on the official test. Channel block-sparse attention is dropped. |

Part 1 was our mentor's question and is the part with the most new findings. It also had to come
first: as long as the model answered from the prompt text, its accuracy could not show whether an
optimization had done harm.

## Results at a glance

<table>
  <tr>
    <td align="center" width="20%"><h3>0.694 → 0.980</h3>accuracy with the level bypass<br><sub>computed questions from unseen engines, 8 epochs, seed 0; chance 0.279</sub></td>
    <td align="center" width="20%"><h3>98.25%</h3>final model on the official test<br><sub>all six optimizations, epoch 14 of 15 on one 24 GB A10G; 3,362 questions; 98.19% with LoRA merged</sub></td>
    <td align="center" width="20%"><h3>125.7 → 4.0 GiB</h3>training memory for one engine window<br><sub>5,666 tokens, batch 1, H200; step time 654 → 203 ms</sub></td>
    <td align="center" width="20%"><h3>OOM → 3.4 GiB</h3>batch 8 on a 24 GB RTX 3090<br><sub>~570-token computed questions; the unoptimized model runs out of memory</sub></td>
    <td align="center" width="20%"><h3>OOM → 10.3 GiB</h3>a whole 10-cycle engine history<br><sub>50,217 tokens; the released code runs out of memory on a 141 GB H200</sub></td>
  </tr>
</table>

## The model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/architecture_dark.png">
  <img src="assets/diagrams/architecture_light.png" alt="The model and where each change acts. Series row: sensor window (33 channels by 600 steps), normalize (z-score each channel; off when repaired), encoder (p samples to 1 token; position embedding std 0.02 in orange, encoder checkpointing in blue), projector (128 to 2048 dimensions), and the level bypass in orange: each patch's mean and std through one linear layer, added after the projector. Text row: prompt text (repaired: no mean or std in the text), text tokens, soft prompt with text and series tokens, Llama-3.2-1B with LoRA r16 (SDPA and gradient checkpointing, bf16 LoRA compute and tiled MLP in blue; the optional channel mask dashed), and the output layer with answer-only logits." width="100%">
</picture>

OpenTSLM-SoftPrompt turns every sensor channel into a few "soft" tokens that the language model
reads between ordinary text tokens. The encoder cuts each channel into patches of *p* samples
(*p* = 60 in the accuracy runs, 4 in the long-input memory runs), embeds each patch, adds a
learned position embedding and runs six small Transformer layers; a projector maps every patch to
Llama's 2,048 dimensions. In the prompt each channel's text line is followed by its series tokens,
then come the question and the answer. **Llama-3.2-1B** (16 layers) reads the sequence with LoRA
adapters (rank 16, alpha 32); the encoder, the projector and the adapters are trained on the
answer tokens.

Our model class, `EfficientSoftPrompt` in
[`src/efficient_tslm/models/softprompt.py`](src/efficient_tslm/models/softprompt.py), subclasses
OpenTSLM's `OpenTSLMSP`. Every change is a switch in the config; with all switches off it runs the
released code.

| Part | Change | Config |
|---|---|---|
| 1 | No mean/std text in the prompt; values as stored, no z-score | `data.stats_text: false`, `data.normalize: none` |
| 1 | Position embedding initialized at std 0.02 instead of 1.0 | `model.pos_init_std: 0.02` |
| 1 | Level bypass: each patch's mean and std through one zero-initialized linear layer | `model.level_bypass: true` |
| 2 | SDPA attention | `model.attn: sdpa` |
| 2 | Logits for the answer tokens only | `model.loss: answer_only` |
| 2 | Gradient checkpointing of the language model | `model.gradient_checkpointing: true` |
| 2 | bf16 LoRA compute | `model.bf16_compute: true` |
| 2 | Encoder checkpointing | `model.encoder_checkpointing: true` |
| 2 | Tiled MLP | `model.tiled_mlp_chunk: 128` |
| 2 | Channel block-sparse attention (tested, not adopted) | `model.attn: flex_channel` |

---

## Part 1. Make the model read the series

### What was wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/ibm_dark.png">
  <img src="assets/diagrams/ibm_light.png" alt="Left, the released recipe: the z-score sends each channel's mean and standard deviation into the text, the encoder with position embedding std 1 gives the same tokens for every window after training, and Llama-3.2-1B answers from the text. Right, our runs: values as stored, an encoder with position embedding std 0.02, and two changes added to every series token after the projector: fix 1, the patch mean and std through a linear layer that starts at zero; fix 2, also the mean and std of the patch's residual against a model of the flight condition." width="100%">
</picture>

- **The answers came from the statistics text.** OpenTSLM z-scores each channel and writes its mean
  and standard deviation into the prompt. Replacing only the series with another record's left
  99.2% of the perception answers unchanged; replacing the series and its text cost 22 points. A
  classifier on the 66 numbers in the prompt gets 84–97% on six of the seven perception question
  types.
- **The encoder collapsed.** After fine-tuning, the encoder and projector emitted the same vector
  for every input (token change 0.0003). The position embedding starts at standard deviation 1.0
  against patch content of about 0.57, so 77% of the variance at the encoder's input is position.
  Started at 0.02 instead, the encoder stays alive (token change 0.79 after a full run).
- **The benchmark could not show reading.** 66.7% of the released test pairs also appear in
  training, and the perception and reasoning labels can be predicted from where in a recording a
  window lies. None of eleven models, OpenTSLM-Flamingo among them, read the series for
  EngineMT-QA perception.

### An evaluation that only the series can pass

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/data_dark.png">
  <img src="assets/diagrams/data_light.png" alt="From the released split (101,565 train and 42,477 test pairs, 66.7% of the test pairs also in training, 3,223 windows on both sides) to the clean split v1 (115,221 and 28,821 pairs, 0 shared windows), then computed questions (level, highest, change; 27,796 train and 3,362 test, test engines unseen, chance 0.279), and the checks: a question-only model at chance, masking the asked channel, and shifting a channel." width="100%">
</picture>

- **Clean split.** Windows linked by 10-cycle histories stay on one side, so no window is shared
  ([`data/splits/clean_v1.json`](data/splits/clean_v1.json)).
- **Computed questions.** Three question types whose answers are computed from one window, with
  test windows from engines not seen in training (official bank `computed_v3`: 27,796 training
  and 3,362 test questions, chance 27.9%). A question-only model stays at chance (0.281).
- **Rules before the runs.** Each GPU run is judged by pass/fail rules committed in
  [`configs/eval/computed_rules.yaml`](configs/eval/computed_rules.yaml) before it ran, with paired
  95% intervals.

| Metric | What it measures |
|---|---|
| **Own** | accuracy on the original questions |
| **Far** | among questions whose correct answer changes when the asked channel is moved two or three ranges away (further than anything in training): the share of answers that follow |
| **Swap** | the same when the series is replaced by another window's |
| **Near, Scale, Lower** | the same for a move to the neighbouring range, a rescaling, and lowering the highest channel |
| **Asked-channel mask cost** | accuracy lost when only the asked channel's series tokens are hidden; 0.10 or more means the model reads that channel |

### The repair, and what it does

Without the statistics text nothing tells the model how large a signal is: the bias-free patch
embedding and the LayerNorm keep a patch's shape and drop its scale. The **level bypass** adds each
patch's mean and standard deviation, standardized on training data, through one linear layer that
starts at zero ([`models/bypass.py`](src/efficient_tslm/models/bypass.py)). The chart compares the
same model trained with and without it for 8 epochs; the two runs of a pair share seed, data and
steps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-09_long_runs/figures/fix1_bypass_dark.png">
  <img src="results/2026-12-09_long_runs/figures/fix1_bypass_light.png" alt="Three panels comparing the same model trained for 8 epochs with and without the level bypass, seeds 0 and 1. Accuracy: 0.694 to 0.980 and 0.719 to 0.955 (chance 0.279). Share of answers that follow a shift never seen in training: 0.211 to 0.968 and 0.230 to 0.738 (pass line 0.45). Accuracy lost when only the asked channel is masked: 0.106 to 0.364 and 0.099 to 0.373 (0.10 or more means the model reads it)." width="100%">
</picture>

With the bypass (seed 0, H200):

- accuracy rises from 0.694 to **0.980**;
- when the asked channel is moved further than anything in training, the answer follows it
  **0.968** of the time instead of 0.211;
- masking only the asked channel costs **0.364** instead of 0.106: the model answers from the
  channel it is asked about.

By the rules only seed 0 counts: seed 1's run without the bypass neither reads the asked channel
nor has converged. A repeat on a Hygon server (8 epochs, official test) gives 97.26% Own, 93.01%
Far and 97.09% Swap ([results](results/2026-12-17_hygon_followup/README.md)). Details:
[record §6–§8](docs/README.md#6-ibm-does-the-model-read-the-series).

<details>
<summary><b>What did not work, or stayed unclear</b></summary>

- **Operating-condition residual (fix 2).** Each token also gets the mean and std of its patch's
  residual against a model of altitude, Mach number, throttle and inlet temperature. 0.931 at 4
  epochs and better at following far shifts, but no more reliance on the asked channel: "unclear"
  by the rules ([record §9](docs/README.md#9-ibm-operating-condition-residual-fix-2-and-other-attempts)).
- **4 epochs were too short.** At 4 epochs the arms of a pair swapped places between seeds; the
  comparisons above use 8 ([results](results/2026-12-09_replicate_mix/README.md)).
- **A rotation variant** of the bypass was not trained after its pre-check
  ([results](results/2026-12-09_rotation_precheck/README.md)), and **DeepStack** stayed code only.
- **Prompt-only fixes** (dropping or mismatching the statistics text in training) did not make the
  released model read the series ([record §6](docs/README.md#6-ibm-does-the-model-read-the-series)).

</details>

---

## Part 2. Fine-tune on a 24 GB GPU

OpenTSLM reports 93.3 GB of peak memory for SoftPrompt with a 1B Llama on two series of 10,000
points [1]; the released code with LoRA needs **125.7 GiB** for one engine window, and an RTX
3090 has 24 GB. Profiling shows three main costs: attention matrices that grow with the square of
the input length, logits for the whole 128,256-token vocabulary, and the stored activations of 16
layers. We remove them one at a time with standard techniques, then add three smaller changes.

| # | Optimization | What it removes | One window, H200 |
|---|---|---|---:|
| | released code | | 125.7 GiB · 654 ms |
| 1 | SDPA attention [5] | the stored attention probabilities of every head and layer | 26.4 GiB · 196 ms |
| 2 | Answer-only logits [7] | the 128,256-way logits at every position: only answer positions are computed | 17.0 GiB · 180 ms |
| 3 | Gradient checkpointing [6] | the stored activations of the 16 layers, recomputed in the backward pass | 4.8 GiB · 243 ms |
| 4 | bf16 LoRA compute | PEFT's fp32 copy of every LoRA input | |
| 5 | Encoder checkpointing | the encoder's stored activations | |
| 6 | Tiled MLP [9, 10] | the MLP's large intermediate, computed in chunks | 4.0 GiB · 203 ms, rows 4–6 together |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/memory_window_dark.png">
  <img src="results/2026-11-08_h200/figures/memory_window_light.png" alt="Peak GPU memory of one training step on one engine window of 5,666 tokens: released code 125.7 GiB; plus SDPA 26.4; plus answer-only loss 17.0; plus gradient checkpointing 4.8; plus bf16 LoRA, encoder checkpointing and tiled MLP 4.0 GiB." width="100%">
</picture>

One engine window at 4 samples per token is 5,666 tokens; batch 1, one H200. Unit tests and a
same-weights check on the GPU confirm that the switches keep the loss and the gradients within
tolerances set before the runs ([record §3.5](docs/README.md#35-checks-the-switches-keep-the-maths)).

### On a 24 GB RTX 3090

The ladder trains the repaired model on computed questions (~570 tokens at 60 samples per token)
and adds one optimization per rung.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-15_cookbook_ladder/figures/ladder_3090_dark.png">
  <img src="results/2026-12-15_cookbook_ladder/figures/ladder_3090_light.png" alt="Peak reserved memory at batch 8 on one RTX 3090, adding one optimization per row: r0 out of memory; r1 SDPA 22.69 GiB, 9.46 samples per second; r2 answer-only logits 14.76 GiB, 7.14; r3 gradient checkpointing 4.29 GiB, 8.03; r4 bf16 LoRA 3.75 GiB, 9.46; r5 encoder checkpointing 3.67 GiB, 9.44; r6 tiled MLP 3.38 GiB, 7.26." width="100%">
</picture>

- **r0 does not fit batch 8**; SDPA is the first rung that does, and gradient checkpointing takes
  it from 14.76 to 4.29 GiB. At microbatch 4, r0 needs 16.33 GiB.
- **Speed moves less, and not in one direction**: 7.1 to 9.5 samples/s across r1–r6 in these
  20-step measurements. The tiled MLP is the clearest cost: in a matched 300-step comparison at
  batch 8, r6 runs at 7.57 samples/s in 3.66 GiB, and without tiling at 10.08 samples/s (+33.2%) in
  3.92 GiB.
- Rungs r7–r9 (Liger kernels [8], a fused loss, the `expandable_segments` allocator setting) were
  measured on an RTX A4000 and are in the [ladder results](results/2026-12-15_cookbook_ladder/README.md);
  the final model uses r6.

<details>
<summary><b>Remove one optimization at a time from r6 (RTX 3090)</b></summary>

300 steps, microbatch 1 with gradient accumulation 8, seed 0, same sample order
([results](results/2026-12-14_rtx3090/README.md)).

| Configuration | Peak reserved GiB | Samples/s |
|---|---:|---:|
| r6 | 3.00 | 2.38 |
| without SDPA | 3.20 | 2.22 |
| without answer-only logits | 5.25 | 2.42 |
| without gradient checkpointing | 3.26 | 2.92 (shared GPU) |
| without bf16 LoRA compute | 3.02 | 2.38 |
| without encoder checkpointing | 3.00 | 2.54 |
| without tiled MLP | 3.04 | 4.60 |

</details>

### Long inputs: a whole 10-cycle history

Reasoning and decision questions can come with a whole 10-cycle engine history: 50,217 tokens at
4 samples per token, about 79 times the attention work of one window. The released code already
runs out of memory at 10,617 tokens on a 141 GB H200.

| Setting, 50,217 tokens, one H200 | Peak reserved | Step |
|---|---:|---:|
| released code, + SDPA | out of memory | |
| + answer-only logits | 129.1 GiB | 3.2 s |
| + gradient checkpointing | 22.4 GiB | 4.2 s |
| + bf16 LoRA, encoder checkpointing, tiled MLP | 10.4 GiB | 3.8 s |
| same, with `expandable_segments` | **10.3 GiB** | 3.8 s |

<details>
<summary><b>Channel block-sparse attention: tested, not adopted</b></summary>

With 33 channels most query-key pairs connect two different channels. A FlexAttention [11]
`BlockMask` lets each channel attend only to itself and the header, while the header, the question
and the answer see everything; blocks without a kept pair are never loaded
([`models/sparse.py`](src/efficient_tslm/models/sparse.py)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-09_h200_sparse/figures/sparse_speedup_dark.png">
  <img src="results/2026-12-09_h200_sparse/figures/sparse_speedup_light.png" alt="Speed-up of the channel mask against dense attention by tokens per input, on an H200 and an A100: the kernel reaches 2.39 times and the training step 1.52 times at 50k tokens on the H200; on the H200 the mask is slower below about 20k tokens." width="100%">
</picture>

| Tokens | Blocks kept | Kernel, H200 | Step, H200 | Kernel, A100 | Step, A100 |
|---:|---:|---:|---:|---:|---:|
| 5,646 | 21.7% | 0.49× | 0.83× | 0.38× | 0.79× |
| 15,546 | 8.6% | 0.89× | 0.89× | 0.43× | 0.69× |
| 30,396 | 5.9% | 1.68× | 1.19× | 0.80× | 0.86× |
| 50,196 | 5.2% | **2.39×** | **1.52×** | 1.20× | 1.07× |

- **Speed.** Faster only on long inputs, and below the 5× kernel and 1.8× step set in advance for
  50k tokens. On the short computed questions, training with the mask on a Hygon server ran at
  13.22 instead of 13.82 samples/s; at inference it was slower at every length measured.
- **Accuracy.** After one epoch (seed 0) Own fell from 48.27% to 44.53%, a loss of 3.74 points
  with a 95% interval of 1.58 to 5.90: unclear under the 3-point rule. The mask is not used in the
  final model ([record §4](docs/README.md#4-hpml-b-channel-block-sparse-attention),
  [Hygon results](results/2026-12-17_hygon_followup/README.md)).

</details>

---

## Part 3. Test for harm, and train the final model

### One-epoch tests cannot tell

Every optimization was added alone to r0 and trained for one epoch, on a Hygon server with 6 to 13
seeds per arm. The margin, fixed before the runs: a change may cost at most 3 points of Own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-17_accuracy_intervals/figures/harm_intervals_dark.png">
  <img src="results/2026-12-17_accuracy_intervals/figures/harm_intervals_light.png" alt="Change in one-epoch Own accuracy against r0 with 95% intervals. Added alone on Hygon, paired over seeds: SDPA +2.3 [-0.5, +5.0], 11 seeds; answer-only logits +1.2 [-1.7, +4.1], 11 seeds; gradient checkpointing 0, same answers, 9 seeds; bf16 LoRA compute +1.3 [-1.3, +3.9], 11 seeds; encoder checkpointing 0, same answers, 11 seeds; tiled MLP -2.0 [-8.7, +4.6], 6 seeds, crossing the -3 margin. Seed 0, paired over 2,084 questions: all six together (r6) -4.2 [-6.3, -2.1] and the channel mask -3.7 [-5.9, -1.6], both crossing the margin." width="100%">
</picture>

- **SDPA, answer-only logits and bf16 LoRA compute** exclude a loss of more than 3 points over 11
  seeds. **Both checkpointing switches** give the same answers as r0 with every seed.
- **The tiled MLP** cannot be told apart from a 3-point loss over 6 seeds.
- **All six together (r6)** scored 4.2 points below r0 after one epoch with seed 0 (43.09% against
  47.31%, trained on an RTX 3090). One seed decides little here: over 11 seeds on Hygon, r0 alone
  scored between 38.4% and 48.6%.

<details>
<summary><b>The numbers, with memory and speed (Hygon, batch 8)</b></summary>

| Added alone to r0 | Peak reserved GiB | Samples/s | Change in Own, points [95% interval] | Seeds |
|---|---:|---:|---|---:|
| none (r0) | 30.09 | 13.66 | | 11 |
| SDPA attention | 28.46 | 13.42 | +2.28 [−0.46, +5.03] | 11 |
| Answer-only logits | 22.92 | 15.25 | +1.22 [−1.65, +4.10] | 11 |
| Gradient checkpointing | 12.22 | 10.64 | 0, same answers | 9 |
| bf16 LoRA compute | 26.25 | 15.97 | +1.32 [−1.31, +3.94] | 11 |
| Encoder checkpointing | 29.96 | 13.62 | 0, same answers | 11 |
| Tiled MLP | 23.82 | 7.09 | −2.02 [−8.66, +4.62] | 6 |

Intervals over seeds are paired t intervals, chosen after the results were known; the chart's two
one-seed rows use a paired bootstrap over questions. Sources:
[Hygon runs](results/2026-12-16_hygon_six_hour/README.md),
[intervals](results/2026-12-17_accuracy_intervals/README.md).

</details>

### The final model: r6, trained for 15 epochs

r6 with the level bypass was trained on one 24 GB NVIDIA A10G (Modal) with batch 8 and seed 0, for
15 epochs (40,335 steps) on 21,515 questions, holding out 2,084 questions from separate engines for
validation. Epoch 14 had the lowest validation loss and is the final model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-17_modal_r6_acceptance/final-epoch-14/figures/r6_final_dark.png">
  <img src="results/2026-12-17_modal_r6_acceptance/final-epoch-14/figures/r6_final_light.png" alt="Left: validation accuracy of r6 after each of 15 epochs: Own rises from 37.7% after one epoch to about 98%, Swap follows it, Far rises from 13% to about 95%; epoch 14 has the lowest validation loss. Right: at epoch 14 on 256 validation questions, accuracy is 98.8% with nothing hidden, 58.6% with the asked channel's series hidden and 28.5% with all series tokens hidden, against a chance level of 28.0%." width="100%">
</picture>

| Official test, 3,362 questions | Own | Far | Swap | Near | Scale | Lower |
|---|---:|---:|---:|---:|---:|---:|
| r6, epoch 14 | **98.25%** | 94.93% | 98.11% | 99.75% | 98.49% | 89.11% |
| same, LoRA merged for serving | 98.19% | 94.84% | 98.16% | 99.75% | 98.49% | 89.41% |

- **It reads the series.** Hiding all series tokens drops accuracy to chance (28.52% against
  28.03%); hiding only the asked channel costs 40.24 points. Hiding as many text tokens as the asked channel
  has series tokens costs 1.6 points. The attention-share check does not pass: series tokens get 6.09% of the attention,
  against 17.66% in the untrained model.
- **Accuracy is in the range of the earlier fix 1 runs**, which used SDPA, answer-only logits and
  bf16 LoRA but no checkpointing or tiling: 0.980 after 8 epochs on an H200, 97.26% on Hygon.
- **One run, stopped at its 15-epoch limit.** Over epochs 13–15, validation Own varied by 0.3
  points, Far by 1.2, Swap by 0.9 and the validation loss by 0.009; the run's stability rule (loss
  0.02, Own 1 point, Far and Swap 2 points) first held at epoch 15. The training loss was still
  falling: by the training-loss rule of the 8-epoch runs (L5 − L10 ≤ 0.02) the run had not
  converged (0.09).

### Serving

SDPA with the LoRA weights merged into Llama is the delivered configuration. Same weights, after
three warm-up batches, at most 4 generated tokens
([results](results/2026-12-17_modal_r6_acceptance/final-epoch-14/README.md)):

| A10G, epoch 14 | Batch | p50 latency | Requests/s | Peak reserved |
|---|---:|---:|---:|---:|
| SDPA, LoRA separate | 1 | 73.54 ms | 13.63 | 2.49 GiB |
| SDPA, LoRA merged | 1 | **53.97 ms** (−26.6%) | **18.73** | 2.40 GiB |
| SDPA, LoRA separate | 8 | 357.72 ms | 22.35 | 3.05 GiB |
| SDPA, LoRA merged | 8 | **294.54 ms** | **27.12** | 2.92 GiB |

On the Hygon server (batch 1, a one-epoch r0 checkpoint) eager attention takes 113.6 ms, SDPA 96.5,
eager with merged LoRA 75.8 and SDPA with merged LoRA **58.7 ms** (−48.3%), with Own within the
3-point margin.

<details>
<summary><b>Earlier models: quantization and SGLang serving</b></summary>

These were measured on earlier models, not on the final r6 model.

- **Quantization (simulated, accuracy only)**, on the 4-epoch fix 1 model (accuracy 0.877): 8-bit
  weights and 4-bit series tokens lose nothing measurable; one 4-bit scale shared by the text and
  the series tokens breaks the model, while separate scales lose 2.1 points
  ([results](results/2026-12-09_quantization/README.md)).
- **Serving with SGLang [12]**, on a November EngineMT-QA model: merged and served from input
  embeddings, it chose the same option as PyTorch on 99.2% of the closed questions among 700 test
  questions ([record §5](docs/README.md#5-other-hpml-measurements-you-can-use)).

</details>

---

## Limitations

- **Short inputs in training.** Every accuracy run uses ~570-token computed questions. The
  long-input memory results and the channel mask's training speed-ups come from an H200 and an
  A100, and no model was fine-tuned on whole 10-cycle histories.
- **Seed variance.** One-epoch accuracy varies between seeds by more than the 3-point margin, so
  the one-epoch comparisons are inconclusive for r6, the tiled MLP and the channel mask.
- **One final run.** r6 was trained once (seed 0), up to a fixed 15 epochs, and its training loss
  had not levelled off (above).
- **Inference** was timed on an A100, an A10G and a Hygon server; the final model's timing on an
  RTX 3090 is still open.

## Experiment tracking

Every run writes its metrics, logs, resolved config and an environment record (GPU, software
versions, git commit) into its results folder; [`results/README.md`](results/README.md) indexes them
by date. The training scripts log to these files only, with no W&B calls; two Weights & Biases
projects (CoreWeave) present the runs with their curves and tables:

- [bowenwang / efficient-tslm](https://forge.coreweave.com/wandb/bowenwang-the-university-of-edinburgh/efficient-tslm)
- [dalanyooooooo / efficient-tslm-dashboard](https://forge.coreweave.com/wandb/dalanyooooooo-columbia-university/efficient-tslm-dashboard)

The [project record](docs/README.md) explains every experiment up to December 9, with its numbers
and folder.

## Reproduce

### Setup

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git && cd efficient-tslm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[kernels,dev]"     # kernels = Liger-Kernel
make test                           # CPU unit tests with a tiny random Llama, no downloads
```

Python 3.10 or newer, PyTorch 2.9, Transformers 4.57, PEFT 0.18 or newer
([`pyproject.toml`](pyproject.toml)). Llama-3.2-1B is gated: accept the license on its
[Hugging Face page](https://huggingface.co/meta-llama/Llama-3.2-1B), then `hf auth login`
(`unsloth/Llama-3.2-1B` has the same weights). On a GPU machine, `make setup` installs everything
and checks CUDA and model access.

```bash
make data          # EngineMT-QA questions and signals (about 18.9 GB) -> data/raw/enginemt
make split         # rebuild data/splits/clean_v1.json and print its statistics
python scripts/make_computed_questions.py --out data/computed/computed_v3.json \
    --train-per-window 3 3 3 --shift-share 0.5 --split-by engine_blocks
```

Each command writes its outputs, its resolved config, the software versions, the GPU and the git
commit into one run folder.

### Part 1: the repair

```bash
python scripts/train.py --config configs/train/sp_computed_qa.yaml --set train.epochs=8          # encoder as released
python scripts/train.py --config configs/train/sp_computed_qa_bypass.yaml --set train.epochs=8   # + level bypass
python scripts/train.py --config configs/train/sp_computed_qa.yaml --set data.use_signal=false   # question-only control
python scripts/evaluate_computed.py --config configs/train/sp_computed_qa.yaml --set data.use_signal=false \
    --checkpoint runs/<control>/checkpoint.pt                                                    # -> runs/<control>/computed_eval
python scripts/evaluate_computed.py --config configs/train/sp_computed_qa_bypass.yaml \
    --checkpoint runs/<run>/checkpoint.pt --question-only runs/<control>/computed_eval/metrics.json --attention
python scripts/analysis/loss_tenths.py runs/<run>                                                # convergence rule
```

The diagnosis of the released recipe (series swap, encoder probe, attention flow) is in
[record §6](docs/README.md#6-ibm-does-the-model-read-the-series) with its commands.

### Part 2: memory and speed

```bash
make memory-t1     # released -> +SDPA -> +answer-only logits -> +checkpointing, ~1k to 50k tokens
python scripts/memory_sweep.py --config configs/memory/t1_long.yaml                  # the other switches, 10-cycle input
python scripts/check_grads.py --config configs/memory/t1_parity.yaml --length 1200   # same weights: loss and gradients
python scripts/train.py --config configs/train/cookbook/r6_tiled_mlp.yaml            # one rung of the ladder
```

- [`docs/cookbook/`](docs/cookbook/README.md): train the repaired model on a 24 GB GPU, one
  optimization at a time, with the rung configs in [`configs/train/cookbook/`](configs/train/cookbook);
  [`forward_ablation.md`](docs/cookbook/forward_ablation.md) runs the ladder and the forward
  ablation on two GPUs.
- [`hygon-overnight/`](hygon-overnight/README.md): the one-component training and inference runs.
- [`scripts/sparse_runs/`](scripts/sparse_runs/README.md): the channel-mask timing and its gate.

### Part 3: harm tests and the final model

```bash
python scripts/analysis/accuracy_intervals.py --out results/2026-12-17_accuracy_intervals   # CPU, from committed results
modal run --detach scripts/modal_r6/app.py --action train --name r6-a10-seed0-v3 \
    --schedule-epochs 15 --target-epochs 15 --budget-minutes 360 --stop-stable-after 10
modal run scripts/modal_r6/app.py --action test --name r6-a10-seed0-v3 --epoch 14
```

The r6 run's inputs, staging and evaluation of the released checkpoint are described in
[`scripts/modal_r6/`](scripts/modal_r6/README.md).

### Figures

`python scripts/readme_figures.py` redraws the charts from the result files and
`python scripts/readme_diagrams.py` (or `make diagrams`) the diagrams, each in a light and a dark
version (`--only <name>` for some).

## Repository layout

```
efficient-tslm/
├── src/efficient_tslm/
│   ├── models/            # EfficientSoftPrompt (released model plus every switch), level bypass, channel mask
│   ├── data/              # EngineMT-QA reader, clean split, computed questions
│   ├── eval/              # metrics, paired comparisons, computed-question rules, attention checks
│   ├── profiling/         # peak memory, step time, traces, attention kernel benchmark
│   └── train/             # learning-rate schedule
├── configs/
│   ├── train/             # base.yaml and one file per run; cookbook/ holds the rungs r0-r10
│   ├── memory/            # memory sweeps and gradient checks
│   └── eval/              # computed_rules.yaml: pass/fail rules, each committed before its runs
├── scripts/               # train, evaluate, memory sweep, profiling, ladder runners, figures, diagrams
│   ├── analysis/          # signal use, probes, attention flow, convergence, accuracy intervals
│   ├── sparse_runs/       # GPU runs for the channel mask, with their gate
│   └── modal_r6/          # the 15-epoch r6 run on a Modal A10G
├── hygon-overnight/       # launcher for the Hygon runs
├── results/               # one folder per session: raw outputs, records, figures (index: results/README.md)
├── docs/
│   ├── README.md          # project record, November 7 to December 9
│   └── cookbook/          # the 24 GB GPU guide and the forward ablation
├── assets/                # README diagrams and badges
├── data/splits/           # the clean split (signals are downloaded, not committed)
├── deliverables/          # final report (PDF) and presentation slides
├── tests/                 # CPU unit tests with a tiny random Llama (GPU-only tests skip on a CPU)
├── third_party/           # OpenTSLM (SoftPrompt, Flamingo) and OpenFlamingo sources, unchanged, MIT
├── requirements.txt       # the dependencies of pyproject.toml, plus optional extras and pytest
└── LICENSE                # MIT; code under third_party/ keeps its own license
```

## Hardware and software

| GPU | Runs |
|---|---|
| NVIDIA H200 (141 GB) | memory sweeps, gradient checks, profiling, Part 1 training (Nov 8 – Dec 9) |
| NVIDIA A100 80GB | channel-mask timing and inference (Dec 6–7) |
| NVIDIA RTX 3090 (24 GB) | ladder r0–r6, removing one optimization at a time (Dec 14–15) |
| NVIDIA RTX A4000 (16 GB) | paired removals, ladder r7–r9 (Dec 15) |
| Hygon DCU server | one-component runs over up to 13 seeds, channel mask, inference, fix 1 for 8 epochs (Dec 16–17) |
| NVIDIA A10G (24 GB), Modal | the final r6 model and its inference timing (Dec 17) |

PyTorch 2.9 with CUDA 12.8 on the NVIDIA GPUs and the Hygon PyTorch build of DTK 26.04 on the
Hygon server; Transformers 4.57, PEFT 0.18–0.21. SGLang 0.5.23 runs in its own environment.

## Team

| Name | UNI |
|---|---|
| Bowen Wang | bw2953 |
| Haoran Yang | hy2996 |
| Yuetong Lin | yl6399 |
| Jiayin Chen | jc7012 |
| Xin (Catherine) Yu | xy2765 |

Mentor: Dr. Dhaval Patel, IBM Research.

### Contribution statements

All five members contributed equally. We often worked together in person and passed code to each
other offline, so the commit history does not show every member's share of the work. The table
lists the part each member led, the same division as the "Who did what" slide of the
[final presentation](deliverables/); the [pull requests](docs/README.md#13-repository-history)
hold the details.
| Member (GitHub account) | Contribution | Files or artifacts |
|---|---|---|
| Bowen Wang (`bowenwan6`) | Codebase and model; the memory optimizations and the H200 profiling; the model repair (level bypass); W&B dashboard | [`src/efficient_tslm/`](src/efficient_tslm) |
| Haoran Yang (`GEOFFREY0827`) | Channel block-sparse attention and the A100 inference runs; the leave-one-out ablation on the RTX 3090; the seed study of the tiled MLP | [`scripts/sparse_runs/`](scripts/sparse_runs), results: [A100](results/2026-12-07_a100), [RTX 3090](results/2026-12-14_rtx3090) |
| Yuetong Lin (`ml7523`) | Data loaders, the clean split and the computed questions; the cumulative ladder on the RTX 3090 and the RTX A4000; the A10 convergence run; W&B dashboard | results: [cookbook ladder](results/2026-12-15_cookbook_ladder), [Modal A10](results/2026-12-17_modal_r6_acceptance) |
| Jiayin Chen (`Dalanyooo`) | Evaluation of models A/B/C and confidence intervals; the post-hoc analysis of sparse attention on level questions; the architecture figures; the final report, slides and W&B dashboard | [`accuracy_intervals.py`](scripts/analysis/accuracy_intervals.py), the [architecture figures](assets/diagrams), the [report](deliverables/Team11_HPML_Final_Report.pdf), the [slides](deliverables/Team11_HPML_Final_Presentation.pptx) |
| Xin Yu (`yuxin0923`) | The single-component ablations on the Hygon accelerators; checkpoint selection and inference timing of the A10 convergence run; W&B dashboard | results: Hygon ([six-hour](results/2026-12-16_hygon_six_hour), [follow-up](results/2026-12-17_hygon_followup)), [Modal A10](results/2026-12-17_modal_r6_acceptance) |

How we worked: pull requests on GitHub, pass/fail rules committed before each run, and every run
archived with its configuration under [`results/`](results).

## AI Use Disclosure

This is the same statement as Appendix A of the final report.

**Report:** Claude (Anthropic) was used to set up the IEEE template, to arrange and later
restructure the sections from the team's outline, to draft and revise the text of all sections, to
draw all figures and to plot them from the numbers in the project repository, to compute confidence
intervals from the team's records, to find and format references, and to review the draft and check
its numbers against the repository records. The team ran the experiments and is responsible for the
content.

**Code and experiments:** Claude (Anthropic) and Codex (OpenAI) were used to write skeleton code, to
explain code, to search for concepts, and to help with design. The team completed, ran and checked
the code and the experiments.

**Profiling and analysis:** Claude and Codex were used to explain profiler code and to search for
concepts.

**Presentation:** Claude and Codex were used for grammar review and design.

## Acknowledgements

We thank Dr. Dhaval Patel (IBM Research) for mentoring this project. This work builds on
[OpenTSLM](https://github.com/OpenTSLM/OpenTSLM) (MIT; its SoftPrompt and Flamingo code is vendored
under `third_party/opentslm`), [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) (MIT;
four source files under `third_party/open_flamingo`), [ITFormer and EngineMT-QA](https://github.com/OpenTSLab/ITFormer-ICML25),
[AssetOpsBench](https://github.com/IBM/AssetOpsBench) and [SGLang](https://github.com/sgl-project/sglang)
(Apache-2.0; the SGLang logo in its badge is the SGLang project's).

## References

1. P. Langer et al. *OpenTSLM: Time-Series Language Models for Reasoning over Multivariate Medical Text- and Time-Series Data.* ICML 2026. [arXiv:2510.02410](https://arxiv.org/abs/2510.02410)
2. Y. Wang et al. *ITFormer: Bridging Time Series and Natural Language for Multi-Modal QA with Large-Scale Multitask Dataset.* ICML 2025. [arXiv:2506.20093](https://arxiv.org/abs/2506.20093)
3. D. Patel et al. *AssetOpsBench: Benchmarking AI Agents for Task Automation in Industrial Asset Operations and Maintenance.* [arXiv:2506.03828](https://arxiv.org/abs/2506.03828)
4. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
5. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
6. T. Chen et al. *Training Deep Nets with Sublinear Memory Cost.* [arXiv:1604.06174](https://arxiv.org/abs/1604.06174)
7. E. Wijmans et al. *Cut Your Losses in Large-Vocabulary Language Models.* ICLR 2025. [arXiv:2411.09009](https://arxiv.org/abs/2411.09009)
8. P.-L. Hsu et al. *Liger Kernel: Efficient Triton Kernels for LLM Training.* [arXiv:2410.10989](https://arxiv.org/abs/2410.10989)
9. S. Bekman et al. *Arctic Long Sequence Training: Scalable and Efficient Training for Multi-Million Token Sequences.* [arXiv:2506.13996](https://arxiv.org/abs/2506.13996)
10. C. Luo et al. *Mini-Sequence Transformer: Optimizing Intermediate Memory for Long Sequences Training.* NeurIPS 2024. [arXiv:2407.15892](https://arxiv.org/abs/2407.15892)
11. PyTorch team. *FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention.* PyTorch blog, 2024. [pytorch.org/blog/flexattention](https://pytorch.org/blog/flexattention/)
12. L. Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)

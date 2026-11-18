<div align="center">

# Efficient Fine-Tuning and Edge Quantization of a Time-Series Language Model

**Industrial sensor data · one 24 GB GPU for training · a Jetson-class device for inference**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
[![Python 3.10+](assets/badges/python.svg)](pyproject.toml)
[![PyTorch 2.9](assets/badges/pytorch.svg)](https://pytorch.org)
[![Transformers 4.57](assets/badges/transformers.svg)](https://github.com/huggingface/transformers)
[![SGLang for serving](assets/badges/sglang.svg)](https://github.com/sgl-project/sglang)
![Status: in progress](assets/badges/status.svg)

HPML (COMS E6998-006) · Columbia University · Fall 2026 · Team 11<br>
Mentored project Dhaval_7 · Dr. Dhaval Patel, IBM Research ([AssetOpsBench](https://github.com/IBM/AssetOpsBench))

[Overview](#overview) · [Results](#results-at-a-glance) · [Getting started](#getting-started) · [Experiments](#running-experiments) · [Team](#team)

</div>

---

## Overview

Machines and inspection robots record long multichannel signals such as vibration, pressure
and temperature. A **time-series language model (TSLM)** reads such a signal and answers
questions about it in plain language, for example whether a part is wearing out. To be useful
at an industrial site it has to be cheap to fine-tune on that site's data and small enough to
run on an edge device next to the machine.

Fine-tuning is the expensive part today. OpenTSLM reports **93.3 GiB** of peak GPU memory for
its simplest design (SoftPrompt) on a 1B model at about 5,000 time-series tokens, and out of
memory beyond that. Our first measurements show that most of this cost comes from the released
code, not the model: it uses eager attention, stores every activation and computes 128k-way
logits at every position although only the answer tokens have labels. On OpenTSLM-SoftPrompt
with Llama-3.2-1B and the EngineMT-QA turbofan benchmark we

1. **profile and cut the memory and time of fine-tuning** until it fits one 24 GB GPU, and test
   whether wavelet denoising raises accuracy at the same token count;
2. **quantize the result to 8 and 4 bits**, measure accuracy and latency of each format in
   SGLang, and project the 4-bit model to a Jetson Orin.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline_dark.png">
    <img src="assets/pipeline_light.png" alt="Project pipeline. Q1: a sensor window and a question pass through the encoder, Llama-3.2-1B with LoRA and the loss, fine-tuned on one 24 GB GPU; our changes (clean split, T2 fewer tokens with optional wavelet denoising, T1 memory techniques) sit under each step. Q2: the fine-tuned model is quantized to 8 or 4 bits (T3), measured in SGLang on an L4, and the 4-bit model is projected to a Jetson Orin." width="100%">
  </picture>
  <br><sub>Blue marks what we change; T1 to T3 are the techniques below. The dashed box is a projection, not a measurement.</sub>
</p>

## Results at a glance

Measurements on one H200, November 8 to 11, 2026. The before/after comparisons for the report
will be repeated on an L4; [details, tables and checks are below](#results).

<table>
  <tr>
    <td align="center" width="25%"><h3>31×</h3>less training memory for one engine window<br><sub>125.7 → 4.0 GiB at 5,666 tokens</sub></td>
    <td align="center" width="25%"><h3>10.3 GiB</h3>for a 10-cycle engine history<br><sub>50,217 tokens; the released code runs out of memory on a 141 GB H200</sub></td>
    <td align="center" width="25%"><h3>&lt; 7%</h3>from OpenTSLM's published memory<br><sub>Table 11 reproduced: 29.6 vs. 29.5 and 99.2 vs. 93.3 GiB</sub></td>
    <td align="center" width="25%"><h3>0</h3>windows shared by train and test<br><sub>in our clean split; 66.7% of the released test pairs also appear in training</sub></td>
  </tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/memory_10cycle_dark.png">
  <img src="results/2026-11-08_h200/figures/memory_10cycle_light.png" alt="Peak GPU memory of one training step on a 10-cycle engine history of 50,217 tokens, adding one change per row. Released code: out of memory. Plus SDPA attention: out of memory. Plus loss on answer tokens only: 129.1 GiB, 3.2 s per step. Plus gradient checkpointing: 22.4 GiB, 4.2 s. Plus bf16 LoRA compute: 16.0 GiB, 3.6 s. Plus encoder checkpointing: 14.4 GiB, 3.6 s. Plus tiled MLP: 10.4 GiB, 3.8 s. Plus the expandable_segments allocator: 10.3 GiB, 3.8 s. An L4 has 24 GB." width="100%">
</picture>

> **Accuracy numbers need a control (Nov 10-11).** With OpenTSLM's default prompt, the fine-tuned
> model answered from the per-channel "mean …, std …" text and its encoder stopped passing on the
> series. Without that text the model does use the series. See
> [Does the model read the series?](#does-the-model-read-the-series)

## Research questions

| | Question | Measured by |
|---|---|---|
| **Q1** | How do the attention kernel, gradient checkpointing, the loss computation and the number of tokens per input change peak memory and training throughput, from 1k to 16k tokens and on a 10-cycle engine history of about 50k tokens? At the same token count, does wavelet denoising raise accuracy? | Peak memory and tokens/s against the released code; test accuracy over three seeds with paired tests |
| **Q2** | How much accuracy does the fine-tuned model lose at 8 and 4 bits, and do time-series tokens need their own quantization scales, as image tokens do in vision-language models? How much memory and latency does each format save? | Accuracy change with 95% confidence intervals; model memory, time to first token and time per output token on an L4, with the 4-bit model projected to a Jetson Orin |

## Techniques

| | Change | Why |
|---|---|---|
| **T1** · less training memory | SDPA or FlashAttention-2, gradient checkpointing, a loss on answer tokens only or a fused loss kernel; for 10-cycle inputs also bf16 LoRA compute, encoder checkpointing and a sequence-tiled MLP | At 5k tokens we estimate about 5 GB per layer for attention scores and 6.6 GB for logits |
| **T2** · fewer tokens, with or without denoising | 60 samples per token instead of 4 (330 instead of 4,950 time-series tokens). At 330 tokens, two arms: plain patches, and wavelet soft-thresholding per channel before the same patches | Fewer tokens is what saves memory. Short transients may carry fault information and coarser patches may blur them; thresholding removes small wavelet coefficients and keeps large changes |
| **T3** · quantization for the edge | 8-bit weights and activations, or 4-bit weights; for 8-bit activations, one scale or separate time-series and text scales | Batch-1 decoding is limited by memory bandwidth and weight size |
| **Fine-tuning** | LoRA on all linear layers vs. training the encoder only (LLM frozen), each with its own tuned learning rate | Accuracy per GPU-hour |

Every Technique 1 change is a switch on the released model (`EfficientSoftPrompt` in
[`src/efficient_tslm/models/softprompt.py`](src/efficient_tslm/models/softprompt.py)); with the
switches off it is the released OpenTSLM code. Unit tests check that each switch keeps the loss
and gradients of the released path; the fused-loss and bf16 tests run only on a GPU.

## Team

| Member | Role |
|---|---|
| **Bowen Wang** | Profiling and training-memory techniques (Q1); latency measurements in SGLang (Q2) |
| **Haoran Yang** | Quantization and the Jetson Orin projection (Q2) |
| **Yuetong Lin** | Data pipeline, clean split, wavelet denoising, baselines and metrics; W&B setup |
| **Jiayin Chen** | Experiment statistics: seeds, paired tests, confidence intervals; result tables |
| **Xin (Catherine) Yu** | LoRA and encoder-only fine-tuning, learning-rate sweeps, Technique 2 training runs (Q1) |

## Data: EngineMT-QA and a clean split

[EngineMT-QA](https://huggingface.co/datasets/pandalin98/EngineMT-QA) (MIT, from ITFormer,
ICML 2025) pairs simulated turbofan-engine signals (600 steps × 33 channels per window) with
questions in four stages: understanding (open), perception (multiple choice), reasoning
(multiple choice, 10-cycle history) and decision (open, 10-cycle history).

The released test set leaks: **28,317 of its 42,477 QA pairs (66.7%) also appear verbatim in
the training set** ([ITFormer issue #34](https://github.com/OpenTSLab/ITFormer-ICML25/issues/34)).
There are no engine ids, so `scripts/make_clean_split.py` groups the windows into connected
components (10-cycle histories link windows together) and assigns whole components to one side.

| | Train pairs | Test pairs | Windows on both sides |
|---|---:|---:|---:|
| Released | 101,565 | 42,477 | 3,223 |
| **Clean split v1** (`data/splits/clean_v1.json`) | 115,221 | 28,821 | **0** |

Clean test pairs by stage: 12,424 understanding, 10,871 perception, 3,684 reasoning, 1,842
decision. Keeping the released training set and only filtering the test set
(`--strategy filter_test`) would leave no reasoning or decision questions, because every
10-cycle history shares windows with training.

## Results

Measured on November 8, 10 and 11, 2026 on one NVIDIA H200 with PyTorch 2.9.1 + CUDA 12.8,
Transformers 4.57.6 and PEFT 0.21.2. The Llama-3.2-1B weights came from the public copy
[`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B) (same weights; the official
repository is gated). Memory is `torch.cuda.max_memory_reserved` in GiB at batch 1, as in
OpenTSLM's script. Throughput numbers are for the H200. CSVs, profiles, training logs and
predictions are in [`results/`](results), one folder per date; `make figures` redraws every
figure here from them.

### OpenTSLM's Table 11, reproduced

SoftPrompt without LoRA on random series of 10,000 points, as in the paper:

| Series | Tokens | Paper | Ours, reserved | Ours, allocated |
|---|---:|---:|---:|---:|
| 1 | 2,569 | 29.5 | 29.6 | 28.2 |
| 2 | 5,090 | 93.3 | 99.2 | 90.3 |
| 3 | 7,611 | out of memory | out of memory | out of memory |

With LoRA rank 16 on all linear layers (our baseline) the same inputs take 32.7 and 105.6 GiB.

### Training memory against input length (Technique 1)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/memory_vs_tokens_dark.png">
  <img src="results/2026-11-08_h200/figures/memory_vs_tokens_light.png" alt="Peak reserved memory against tokens per input on log axes for five settings. The released code grows fastest and runs out of memory at 10,617 tokens. SDPA runs out at 50,217 tokens. A loss on answer tokens only reaches 129.1 GiB at 50,217 tokens, gradient checkpointing 22.4 GiB, and bf16 LoRA compute with encoder checkpointing and a tiled MLP 10.4 GiB." width="100%">
</picture>

<details>
<summary>Table: peak reserved GiB for each setting (each row adds one change to the row above)</summary>

| Tokens per input | 1,706 | 2,696 | 3,686 | 4,676 | 5,666 | 10,617 | 15,567 | 50,217 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Released code | 18.5 | 35.4 | 58.7 | 88.6 | 125.7 | OOM | | |
| + SDPA | 9.8 | 14.0 | 18.1 | 22.3 | 26.4 | 47.1 | 67.9 | OOM |
| + answer-only logits | 6.9 | 9.5 | 11.9 | 14.5 | 17.0 | 29.3 | 41.9 | 129.1 |
| + gradient checkpointing | 3.2 | 3.6 | 4.1 | 4.4 | 4.8 | 6.8 | 8.8 | 22.4 |
| + bf16 LoRA compute, encoder checkpointing, tiled MLP | 3.0 | 3.3 | 3.5 | 3.6 | 4.0 | 4.9 | 5.4 | 10.4 |

EngineMT-shaped inputs: 33 channels, 4 samples per token.

</details>

- **One engine window** (5,666 tokens) drops from 125.7 to 4.0 GiB. A step takes 654 ms with
  the released code, 196 ms with SDPA, 243 ms after checkpointing and 203 ms with all changes.
  Liger's fused cross-entropy gives the same memory as the answer-only loss.
- **A 10-cycle engine history** (50,217 tokens) takes 22.4 GiB with the first three fixes,
  right at an L4's 24 GB (22.4 GiB), and 10.4 GiB with all changes; the
  `expandable_segments` allocator setting brings it to 10.3 GiB.

### Going below 24 GB on a 10-cycle history

The ladder at the top shows each change on its own. After the first three fixes, the CUDA memory
snapshot showed the LoRA forward pass as the largest block: PEFT keeps adapters in fp32 and casts
every LoRA input to fp32, which stores an fp32 copy of each input for the backward pass. Computing
LoRA in bf16 (the adapters keep fp32 master weights) removes those copies. Checkpointing the
time-series encoder and running the MLP over 4,096-token chunks
([ALST](https://arxiv.org/abs/2506.13996), [MsT](https://arxiv.org/abs/2407.15892)) remove most of
the rest. Liger's RMSNorm, SwiGLU and RoPE kernels (liger-kernel 0.8.4; 0.8.5 needs Transformers 5)
take another 1.9 GiB off: in the November 10 run the same setting went from 10.8 to 8.9 GiB
reserved (9.6 to 8.1 allocated), and one window from 4.0 to 3.8 GiB.

<details>
<summary>Table: reserved and allocated memory and step time on the 10-cycle input</summary>

| Setting | Reserved (GiB) | Allocated (GiB) | Step |
|---|---:|---:|---:|
| SDPA + answer-only logits + gradient checkpointing | 22.4 | 19.7 | 4.2 s |
| + bf16 compute for LoRA | 16.0 | 14.1 | 3.6 s |
| + checkpointing of the time-series encoder | 14.4 | 12.4 | 3.6 s |
| + tiled MLP, 4,096-token chunks | 10.4 | 9.5 | 3.8 s |
| same, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 10.3 | 9.5 | 3.8 s |

</details>

### Checks

Each memory change was checked at the same weights and input (10,617 tokens), one forward and
backward pass, against rules written before the run:

| Change | Loss change | Largest gradient change* | Rule (loss / gradients) | Result |
|---|---:|---:|---|---|
| Encoder checkpointing | 0 | 0.22% | ≤ 0.01% / ≤ 1% | pass |
| Tiled MLP | 0 | 0.18% | ≤ 0.01% / ≤ 1% | pass |
| bf16 LoRA compute | 0.05% | 1.13% | ≤ 0.5% / ≤ 5% | pass |
| Liger kernels, with all of the above | 0.07% | 1.33% | ≤ 0.5% / ≤ 5% | pass |

<sub>* Relative L2 error of the encoder, projector and LoRA gradients, against the run without the change.</sub>

On CPU in fp32 the tiled MLP and encoder checkpointing give identical losses and gradients (unit
test).

**Do the switches change what is learned?** Two one-epoch runs (10,768 steps, stages 1-2, same
seed and data order, checked by a hash of the sample order at every logged step) differ only in
gradient checkpointing, encoder checkpointing and the tiled MLP. Their loss per 100 steps differs
by 0.13% (median) and 5.4% (largest), and 98.1% of 2,300 test answers are identical. Peak memory
at batch 8 is 7.2 GiB with the switches and 35.8 GiB without, so the default training config fits
a 24 GB GPU.

Two earlier attempts at this check did not work and are kept as negative results. A 20-step
comparison on one repeated batch drifted after a few optimizer updates. A 600-step comparison of
the released settings against Technique 1 on real one-window inputs (batch 1) failed its rule
(77% and 70% of steps within 5%, rule 90%), but so did a pair of mathematically identical
settings (77%): at batch 1, rounding-level differences already produce that spread, so the test
cannot separate the two. The released arm peaked at 139.0 GiB on real inputs of up to 5,722 tokens.

**Where the time goes.** A torch.profiler window on the November 8 training config (60 samples
per token, batch 8, fp32 LoRA) shows the GPU busy 71% of the time with about 6,500 kernels per
step: 35% of kernel time in matrix multiplies, 29% in copies and casts, 19% in attention and 15%
in element-wise operations. Data loading takes 3.6 ms per step. bf16 LoRA compute alone raises
throughput from 26.5 to 33.8 samples/s, so the loop is limited by the GPU, not by Python overhead
as we first read it.

### Accuracy preview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/accuracy_effects_dark.png">
  <img src="results/2026-11-08_h200/figures/accuracy_effects_light.png" alt="Paired accuracy differences with 95% bootstrap intervals over 300 test questions per stage. Reading the signal, SoftPrompt minus the question-only model: understanding ROUGE-L plus 5.8 points, interval 3.0 to 8.7; perception, reasoning and decision intervals include zero. Wavelet denoising minus plain patches: every interval includes zero." width="100%">
</picture>

<details>
<summary>Table: scores per model (300 test questions per stage, one seed)</summary>

| Model | Training | Understanding BLEU-4 / ROUGE-L | Perception acc. / macro-F1 | Reasoning acc. / macro-F1 | Decision BLEU-4 / ROUGE-L |
|---|---|---|---|---|---|
| Most common training answer | none | | 59.8% (whole clean test) | 24.1% (whole clean test) | |
| Question only, no signal | 1 epoch | 0.454 / 0.611 | 64.3% / 0.339 | 30.7% / 0.151 | 0.420 / 0.552 |
| SoftPrompt, 60 samples per token | 0.46 epoch | 0.509 / 0.668 | 63.7% / 0.342 | 29.7% / 0.233 | 0.418 / 0.556 |
| + wavelet denoising | 0.46 epoch, same steps | 0.505 / 0.666 | 63.0% / 0.342 | 30.7% / 0.253 | 0.416 / 0.554 |

</details>

The two SoftPrompt runs share the seed, the data order and the learning-rate path and stop at
the same step; the question-only model had a full epoch, so that comparison is not like for like
yet. Reading the signal improves understanding by 5.8 ROUGE-L points (95% CI +3.0 to +8.7) and
leaves the other stages unchanged. Wavelet denoising changes nothing measurable: understanding
−0.3 points (CI −1.3 to +0.6), perception and reasoning McNemar p = 0.77 and 0.38. On perception,
the question alone is only a few points above always answering "a".

The next section explains the wavelet result: in these runs the answers did not depend on the
time-series tokens at all, so no change to the tokens could show up.

### Does the model read the series?

A full-epoch model (60 samples per token, all four stages, 14,402 steps) and a question-only
model with the same settings, on the clean test split (every closed question; 1,000 open
questions per open stage):

| Stage | Questions | SoftPrompt | Question only | Most frequent option |
|---|---:|---|---|---|
| Understanding (ROUGE-L / BLEU-4) | 1,000 | 0.694 / 0.543 | 0.583 / 0.421 | |
| Perception (accuracy / macro-F1) | 10,493 | 75.6% / 0.670 | 63.9% / 0.308 | 66.0% |
| Reasoning (accuracy / macro-F1) | 3,684 | 34.0% / 0.276 | 32.7% / 0.165 | 34.6% |
| Decision (ROUGE-L / BLEU-4) | 1,000 | 0.603 / 0.468 | 0.567 / 0.426 | |

The model beats the question-only baseline, so it uses the signal. To see which part of it, we
re-evaluated it with the signal of another record of the same stage (`evaluate.py --signal-from`):
once replacing the series and the per-channel "mean …, std …" text, once replacing the series
only.

| Stage | Series and statistics text replaced | Series only replaced | Answers unchanged, series only |
|---|---|---|---:|
| Understanding (ROUGE-L) | −0.154 [−0.171, −0.136] | −0.001 [−0.005, +0.002] | 92.5% |
| Perception (accuracy, points) | −22.0 [−23.6, −20.4] | −0.18 [−0.37, 0.00] | 99.2% |
| Reasoning (accuracy, points) | −4.8 [−22.7, +12.4] | −0.11 [−0.30, 0.00] | 99.6% |
| Decision (ROUGE-L) | −0.017 [−0.039, +0.001] | −0.002 [−0.007, +0.003] | 91.3% |

<sub>Change against the normal evaluation, 95% intervals from 10,000 resamples of groups of
questions that share a signal: 1,242 windows for perception, 15 groups of overlapping histories
for reasoning and decision (hence the wide intervals). The donor record has a different correct
answer in 47% of perception and 70% of reasoning questions.</sub>

**The answers come from the statistics text.** The reason is in the encoder: after training, the
encoder and projector emit the same vector whatever the input.

| Encoder + projector | Token change when the window is replaced | Cosine between two windows |
|---|---:|---:|
| Freshly initialised | 0.44 | 0.87 |
| Fine-tuned model above | 0.0003 | 1.0000 |
| OpenTSLM's released encoders (TSQA and M4 stages, 4 samples per token) | 0.22 and 0.19 | 0.92 and 0.97 |

<sub>`scripts/analysis/encoder_probe.py`, 150 test windows, CPU. Input dependence shrinks about
four-fold per encoder layer (0.52, 0.41, 0.18, 0.05, 0.013, 0.003, 0.0005).</sub>

Two properties of the setup produce this:

- **The statistics decide the label.** A gradient-boosted classifier on the 66 numbers the prompt
  states gets 84-97% on six of the seven perception question types (our model: 73-87%), and
  adding the waveform does not improve it. EngineMT-QA's signals are already standardised over
  the dataset; z-scoring each window again moves the level, which carries the label, out of the
  tokens and into the text.
- **The encoder is trained from scratch together with LoRA.** OpenTSLM first trains the encoder
  and projector with the LLM frozen (its `curriculum_learning.py` enables LoRA from stage 3 on).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-11_h200/figures/token_change_dark.png">
  <img src="results/2026-11-11_h200/figures/token_change_light.png" alt="Token change when the series is replaced, over training. Left, 5,000 steps: with the default prompt it falls from 0.24 to 0.03; without the statistics text it stays near 0.5 and ends at 0.54; default prompt with an encoder-only warm-up ends at 0.16; no statistics text with warm-up collapses to 0.04. Right, one epoch: without the statistics text it rises to 0.79; with the default prompt it falls to 0.02 by mid-epoch and recovers to 0.49." width="100%">
</picture>

A 2x2 experiment (statistics text and per-window z-scoring on or off; encoder and projector
trained alone for the first 1,500 steps or not) and two one-epoch runs, all on stages 1-2:

- Without the statistics text and the per-window z-scoring the encoder stays alive (token change
  0.54 after 5,000 steps, 0.79 after one epoch). With the default prompt it collapses within
  1,000 steps; in the one-epoch run it recovers after step 6,000, but the answers still do not
  depend on the series.
- Training the encoder alone first, on the target task, makes the collapse faster, not slower.
- **Without the statistics text the model reads the series:** replacing only the series lowers
  understanding ROUGE-L by 0.105 (95% CI 0.076 to 0.134) and changes 51% of the answers. With the
  default prompt the same swap costs 0.008 (CI −0.002 to +0.018).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-11_h200/figures/series_swap_dark.png">
  <img src="results/2026-11-11_h200/figures/series_swap_light.png" alt="Points lost when only the series is replaced by another record's, with 95% intervals. Stage 1 ROUGE-L: default prompt, all stages, plus 0.1; default prompt, stages 1-2, plus 0.8; no statistics text, plus 10.5 with interval 7.6 to 13.4. Stage 2 accuracy: plus 0.2, 0.0 and 0.0." width="100%">
</picture>

**Not shown yet: perception from the tokens alone.** All three one-epoch runs on stages 1-2,
with or without the text, answer the most frequent option on every perception question type
(65.2%); the rule written before the run required 70% from the arm with the text, so no verdict
is drawn. The full model above reached 75.6% with two more stages in its training data and 34%
more steps; which of the two matters is the next run. In the 5,000-step runs the trained encoders
separate the perception labels little or no better than fresh ones under a linear probe.

Consequences for this project: memory and time results (Technique 1) are unaffected. Accuracy
comparisons that change only the tokens (Technique 2, and separate quantization scales for
time-series tokens in Technique 3) wait for a recipe whose answers depend on the tokens.
Every evaluation now reports the most-frequent-option and question-only baselines, the
series-swap control and the token change of the checkpoint.

### Two problems in the released training path, fixed here

1. Prompt pieces are tokenized with padding and then cut to their length from the left, which
   assumes right padding. With a tokenizer configured for left padding (the public
   Llama-3.2-1B copy above is) the model receives padding instead of most of the prompt. We
   force right padding. The misplaced padding also left masked positions inside the sequence,
   which made SDPA build a full attention mask; all numbers above were measured after the fix.
2. `compute_loss` appends each answer, starting with BOS, after the right-padded prompt, so the
   first answer token is learned from a padding position, and the model does not continue a
   prompt that ends in "Answer:". Training runs use `layout: packed`; memory runs keep the
   released layout.

## Getting started

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git && cd efficient-tslm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[kernels,dev]"     # kernels = Liger-Kernel for the fused loss
make test                           # CPU unit tests, no downloads
```

Llama-3.2-1B is gated: accept the license on its
[Hugging Face page](https://huggingface.co/meta-llama/Llama-3.2-1B), then `hf auth login`.
On a GPU machine, `make setup` installs everything and checks CUDA and model access.

```bash
make qa            # question files only (57 MB) -> data/raw/enginemt
make data          # questions and signals (about 18.9 GB)
make split         # rebuild data/splits/clean_v1.json and print its statistics
```

## Running experiments

**Memory (Technique 1).** Each run fixes one model setting and measures every input size from
small to large; a run stops at its first out-of-memory input. Peak memory is
`torch.cuda.max_memory_reserved`, as in OpenTSLM's own script.

```bash
make memory-paper  # OpenTSLM Table 11 settings: 1, 2, 3 series of 10,000 points
make memory-t1     # released -> +SDPA -> +answer-only logits -> +checkpointing, ~1k to 50k tokens
make plot          # results/memory/memory.png
```

**Long inputs.** `configs/memory/t1_long.yaml` adds bf16 LoRA compute, encoder checkpointing,
the tiled MLP and Liger kernels one at a time (switches in `EfficientSoftPrompt`), and
`scripts/check_grads.py` compares the loss and gradients of every run at the same weights:

```bash
python scripts/memory_sweep.py --config configs/memory/t1_long.yaml
python scripts/check_grads.py --config configs/memory/t1_parity.yaml --length 1200
```

**Training and evaluation.** Any config value can be overridden from the command line;
`train.max_minutes` stops a run cleanly at a time budget.

```bash
python scripts/train.py --config configs/train/sp_lora_p60.yaml --set train.max_minutes=45
python scripts/train.py --config configs/train/sp_lora_p60_wavelet.yaml
python scripts/train.py --config configs/train/question_only.yaml
python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml \
    --checkpoint runs/<run>/checkpoint.pt --per-stage 300
```

Training configs use `layout: packed` (each answer right after its own prompt) and
`schedule: epoch` (the learning-rate schedule spans the epoch even when `max_steps` or
`max_minutes` stops a run early, so two runs cut at the same step are comparable).

**Does the answer depend on the series?** Evaluate once normally and once with another record's
signal, then compare question by question; intervals resample windows, not questions. The
encoder probe loads only the encoder and projector and runs on a CPU; `--remote` reads the few
windows it needs from the Hub instead of the 18.8 GB file.

```bash
python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml --checkpoint runs/<run>/checkpoint.pt \
    --closed-per-stage 0 --open-per-stage 1000
python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml --checkpoint runs/<run>/checkpoint.pt \
    --closed-per-stage 0 --open-per-stage 1000 --signal-from other_series --out runs/<run>/signal_other_series
python scripts/analysis/signal_report.py --run runs/<run> --control question_only=runs/<question-only run>
python scripts/analysis/encoder_probe.py --config configs/train/sp_lora_p60.yaml \
    --checkpoint runs/<run>/checkpoint.pt --trust-checkpoint --remote --linear-probe
python scripts/analysis/label_ceiling.py --remote    # what the prompt statistics and the waveform can predict
python scripts/train.py --config configs/train/sp_lora_p60_notext.yaml   # no statistics text, values as stored
```

`train_log.csv` has a `token_change` column (near 0: the encoder ignores its input) and an
`order_hash` column (equal hashes: the same samples in the same order). `scripts/compare_runs.py`
compares loss curves, paired accuracy and the answers of two engines against tolerances fixed in
the script.

**Serving.** `scripts/merge_lora.py` writes the fine-tuned language model as a Hugging Face
folder, `scripts/export_embeds.py` builds test prompts as input embeddings, and
`scripts/bench_latency.py` sends them to an SGLang server. On 700 test questions SGLang 0.5.23
and PyTorch chose the same option on 99.2% of the closed questions and scored ROUGE-L 0.630
against 0.624 on the open ones.

**Profiling.** One run of a memory config, with a torch.profiler trace and a CUDA memory
snapshot (view at [pytorch.org/memory_viz](https://pytorch.org/memory_viz)):

```bash
python scripts/profile_step.py --config configs/memory/t1_sweep.yaml --run released --length 360
```

**Figures.** `make figures` redraws the README figures, each in a light and a dark version, from
a results folder (`scripts/readme_figures.py --results results/<date>`). `make badges` rewrites
the badges in `assets/badges/` (static SVGs, so the README does not wait on a badge service).

Every run writes its resolved config, software versions, GPU and git commit next to its
outputs. Each reported number states the GPU, data type, batch size, tokens per step, warm-up
steps and repeats; the encoder, prefill and decode are timed separately.

## Repository layout

```
efficient-tslm/
├── assets/                # badges, pipeline figure (light and dark), SGLang logo
├── configs/
│   ├── memory/            # paper_table11.yaml (OpenTSLM Table 11), t1_sweep.yaml, t1_long.yaml
│   └── train/             # base.yaml + one file per run (T2 arms, encoder-only, question-only)
├── data/splits/           # released clean split (the signals are downloaded, not committed)
├── results/               # measured CSVs, logs and figures, one folder per date
├── scripts/               # entry points: download, split, memory sweep, train, evaluate, figures
│   └── analysis/          # signal-use report, encoder probe, label ceilings
├── src/efficient_tslm/
│   ├── data/              # EngineMT-QA reader (local or by range request), clean split, denoising
│   ├── models/            # EfficientSoftPrompt: the released model plus the T1/T2 switches
│   ├── profiling/         # peak memory and step time; analytical memory estimate
│   ├── train/             # learning-rate schedule
│   └── eval/              # metrics, question selection, paired comparisons, token-change probe
├── tests/                 # CPU unit tests with a tiny random Llama
└── third_party/opentslm/  # OpenTSLM SoftPrompt code, unchanged, MIT (see NOTICE.txt)
```

## Milestones

| Date | Milestone | Status |
|---|---|---|
| Sat Nov 7 | Data pipeline and clean split; metrics; ITFormer and question-only baselines; released-code memory reproduced | done except the ITFormer re-run |
| Fri Nov 13 | Mid-point: profile of the released code; Technique 1 from 1k to 16k tokens; LoRA on the clean split | measured on an H200, including a full-epoch LoRA run; L4 repeat pending |
| Sun Nov 22 | Technique 2 (both arms at 330 tokens) and the 10-cycle test; learning-rate sweeps for both methods | waits for a recipe whose answers depend on the series (see Results) |
| Sun Nov 29 | Final runs with three seeds, including both Technique 2 arms; first 8-bit and 4-bit models | planned |
| Sun Dec 6 | Separate time-series scales; SGLang latency; Jetson Orin projection | planned |
| Fri Dec 11 | Report (IEEE format) and code; presentation Dec 17-23 | planned |

## Hardware and software

A Google Cloud L4 (24 GB) for every before/after comparison, always the same machine; a 48 or
80 GB GPU on Columbia's Insomnia cluster for the baseline above 1k tokens and for parallel
sweeps. PyTorch 2.9, Transformers 4.57 and PEFT 0.18 or newer, Liger-Kernel below 0.8.5,
PyWavelets and llm-compressor. SGLang 0.5.23 pins newer PyTorch and Transformers, so it gets its
own environment. We serve with [SGLang](https://github.com/sgl-project/sglang) because it accepts
input embeddings, loads llm-compressor's formats, profiles prefill and decode separately, and has
an official Jetson Orin guide.

## Acknowledgements

We thank Dr. Dhaval Patel (IBM Research) for mentoring this project. This work builds on
[OpenTSLM](https://github.com/OpenTSLM/OpenTSLM) (MIT; the SoftPrompt code is vendored under
`third_party/opentslm`), [ITFormer and EngineMT-QA](https://github.com/OpenTSLab/ITFormer-ICML25),
[AssetOpsBench](https://github.com/IBM/AssetOpsBench) and [SGLang](https://github.com/sgl-project/sglang)
(Apache-2.0; the SGLang logo in the badge and the pipeline figure is the SGLang project's).

## References

1. P. Langer et al. *OpenTSLM: Time-Series Language Models for Reasoning over Multivariate Medical Text- and Time-Series Data.* ICML 2026. [arXiv:2510.02410](https://arxiv.org/abs/2510.02410)
2. Y. Wang et al. *ITFormer: Bridging Time Series and Natural Language for Multi-Modal QA with Large-Scale Multitask Dataset.* ICML 2025. [arXiv:2506.20093](https://arxiv.org/abs/2506.20093)
3. D. Patel et al. *AssetOpsBench: Benchmarking AI Agents for Task Automation in Industrial Asset Operations and Maintenance.* [arXiv:2506.03828](https://arxiv.org/abs/2506.03828)
4. T. Dao. *FlashAttention-2.* ICLR 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
5. P.-L. Hsu et al. *Liger Kernel: Efficient Triton Kernels for LLM Training.* [arXiv:2410.10989](https://arxiv.org/abs/2410.10989)
6. E. Wijmans et al. *Cut Your Losses in Large-Vocabulary Language Models.* ICLR 2025. [arXiv:2411.09009](https://arxiv.org/abs/2411.09009)
7. Y.-A. Lee et al. *Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning.* [arXiv:2602.04998](https://arxiv.org/abs/2602.04998)
8. J. Yu et al. *MQuant: Full Static Quantization of Multimodal LLMs.* ACM MM 2025. [arXiv:2502.00425](https://arxiv.org/abs/2502.00425)
9. S. Li et al. *MBQ: Modality-Balanced Quantization for Large Vision-Language Models.* CVPR 2025. [arXiv:2412.19509](https://arxiv.org/abs/2412.19509)
10. L. Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
11. D. L. Donoho. *De-noising by soft-thresholding.* IEEE Trans. Information Theory 41(3), 1995. [doi:10.1109/18.382009](https://doi.org/10.1109/18.382009)
12. S. Bekman et al. *Arctic Long Sequence Training: Scalable and Efficient Training for Multi-Million Token Sequences.* [arXiv:2506.13996](https://arxiv.org/abs/2506.13996)
13. C. Luo et al. *Mini-Sequence Transformer: Optimizing Intermediate Memory for Long Sequences Training.* NeurIPS 2024. [arXiv:2407.15892](https://arxiv.org/abs/2407.15892)

### Independent SenTSR and CWRU loaders

Yuetong's 11/19 data handoff supports official SenTSR grouped five-fold JSONL and
original CWRU MATLAB recordings with 2048-point windows and recording-level
train/test separation. See [data loader instructions](docs/data_loaders.md) for
commands, the exact 11-field schema, label sidecars, source licenses and scope.

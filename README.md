<div align="center">

# Efficient Fine-Tuning and Edge Quantization of a Time-Series Language Model

**Industrial sensor data · one 24 GB GPU for training · a Jetson-class device for inference**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/Transformers-4.57-FFD21E?logo=huggingface&logoColor=FFD21E)](https://github.com/huggingface/transformers)
[![SGLang][sglang-badge]](https://github.com/sgl-project/sglang)
![Status](https://img.shields.io/badge/status-in%20progress-1B5FAA)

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

First measurements on one H200, November 8, 2026. The before/after comparisons for the report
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

Measured on November 8, 2026 on one NVIDIA H200 with PyTorch 2.9.1 + CUDA 12.8, Transformers
4.57.6 and PEFT 0.21.2. The Llama-3.2-1B weights came from the public copy
[`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B) (same weights; the official
repository is gated). Memory is `torch.cuda.max_memory_reserved` in GiB at batch 1, as in
OpenTSLM's script. Throughput numbers are for the H200. CSVs, profiles and training logs are in
[`results/2026-11-08_h200/`](results/2026-11-08_h200); `make figures` redraws every figure here
from them.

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
the rest. Liger's RMSNorm and SwiGLU kernels were not measured: liger-kernel 0.8.5 needs
Transformers 5, and we pin 4.57.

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

<sub>* Relative L2 error of the encoder, projector and LoRA gradients, against the run without the change.</sub>

On CPU in fp32 the tiled MLP and encoder checkpointing give identical losses and gradients (unit
test). A 20-step comparison on one repeated batch, with rules also set in advance (0.2% and 1%
per step), did **not** pass: the first step agrees within 0.05%, but the runs drift apart after a
few optimizer updates as the loss falls toward zero on the memorized batch. Training curves will
be compared on real data instead.

Training is overhead-bound at 330 time-series tokens: about 26 samples/s at batch 8, with the
main Python process at about 90% CPU and the GPU at 60-100%. Profiling that loop is part of the
mid-point.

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

**Profiling.** One run of a memory config, with a torch.profiler trace and a CUDA memory
snapshot (view at [pytorch.org/memory_viz](https://pytorch.org/memory_viz)):

```bash
python scripts/profile_step.py --config configs/memory/t1_sweep.yaml --run released --length 360
```

**Figures.** `make figures` redraws the README figures, each in a light and a dark version, from
a results folder (`scripts/readme_figures.py --results results/<date>`).

Every run writes its resolved config, software versions, GPU and git commit next to its
outputs. Each reported number states the GPU, data type, batch size, tokens per step, warm-up
steps and repeats; the encoder, prefill and decode are timed separately.

## Repository layout

```
efficient-tslm/
├── assets/                # pipeline figure (light and dark), SGLang logo
├── configs/
│   ├── memory/            # paper_table11.yaml (OpenTSLM Table 11), t1_sweep.yaml, t1_long.yaml
│   └── train/             # base.yaml + one file per run (T2 arms, encoder-only, question-only)
├── data/splits/           # released clean split (the signals are downloaded, not committed)
├── results/               # measured CSVs, logs and figures, one folder per date
├── scripts/               # entry points: download, split, memory sweep, train, evaluate, figures
├── src/efficient_tslm/
│   ├── data/              # EngineMT-QA reader, clean split, wavelet denoising, synthetic inputs
│   ├── models/            # EfficientSoftPrompt: the released model plus the T1/T2 switches
│   ├── profiling/         # peak memory and step time; analytical memory estimate
│   ├── train/             # learning-rate schedule
│   └── eval/              # accuracy and macro-F1 (closed), BLEU-4 and ROUGE-L (open)
├── tests/                 # CPU unit tests with a tiny random Llama
└── third_party/opentslm/  # OpenTSLM SoftPrompt code, unchanged, MIT (see NOTICE.txt)
```

## Milestones

| Date | Milestone | Status |
|---|---|---|
| Sat Nov 7 | Data pipeline and clean split; metrics; ITFormer and question-only baselines; released-code memory reproduced | done except the ITFormer re-run |
| Fri Nov 13 | Mid-point: profile of the released code; Technique 1 from 1k to 16k tokens; LoRA on the clean split | measured on an H200; L4 repeat and LoRA run pending |
| Sun Nov 22 | Technique 2 (both arms at 330 tokens) and the 10-cycle test; learning-rate sweeps for both methods | planned |
| Sun Nov 29 | Final runs with three seeds, including both Technique 2 arms; first 8-bit and 4-bit models | planned |
| Sun Dec 6 | Separate time-series scales; SGLang latency; Jetson Orin projection | planned |
| Fri Dec 11 | Report (IEEE format) and code; presentation Dec 17-23 | planned |

## Hardware and software

A Google Cloud L4 (24 GB) for every before/after comparison, always the same machine; a 48 or
80 GB GPU on Columbia's Insomnia cluster for the baseline above 1k tokens and for parallel
sweeps. PyTorch 2.9, Transformers 4.57 and PEFT 0.18 or newer, Liger-Kernel, PyWavelets and
llm-compressor. We serve with [SGLang](https://github.com/sgl-project/sglang) because it accepts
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

[sglang-badge]: https://img.shields.io/badge/SGLang-serving-D55816?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEUAAAD74dL8AQCqMxCmKgekIwOsIQN5CADmqpTNcFPcXxnZjXD0yba0SSqqVQDDWjurw3nZAAAAEHRSTlMA%2FQHYoWkRAv3%2BH%2F7%2B9QP%2FbHKnqwAAASxJREFUeNpN0LFKw3AQx%2FFvLmmCDmImFUH%2BdHAS6VChBHSpLuIg1EUXg4JTh9ChL%2BATODgKeQAfIAgOHUSdVFAqohCnomCtoJTW%2Bo%2BDSfG2D3fc8TuDtJxkSU4wMz69lta698Om%2FehOeiIpk%2BSO3pbOSHINioyGMQ7PAogCqJfcaU%2BEMd1SQH%2FuItrTENihAEJlHXByi8UQwK%2FgQ7zduFytgQQFB7BvXPeLgHmrIEDuwHX3seuUQwUWCihW%2Fd3mjk6HD62FjSIBQLzZuPQor4QOgOHoUrd6PjhypmIAlK3Etgp5AIR2vzVj1EbjLJoo8hT%2BspmQdHj3B7QBDIDg8womIg0WQOf75bh3G0H6jZ%2Bq2UEPaY58PKSHAN68s9l%2FdE%2Bdpi%2FZZrUcgx1p%2BAWRnVYIAgoxAAAAAABJRU5ErkJggg%3D%3D

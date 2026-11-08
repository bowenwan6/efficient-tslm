<div align="center">

# Efficient Fine-Tuning and Edge Quantization of a Time-Series Language Model

**Industrial sensor data · one 24 GB GPU for training · a Jetson-class device for inference**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C)
![Transformers](https://img.shields.io/badge/transformers-4.57-FFD21E)
![Status](https://img.shields.io/badge/status-in%20progress-1B5FAA)

HPML (COMS E6998-006), Columbia University, Fall 2026 · Team 11 · Mentored project Dhaval_7
Mentor: Dr. Dhaval Patel, IBM Research ([AssetOpsBench](https://github.com/IBM/AssetOpsBench))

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
memory beyond that. We think most of that cost comes from the released code, not the model:
it uses eager attention, stores every activation and computes 128k-way logits at every
position although only the answer tokens have labels. On OpenTSLM-SoftPrompt with Llama-3.2-1B
and the EngineMT-QA turbofan benchmark we

1. **profile and cut the memory and time of fine-tuning** until it fits one 24 GB GPU, and test
   whether wavelet denoising raises accuracy at the same token count;
2. **quantize the result to 8 and 4 bits**, measure accuracy and latency of each format, and
   project the 4-bit model to a Jetson Orin.

<p align="center">
  <img src="assets/pipeline.png" alt="Project pipeline: Q1 fine-tunes OpenTSLM-SoftPrompt on one 24 GB GPU; Q2 quantizes the result and measures it in SGLang" width="100%">
  <br><sub>The project pipeline. Blue marks what we change; the dashed box is a projection, not a measurement.</sub>
</p>

## Research questions

| | Question | Measured by |
|---|---|---|
| **Q1** | How do the attention kernel, gradient checkpointing, the loss computation and the number of tokens per input change peak memory and training throughput, from 1k to 16k tokens and on a 10-cycle engine history of about 50k tokens? At the same token count, does wavelet denoising raise accuracy? | Peak memory and tokens/s against the released code; test accuracy over three seeds with paired tests |
| **Q2** | How much accuracy does the fine-tuned model lose at 8 and 4 bits, and do time-series tokens need their own quantization scales, as image tokens do in vision-language models? How much memory and latency does each format save? | Accuracy change with 95% confidence intervals; model memory, time to first token and time per output token on an L4, with the 4-bit model projected to a Jetson Orin |

## Techniques

| | Change | Why |
|---|---|---|
| **T1** · less training memory | SDPA or FlashAttention-2, gradient checkpointing, a loss on answer tokens only or a fused loss kernel | At 5k tokens we estimate about 5 GB per layer for attention scores and 6.6 GB for logits |
| **T2** · fewer tokens, with or without denoising | 60 samples per token instead of 4 (330 instead of 4,950 time-series tokens). At 330 tokens, two arms: plain patches, and wavelet soft-thresholding per channel before the same patches | Fewer tokens is what saves memory. Short transients may carry fault information and coarser patches may blur them; thresholding removes small wavelet coefficients and keeps large changes |
| **T3** · quantization for the edge | 8-bit weights and activations, or 4-bit weights; for 8-bit activations, one scale or separate time-series and text scales | Batch-1 decoding is limited by memory bandwidth and weight size |
| **Fine-tuning** | LoRA on all linear layers vs. training the encoder only (LLM frozen), each with its own tuned learning rate | Accuracy per GPU-hour |

Every Technique 1 change is a switch on the released model (`EfficientSoftPrompt` in
[`src/efficient_tslm/models/softprompt.py`](src/efficient_tslm/models/softprompt.py)); with the
switches off it is the released OpenTSLM code. The unit tests check that the answer-only loss,
gradient checkpointing and SDPA give the same loss and gradients as the released path.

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
ICML 2025) pairs simulated turbofan-engine signals (600 steps x 33 channels per window) with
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

## Repository layout

```
efficient-tslm/
├── configs/
│   ├── memory/            # paper_table11.yaml (reproduce OpenTSLM Table 11), t1_sweep.yaml
│   └── train/             # base.yaml + one file per run (T2 arms, encoder-only, question-only)
├── data/splits/           # released clean split (the signals are downloaded, not committed)
├── results/               # measured CSVs and plots
├── scripts/               # entry points: download, split, memory sweep, train, evaluate, plot
├── src/efficient_tslm/
│   ├── data/              # EngineMT-QA reader, clean split, wavelet denoising, synthetic inputs
│   ├── models/            # EfficientSoftPrompt: the released model plus the T1/T2 switches
│   ├── profiling/         # peak memory and step time; analytical memory estimate
│   ├── train/             # learning-rate schedule
│   └── eval/              # accuracy and macro-F1 (closed), BLEU-4 and ROUGE-L (open)
├── tests/                 # CPU unit tests with a tiny random Llama
└── third_party/opentslm/  # OpenTSLM SoftPrompt code, unchanged, MIT (see NOTICE.txt)
```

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

**Long inputs.** `configs/memory/t1_long.yaml` adds bf16 LoRA compute, encoder checkpointing,
the tiled MLP and Liger kernels one at a time (switches in `EfficientSoftPrompt`), and
`scripts/check_grads.py` compares the loss and gradients of every run at the same weights:

```bash
python scripts/memory_sweep.py --config configs/memory/t1_long.yaml
python scripts/check_grads.py --config configs/memory/t1_parity.yaml --length 1200
```

Every run writes its resolved config, software versions, GPU and git commit next to its
outputs. Each reported number states the GPU, data type, batch size, tokens per step, warm-up
steps and repeats; the encoder, prefill and decode are timed separately.

## First results (Nov 8, 2026, one H200)

One NVIDIA H200, PyTorch 2.9.1 + CUDA 12.8, Transformers 4.57.6, PEFT 0.21.2. The Llama-3.2-1B
weights came from the public copy [`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B)
(same weights; the official repository is gated). Memory is `torch.cuda.max_memory_reserved` in
GiB at batch 1, as in OpenTSLM's script. CSVs, profiles and training logs:
[`results/2026-11-08_h200/`](results/2026-11-08_h200). Throughput numbers are for the H200;
the before/after comparisons for the report will be repeated on the L4.

**OpenTSLM Table 11, reproduced** (SoftPrompt, no LoRA, random series of 10,000 points):

| Series | Tokens | Paper | Ours, reserved | Ours, allocated |
|---|---:|---:|---:|---:|
| 1 | 2,569 | 29.5 | 29.6 | 28.2 |
| 2 | 5,090 | 93.3 | 99.2 | 90.3 |
| 3 | 7,611 | out of memory | out of memory | out of memory |

With LoRA rank 16 on all linear layers (our baseline) the same inputs take 32.7 and 105.6 GiB.

**Technique 1 on EngineMT-shaped inputs** (33 channels, 4 samples per token; each row adds one
change to the row above; peak reserved GiB):

| Tokens per input | 1,706 | 2,696 | 3,686 | 4,676 | 5,666 | 10,617 | 15,567 | 50,217 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Released code | 18.5 | 35.4 | 58.7 | 88.6 | 125.7 | OOM | | |
| + SDPA | 9.8 | 14.0 | 18.1 | 22.3 | 26.4 | 47.1 | 67.9 | OOM |
| + answer-only logits | 6.9 | 9.5 | 11.9 | 14.5 | 17.0 | 29.3 | 41.9 | 129.1 |
| + gradient checkpointing | 3.2 | 3.6 | 4.1 | 4.4 | 4.8 | 6.8 | 8.8 | 22.4 |
| + bf16 LoRA compute, encoder checkpointing, tiled MLP | 3.0 | 3.3 | 3.5 | 3.6 | 4.0 | 4.9 | 5.4 | 10.4 |

<p align="center">
  <img src="results/2026-11-08_h200/memory/memory_t1.png" alt="Peak reserved memory against tokens per input for each Technique 1 setting, with OpenTSLM's Table 11 values" width="80%">
</p>

- One EngineMT window at 4 samples per token (5,666 tokens) drops from 125.7 to 4.0 GiB, about
  31x less. The step takes 654 ms with the released code, 196 ms with SDPA, 243 ms after
  checkpointing and 203 ms with the last row. Liger's fused cross-entropy gives the same memory
  as answer-only logits.
- A 10-cycle engine history (50,217 tokens) takes 22.4 GiB with the first three fixes, right at
  the L4's 24 GB (22.4 GiB), and 10.4 GiB with the last row (3.8 s per step, 10.3 GiB with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

**Going below 24 GB on the 10-cycle input** (50,217 tokens, each row adds one change; GiB):

| Setting | Reserved | Allocated | Step |
|---|---:|---:|---:|
| SDPA + answer-only logits + gradient checkpointing | 22.4 | 19.7 | 4.2 s |
| + bf16 compute for LoRA (adapters keep fp32 master weights; PEFT's fp32 input cast is off) | 16.0 | 14.1 | 3.6 s |
| + checkpointing of the time-series encoder | 14.4 | 12.4 | 3.6 s |
| + tiled MLP, 4,096-token chunks ([ALST](https://arxiv.org/abs/2506.13996), [MsT](https://arxiv.org/abs/2407.15892)) | 10.6 | 9.6 | 3.8 s |
| same, with `expandable_segments` | 10.3 | 9.6 | 3.8 s |

The CUDA memory snapshot showed the LoRA forward pass as the largest block after the first fixes:
PEFT keeps adapters in fp32 and casts every LoRA input to fp32, which stores an fp32 copy of each
input for the backward pass. Liger's RMSNorm/SwiGLU kernels were not measured: liger-kernel 0.8.5
needs Transformers 5, and we pin 4.57.

Checks, same weights and input (10,617 tokens), one forward and backward, pass rules written
before the run: encoder checkpointing and the tiled MLP leave the loss unchanged and change the
gradients of the encoder, projector and LoRA weights by at most 0.22% (relative L2; rule 1%);
bf16 LoRA compute changes the loss by 0.05% and the gradients by at most 1.13% (rules 0.5% and
5%). On CPU in fp32 the tiled MLP and encoder checkpointing give identical losses and gradients
(unit test). A 20-step comparison on one repeated batch, also with rules set in advance (0.2% /
1% per step), did **not** pass: the first step agrees within 0.05%, but the runs drift apart
after a few optimizer updates as the loss falls toward zero on the memorized batch. Training
curves will be compared on real data instead.

- Training is overhead-bound at 330 time-series tokens: about 26 samples/s at batch 8, with the
  main Python process at about 90% CPU and the GPU at 60-100%. Profiling that loop is part of the
  mid-point.

**Accuracy preview on clean_v1** (300 test questions per stage, one seed, not final):

| Model | Training | Understanding BLEU-4 / ROUGE-L | Perception acc. / macro-F1 | Reasoning acc. / macro-F1 | Decision BLEU-4 / ROUGE-L |
|---|---|---|---|---|---|
| Most common training answer | none | | 59.8% (whole clean test) | 24.1% (whole clean test) | |
| Question only, no signal | 1 epoch | 0.454 / 0.611 | 64.3% / 0.339 | 30.7% / 0.151 | 0.420 / 0.552 |
| SoftPrompt, 60 samples per token | 0.46 epoch | 0.509 / 0.668 | 63.7% / 0.342 | 29.7% / 0.233 | 0.418 / 0.556 |
| + wavelet denoising | 0.46 epoch, same steps | 0.505 / 0.666 | 63.0% / 0.342 | 30.7% / 0.253 | 0.416 / 0.554 |

The two SoftPrompt rows share the seed, the data order and the learning-rate path and stop at
the same step; the question-only model had a full epoch, so that comparison is not like for
like yet. Paired over the same questions: reading the signal improves understanding (ROUGE-L
+0.058, 95% bootstrap CI [+0.030, +0.086]) and leaves the other stages unchanged; wavelet
denoising changes nothing measurable (understanding ROUGE-L -0.003, CI [-0.013, +0.006];
perception and reasoning McNemar p = 0.77 and 0.38). On perception, the question alone is only
a few points above always answering "a".

**Two problems in the released training path, fixed here.**
1. Prompt pieces are tokenized with padding and then cut to their length from the left, which
   assumes right padding. With a tokenizer configured for left padding (the public
   Llama-3.2-1B copy above is) the model receives padding instead of most of the prompt. We
   force right padding. The misplaced padding also left masked positions inside the sequence,
   which made SDPA build a full attention mask; all numbers above were measured after the fix.
2. `compute_loss` appends each answer, starting with BOS, after the right-padded prompt, so the
   first answer token is learned from a padding position, and the model does not continue a
   prompt that ends in "Answer:". Training runs use `layout: packed`; memory runs keep the
   released layout.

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
sweeps. PyTorch 2.9, Transformers 4.57, PEFT 0.18 (OpenTSLM's pinned versions), Liger-Kernel,
PyWavelets and llm-compressor. We serve with SGLang because it accepts input embeddings,
loads llm-compressor's formats, profiles prefill and decode separately, and has an official
Jetson Orin guide.

## Acknowledgements

We thank Dr. Dhaval Patel (IBM Research) for mentoring this project. This work builds on
[OpenTSLM](https://github.com/OpenTSLM/OpenTSLM) (MIT; the SoftPrompt code is vendored under
`third_party/opentslm`), [ITFormer and EngineMT-QA](https://github.com/OpenTSLab/ITFormer-ICML25)
and [AssetOpsBench](https://github.com/IBM/AssetOpsBench).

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

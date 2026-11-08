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

Every run writes its resolved config, software versions, GPU and git commit next to its
outputs. Each reported number states the GPU, data type, batch size, tokens per step, warm-up
steps and repeats; the encoder, prefill and decode are timed separately.

## Milestones

| Date | Milestone | Status |
|---|---|---|
| Sat Nov 7 | Data pipeline and clean split; metrics; ITFormer and question-only baselines; released-code memory reproduced | split and metrics done; runs in progress |
| Fri Nov 13 | Mid-point: profile of the released code; Technique 1 from 1k to 16k tokens; LoRA on the clean split | planned |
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

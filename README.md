<div align="center">

# Efficient Fine-Tuning and Edge Quantization of a Time-Series Language Model

**Industrial sensor data · fine-tuning on one 24 GB GPU · a model that reads the series**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
[![Python 3.10+](assets/badges/python.svg)](pyproject.toml)
[![PyTorch 2.9](assets/badges/pytorch.svg)](https://pytorch.org)
[![Transformers 4.57](assets/badges/transformers.svg)](https://github.com/huggingface/transformers)
[![SGLang for serving](assets/badges/sglang.svg)](https://github.com/sgl-project/sglang)
![Status: in progress](assets/badges/status.svg)

HPML (COMS E6998-006) · Columbia University · Fall 2026 · Team 11<br>
Mentored project Dhaval_7 · Dr. Dhaval Patel, IBM Research ([AssetOpsBench](https://github.com/IBM/AssetOpsBench))

[Overview](#overview) · [Results](#results-at-a-glance) · [Getting started](#getting-started) · [Reproducing the results](#reproducing-the-results) · [Layout](#repository-layout) · [**Full project record**](docs/README.md)

</div>

---

## Overview

Machines and inspection robots record long multichannel signals such as vibration, pressure and
temperature. A **time-series language model (TSLM)** reads such a signal and answers questions
about it in plain language. To be useful at an industrial site it must be cheap to fine-tune on that
site's data, and its answers must come from the signal.

We work with **OpenTSLM-SoftPrompt** and **Llama-3.2-1B** (LoRA) on **EngineMT-QA**, a turbofan-engine
benchmark with 33-channel sensor windows, in two tracks:

- **HPML: make fine-tuning cheap.** OpenTSLM reports 93.3 GiB of peak memory at about 5,000
  time-series tokens. Most of it comes from the training code, not the model.
  - **A. Training memory:** SDPA attention, logits for the answer tokens only and gradient
    checkpointing take one engine window from **125.7 to 4.8 GiB**.
  - **B. Channel block-sparse attention:** a FlexAttention mask in which each channel attends only to
    itself and the header, for inputs with a whole 10-cycle engine history (50k tokens).
- **IBM (mentor): does the model read the series?** With OpenTSLM's prompt the fine-tuned model
  answers from the per-channel "mean …, std …" text and its encoder stops passing on the series.
  We fixed the data and the evaluation (a leak-free split, questions whose answers are computed from
  the series, rules fixed before the runs), found why the encoder collapses, and changed the model:
  a **level bypass** and an **operating-condition residual**.

**[`docs/README.md`](docs/README.md) is the full record:**
- every experiment, with its numbers, what it shows and where its files are;
- the datasets;
- the limits;
- a map to the report.

A PDF copy is [`docs/project_record.pdf`](docs/project_record.pdf).

## Results at a glance

<table>
  <tr>
    <td align="center" width="20%"><h3>26×</h3>less training memory for one engine window<br><sub>125.7 → 4.8 GiB at 5,666 tokens (4.0 with all switches)</sub></td>
    <td align="center" width="20%"><h3>10.3 GiB</h3>for a 10-cycle engine history<br><sub>50,217 tokens; the released code runs out of memory on a 141 GB H200</sub></td>
    <td align="center" width="20%"><h3>2.39×</h3>faster attention at 50k tokens<br><sub>channel block-sparse mask on an H200; 1.52× per training step</sub></td>
    <td align="center" width="20%"><h3>0</h3>windows shared by train and test<br><sub>in our clean split; 66.7% of the released test pairs also appear in training</sub></td>
    <td align="center" width="20%"><h3>0.694 → 0.980</h3>accuracy with the level bypass<br><sub>computed questions, 8 epochs, seed 0; unseen shifts followed 0.211 → 0.968</sub></td>
  </tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/memory_window_dark.png">
  <img src="results/2026-11-08_h200/figures/memory_window_light.png" alt="Peak GPU memory of one training step on one engine window of 5,666 tokens: released code 125.7 GiB; plus SDPA 26.4; plus answer-only loss 17.0; plus gradient checkpointing 4.8; plus bf16 LoRA, encoder checkpointing and tiled MLP 4.0 GiB." width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-09_h200_sparse/figures/sparse_speedup_dark.png">
  <img src="results/2026-12-09_h200_sparse/figures/sparse_speedup_light.png" alt="Speed-up of the channel mask against dense attention by tokens per input, on an H200 and an A100: the kernel reaches 2.39 times and the training step 1.52 times at 50k tokens on the H200; on the H200 the mask is slower below about 20k tokens." width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-09_long_runs/figures/fix1_epochs_dark.png">
  <img src="results/2026-12-09_long_runs/figures/fix1_epochs_light.png" alt="Released encoder against the level bypass on computed questions for four pairs of runs (4 and 8 epochs, seeds 0 and 1): accuracy, share of far shifts followed, and accuracy lost when the asked channel is masked. At 8 epochs the bypass reaches 0.980 and 0.955 against 0.694 and 0.719." width="100%">
</picture>

| Track | What we changed | Result | Details |
|---|---|---|---|
| HPML A | SDPA, answer-only logits, gradient checkpointing; bf16 LoRA compute, encoder checkpointing, tiled MLP | one window 125.7 → 4.8 → 4.0 GiB; 10-cycle history OOM → 22.4 → 10.3 GiB; loss and gradients unchanged within pre-set tolerances; 98.1% identical answers after one epoch | [record §3](docs/README.md#3-hpml-a-training-memory-vram-reduction) |
| HPML B | channel block-sparse attention (FlexAttention `BlockMask`) | kernel 2.39×, step 1.52× at 50k tokens on an H200 (A100: 1.20×, 1.07×); on the H200 slower below about 20k tokens; below the speed-ups set in advance, so the masked model was not fine-tuned | [record §4](docs/README.md#4-hpml-b-channel-block-sparse-attention) |
| HPML T3 | simulated weight and token quantization | 8-bit weights lose nothing; series tokens need their own scale at 4 bits | [record §5](docs/README.md#5-other-hpml-measurements-you-can-use) |
| IBM | diagnosis | the released recipe answers from the statistics text; position embedding std 1.0 makes the encoder collapse; no model reads the series for EngineMT-QA perception | [record §6](docs/README.md#6-ibm-does-the-model-read-the-series) |
| IBM | dataset and evaluation fixes | clean split (0 shared windows), computed questions with a chance-level question-only control, pass/fail rules committed before the runs, two training-path bugs fixed | [record §7](docs/README.md#7-ibm-dataset-and-evaluation-fixes) |
| IBM | level bypass (fix 1) | 8 epochs: 0.694 → 0.980 (seed 0) and 0.719 → 0.955 (seed 1); formally only seed 0 counts | [record §8](docs/README.md#8-ibm-level-bypass-fix-1) |
| IBM | operating-condition residual (fix 2) | 0.931 at 4 epochs, but no more reliance on the asked channel: unclear | [record §9](docs/README.md#9-ibm-operating-condition-residual-fix-2-and-other-attempts) |

Every results folder is listed in [`results/README.md`](results/README.md).

## Getting started

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git && cd efficient-tslm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[kernels,dev]"     # kernels = Liger-Kernel for the fused loss
make test                           # CPU unit tests with a tiny random Llama, no downloads
```

Python 3.10 or newer, PyTorch 2.9, Transformers 4.57, PEFT 0.18 or newer (see `pyproject.toml`).
`pip install -e ".[flamingo]"` adds what OpenTSLM-Flamingo needs. Llama-3.2-1B is gated: accept the
license on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.2-1B), then
`hf auth login`; the public copy `unsloth/Llama-3.2-1B` has the same weights. On a GPU machine,
`make setup` installs everything and checks CUDA and model access.

```bash
make qa            # question files only (57 MB) -> data/raw/enginemt
make data          # questions and signals (about 18.9 GB)
make split         # rebuild data/splits/clean_v1.json and print its statistics
```

## Reproducing the results

Each command writes its outputs, its resolved config, the software versions, the GPU and (in a git
checkout) the git commit into one folder. The results folder of each experiment has the exact commands it ran.

**Training memory (HPML A).** A run fixes one model setting and measures every input size from
small to large (random EngineMT-shaped inputs, batch 1; warm-up and measured steps are set in each
config); it stops at its first out-of-memory input.

```bash
make memory-paper  # OpenTSLM Table 11: 1, 2, 3 series of 10,000 points
make memory-t1     # released -> +SDPA -> +answer-only logits -> +checkpointing, ~1k to 50k tokens
python scripts/memory_sweep.py --config configs/memory/t1_long.yaml          # bf16 LoRA, encoder ckpt, tiled MLP, Liger
python scripts/check_grads.py --config configs/memory/t1_parity.yaml --length 1200   # same weights: loss and gradients
python scripts/profile_step.py --config configs/memory/t1_sweep.yaml --run released --length 360
```

**Channel block-sparse attention (HPML B).** Correctness, kernel and step timing, and the pass/fail
gate run from one folder: follow [`scripts/sparse_runs/README.md`](scripts/sparse_runs/README.md).
`python scripts/sparse_layout.py` prints the token layout and the kept blocks from the tokenizer
alone.

**Training and evaluation on EngineMT-QA.**

```bash
python scripts/train.py --config configs/train/sp_lora_p60.yaml --set train.max_minutes=45
python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml --checkpoint runs/<run>/checkpoint.pt --per-stage 300
python scripts/evaluate.py --config configs/train/sp_lora_p60.yaml --checkpoint runs/<run>/checkpoint.pt \
    --signal-from other_series --out runs/<run>/signal_other_series          # series swap
python scripts/analysis/signal_report.py --run runs/<run> --control question_only=runs/<question-only run>
python scripts/analysis/encoder_probe.py --config configs/train/sp_lora_p60.yaml \
    --checkpoint runs/<run>/checkpoint.pt --trust-checkpoint --remote --linear-probe
python scripts/analysis/attention_flow.py --config configs/train/sp_lora_p60_notext.yaml \
    --checkpoint runs/<run>/checkpoint.pt --out runs/<run>/flow
```

Training configs use `layout: packed` (each answer right after its own prompt) and
`schedule: epoch` (the learning-rate schedule spans the epoch even when a run stops early).
`train_log.csv` has a `token_change` column (near 0: the encoder ignores its input) and an
`order_hash` column (equal hashes: the same samples in the same order).

**Computed questions, level bypass and condition residual (IBM).**

```bash
python scripts/make_computed_questions.py --out data/computed/computed_v3.json \
    --train-per-window 3 3 3 --shift-share 0.5 --split-by engine_blocks
python scripts/train.py --config configs/train/sp_computed_qa.yaml            # encoder as released
python scripts/train.py --config configs/train/sp_computed_qa_bypass.yaml     # + level bypass (fix 1)
python scripts/train.py --config configs/train/sp_computed_qa_residual.yaml   # + condition residual (fix 2)
python scripts/train.py --config configs/train/sp_computed_qa.yaml --set data.use_signal=false   # question-only control
python scripts/evaluate_computed.py --config configs/train/sp_computed_qa_bypass.yaml \
    --checkpoint runs/<run>/checkpoint.pt --question-only runs/<control>/computed_eval/metrics.json --attention
python scripts/analysis/standin_computed.py compare --out runs/<A> --against runs/<B> --section gpu_comparison
```

The pass/fail rules of every run are in `configs/eval/computed_rules.yaml`, committed before the
runs they judge.

**Figures.** `python scripts/readme_figures.py` redraws every figure, in a light and a dark
version, from the result files (`--only memory_window,sparse_speedup,fix1_epochs` for some).

## Repository layout

```
efficient-tslm/
├── docs/                  # the full project record (README.md) and its PDF
├── assets/                # badges, pipeline figure (light and dark), SGLang logo
├── configs/
│   ├── memory/            # OpenTSLM Table 11, memory ladder, long inputs, gradient checks
│   ├── eval/              # computed_rules.yaml: pass/fail rules, each committed before its runs
│   └── train/             # base.yaml + one file per run
├── data/splits/           # the clean split (signals are downloaded, not committed)
├── results/               # one folder per session, named by date; index in results/README.md
├── scripts/               # entry points: data, memory sweep, profiling, train, evaluate, figures
│   ├── analysis/          # signal use, encoder probe, attention flow, Flamingo read-out, computed-question checks
│   └── sparse_runs/       # GPU runs for the channel mask, with their rules (README inside)
├── src/efficient_tslm/
│   ├── data/              # EngineMT-QA reader, clean split, computed questions, denoising, random inputs
│   ├── models/            # EfficientSoftPrompt (released model plus switches), sparse mask, bypass, Flamingo
│   ├── profiling/         # peak memory, step time, attention kernel benchmark, memory estimate
│   ├── train/             # learning-rate schedule
│   └── eval/              # metrics, paired comparisons, probes, attention checks, computed-question rules
├── tests/                 # CPU unit tests with a tiny random Llama (GPU-only tests skip on a CPU)
└── third_party/           # OpenTSLM (SoftPrompt, Flamingo) and OpenFlamingo sources, unchanged, MIT
```

Every change is a switch on the released model (`EfficientSoftPrompt` in
[`src/efficient_tslm/models/softprompt.py`](src/efficient_tslm/models/softprompt.py)); with the
switches off it is the released OpenTSLM code. Unit tests check that each memory switch keeps the
loss and gradients of the released path.

## Hardware and software

The measurements in this repository were made on NVIDIA H200 (141 GB) cards, one per run, and on a
shared A100 80GB for the December 6-7 sparse-attention and inference experiments, with PyTorch 2.9.1
(CUDA 12.8), Transformers 4.57 and PEFT 0.18-0.21. The proposal planned the before/after comparisons
on a Google Cloud L4 (24 GB); that repeat is open (issue #7). Serving uses
[SGLang](https://github.com/sgl-project/sglang) 0.5.23 in its own environment, because it accepts
input embeddings and loads quantized formats.

## Team

| Member | Role |
|---|---|
| **Bowen Wang** | Profiling and training-memory techniques (Q1); latency measurements in SGLang (Q2) |
| **Haoran Yang** | Quantization and the Jetson Orin projection (Q2) |
| **Yuetong Lin** | Data pipeline, clean split, wavelet denoising, baselines and metrics; W&B setup |
| **Jiayin Chen** | Experiment statistics: seeds, paired tests, confidence intervals; result tables |
| **Xin (Catherine) Yu** | LoRA and encoder-only fine-tuning, learning-rate sweeps, Technique 2 training runs (Q1) |

## Acknowledgements

We thank Dr. Dhaval Patel (IBM Research) for mentoring this project. This work builds on
[OpenTSLM](https://github.com/OpenTSLM/OpenTSLM) (MIT; its SoftPrompt and Flamingo code is vendored
under `third_party/opentslm`), [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) (MIT;
four source files under `third_party/open_flamingo`), [ITFormer and EngineMT-QA](https://github.com/OpenTSLab/ITFormer-ICML25),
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

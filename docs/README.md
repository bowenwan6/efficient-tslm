# Team 11 project record: what we did, the data, the results

**Efficient fine-tuning of a time-series language model on industrial sensor data**<br>
HPML (COMS E6998-006), Columbia University, Fall 2026 · mentored project Dhaval_7 (Dr. Dhaval Patel, IBM Research)<br>
State of the repository on December 9, 2026.

> **Scope.** This record covers November 7 to December 9. The later runs (December 14–17: the
> memory optimizations on 24 GB GPUs, the one-component ablations, the accuracy intervals and the
> final r6 model, 98.25% on the official test after training on one A10G) are summarized in the [main README](../README.md)
> and documented in their [results folders](../results/README.md). Repository history: §13.

This page collects everything the repository shows, from November 7 to December 9, in one place:
what we changed and why, which datasets we used, every result with its numbers, the folder
it comes from and what it shows. It also lists what did not work and what is still open. It is
written for writing the report and the slides. No number here is new: each one is in a results
folder, and the folder is named next to it.

The project has two tracks:

- **HPML track (the course report).** Make fine-tuning cheap enough for one 24 GB GPU.
  - **A. Training memory (VRAM reduction):** SDPA attention, logits for the answer tokens only and
    gradient checkpointing take one engine window from **125.7 to 4.8 GiB**.
  - **B. Channel block-sparse attention mask** for inputs with a whole 10-cycle engine history
    (50k tokens).
- **IBM track (the mentor's question).** Does the model actually read the sensor series?
  - **Dataset and evaluation fixes:** a leak-free split, questions whose answers are computed
    from the series, and rules fixed before the runs.
  - **Level bypass (fix 1).**
  - **Operating-condition residual (fix 2).**

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [Model, data and hardware](#2-model-data-and-hardware)
3. [HPML A: training memory](#3-hpml-a-training-memory-vram-reduction)
4. [HPML B: channel block-sparse attention](#4-hpml-b-channel-block-sparse-attention)
5. [Other HPML measurements](#5-other-hpml-measurements-you-can-use)
6. [IBM: does the model read the series?](#6-ibm-does-the-model-read-the-series)
7. [IBM: dataset and evaluation fixes](#7-ibm-dataset-and-evaluation-fixes)
8. [IBM: level bypass (fix 1)](#8-ibm-level-bypass-fix-1)
9. [IBM: operating-condition residual (fix 2) and other attempts](#9-ibm-operating-condition-residual-fix-2-and-other-attempts)
10. [Where everything is](#10-where-everything-is)
11. [Limits and open items](#11-limits-and-open-items)
12. [Figures](#12-figures)
13. [Repository history](#13-repository-history)
14. [Glossary](#14-glossary)

---

## 1. Results at a glance

| Track | Result | Number | Details |
|---|---|---|---|
| HPML A | Training memory, one engine window (5,666 tokens) | **125.7 → 4.8 GiB** with SDPA, answer-only logits and checkpointing; 4.0 GiB with three more switches | [§3](#3-hpml-a-training-memory-vram-reduction), `results/2026-11-08_h200` |
| HPML A | Training memory, 10-cycle history (50,217 tokens) | released code: out of memory on a 141 GB H200 → **22.4 GiB** → **10.3 GiB** with all switches | [§3](#3-hpml-a-training-memory-vram-reduction) |
| HPML A | OpenTSLM's published memory, reproduced | 29.6 vs 29.5 GiB and 99.2 vs 93.3 GiB (Table 11) | [§3.1](#31-starting-point-opentslm-table-11-reproduced) |
| HPML A | The switches do not change what is learned | one-epoch runs: loss within 0.13% (median), 98.1% of answers identical; 7.2 vs 35.8 GiB at batch 8 | [§3.5](#35-checks-the-switches-keep-the-maths) |
| HPML B | Channel mask, attention kernel at 50k tokens | **2.39×** faster than SDPA on an H200 (A100: 1.20×) | [§4](#4-hpml-b-channel-block-sparse-attention), `results/2026-12-09_h200_sparse` |
| HPML B | Channel mask, whole training step at 50k tokens | **1.52×** on an H200 (A100: 1.07×), same memory; on the H200 slower than dense below about 20k tokens | [§4](#4-hpml-b-channel-block-sparse-attention) |
| HPML | Quantization of a model that reads the series | 8-bit weights lose nothing; 2-bit series tokens cost 14.3 points; one 4-bit scale for all tokens breaks the model (85.4 points lost), separate series and text scales lose 2.1 | [§5.1](#51-quantization-technique-3) |
| IBM | The released recipe does not read the series | swapping only the series changes 0.8% of perception answers; the answers come from the "mean …, std …" text | [§6](#6-ibm-does-the-model-read-the-series) |
| IBM | Why the encoder goes dead | a position embedding started with std 1.0; std 0.02 fixes it | [§6.2](#62-why-the-encoder-stops-passing-on-the-series) |
| IBM | The released test split leaks | 66.7% of test pairs also appear in training; our clean split shares **0** windows | [§7.1](#71-a-clean-split) |
| IBM | Fix 1, level bypass, 8 epochs, seed 0 | accuracy **0.694 → 0.980**; an unseen shift is followed **0.211 → 0.968** of the time | [§8](#8-ibm-level-bypass-fix-1), `results/2026-12-09_long_runs` |
| IBM | Fix 1, 8 epochs, seed 1 | 0.719 → 0.955; shift followed 0.230 → 0.738 (left out of the formal verdict, see §8.4) | [§8.4](#84-eight-epochs-seeds-0-and-1) |
| IBM | Fix 2, operating-condition residual, 4 epochs | accuracy 0.931, but the model does not rely more on the asked channel: **unclear** by its rule | [§9.1](#91-fix-2-operating-condition-residual) |

---

## 2. Model, data and hardware

### 2.1 Model

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/architecture_dark.png">
    <img src="../assets/diagrams/architecture_light.png" alt="The model: each sensor channel is z-scored, cut into patches, encoded and projected to series tokens; the prompt text with one line per channel is embedded; the soft prompt interleaves each channel's line with its series tokens and goes through Llama-3.2-1B with LoRA to the answer. Tags mark where SDPA attention, gradient checkpointing, answer-only logits and the channel mask act, and the IBM-track changes: no z-score or statistics text, position embedding std 0.02 and the level bypass around the encoder." width="100%">
  </picture>
</p>

- **OpenTSLM-SoftPrompt** ([OpenTSLM](https://github.com/OpenTSLM/OpenTSLM), ICML 2026, MIT). A small
  time-series encoder turns each patch of a channel into one token; the tokens are placed in the
  prompt next to the text and a language model answers. Encoder: a bias-free Conv1d patch
  embedding, a position embedding, a LayerNorm and 6 transformer layers (8 heads); projector:
  LayerNorm → Linear → GELU. The released code is vendored unchanged in `third_party/opentslm`.
- **Language model: Llama-3.2-1B**, from the public copy `unsloth/Llama-3.2-1B` (same weights as
  Meta's gated repository), with **LoRA rank 16 on all linear layers**.
- **Our model class** `EfficientSoftPrompt` (`src/efficient_tslm/models/softprompt.py`) subclasses the
  released model. Every change in this project is a switch on it; with all switches off it is the
  released code.
- **OpenTSLM-Flamingo** (cross-attention instead of soft prompts): two models were trained for
  comparison (§6.3).

### 2.2 Datasets

| Dataset | What it is | Size | Used for | Status |
|---|---|---|---|---|
| **EngineMT-QA** ([Hugging Face](https://huggingface.co/datasets/pandalin98/EngineMT-QA), from ITFormer, ICML 2025, MIT) | Simulated turbofan-engine signals, 600 steps × 33 channels per window, with questions in four stages: understanding (open), perception (multiple choice), reasoning (multiple choice, 10-cycle history), decision (open, 10-cycle history) | released: 101,565 train / 42,477 test QA pairs; signals about 18.9 GB | all training runs of §3 and §6; inputs for §4 | used |
| **Clean split v1** (ours, `data/splits/clean_v1.json`) | EngineMT-QA re-split so that no window is on both sides (§7.1) | 115,221 train / 28,821 test pairs | every EngineMT-QA accuracy number | used |
| **Computed questions** (ours, `scripts/make_computed_questions.py`) | Multiple-choice questions about EngineMT-QA windows whose answer is computed from the window itself: `level`, `highest`, `change` (§7.2). Split by engine block: test windows come from engines not seen in training | 27,796 train / 3,362 test questions; chance 0.279 | every GPU run of fix 1 and fix 2 (§8, §9) | used |
| **Random series** (`src/efficient_tslm/data/synthetic.py`, `enginemt_history_sample`) | Inputs of EngineMT shape with random values, for memory and speed: OpenTSLM's Table 11 setting (1-3 series of 10,000 points) and 33-channel inputs of 1.7k to 50k tokens | any size | memory (§3) and sparse-attention timing (§4) | used |
| **SenTSR-Bench** and **CWRU bearings** | Real sensor-data questions (330 on 110 series) and raw bearing vibration recordings | | loaders written in PR #6 | **not used**: PR #6 was closed without merging |
| **Mentor's diagnosis scenarios** (branch `dataset`) | Three scenarios, 3 channels of about 168 hourly points, multiple-choice cause and action | 3 | | **not used**: too short for this setup |

Memory and speed do not depend on the values of the inputs, only on their shapes, so random
series give the same numbers as real ones at the same token count.

### 2.3 Hardware and software

| What | Hardware | Software |
|---|---|---|
| Memory, profiles, training and evaluation, Nov 8 to 18 | NVIDIA H200 (141 GB), one card per run | PyTorch 2.9.1 + CUDA 12.8, Transformers 4.57.6, PEFT 0.21.2 |
| Sparse timing, computed questions, quantization, Dec 9 | NVIDIA H200, one card per run | PyTorch 2.9.1 + CUDA 12.8, Transformers 4.57.3, PEFT 0.18.0 |
| Sparse-attention timing and inference experiments, Dec 6-7 (§4) | NVIDIA A100-SXM4-80GB, shared | same code |
| Unit tests, CPU stand-in model (§9.3) | CPU | tests: a 2-layer random Llama with a word-level tokenizer, built locally (no downloads); stand-in: a 4-layer Llama (hidden size 256) trained from random weights |

Every run writes its resolved config, the software versions and the GPU next to its outputs
(`config.json`, `*.env.json`), and the git commit when it ran from a git checkout (the runs from
November 18 on ran from exported copies of the code and record it as "unknown"). Memory is
`torch.cuda.max_memory_reserved` in GiB, as in OpenTSLM's own script. The language model runs in
bf16. LoRA adapters keep fp32 weights and by default also compute in fp32; with "bf16 LoRA
compute" they compute in bf16.

---

## 3. HPML A: training memory (VRAM reduction)

**Question.** OpenTSLM reports 93.3 GiB of peak memory for SoftPrompt on a 1B model at about 5,000
time-series tokens, and out of memory beyond that. Is that the model, or the code?

**Answer.** The code. The released training path uses eager attention (it stores every n × n
attention matrix), stores every activation for the backward pass, and computes 128k-way logits at
every position although only the answer tokens have labels. Three standard changes remove almost
all of it.

### 3.1 Starting point: OpenTSLM Table 11, reproduced

SoftPrompt without LoRA on random series of 10,000 points, as in the paper
(`configs/memory/paper_table11.yaml`; no warm-up, 10 to 30 measured steps):

| Series | Tokens | Paper (GiB) | Ours, reserved | Ours, allocated |
|---|---:|---:|---:|---:|
| 1 | 2,569 | 29.5 | 29.6 | 28.2 |
| 2 | 5,090 | 93.3 | 99.2 | 90.3 |
| 3 | 7,611 | out of memory | out of memory | out of memory |

With LoRA rank 16 on all linear layers (our baseline) the same inputs take 32.7 and 105.6 GiB.
Before the changes, our estimate at 5k tokens was about 5 GB per layer for attention scores and
6.6 GB for the logits.

### 3.2 The changes

Each is a switch in `EfficientSoftPrompt` (config key in brackets).

| Change | What it does | Why it saves memory |
|---|---|---|
| **SDPA attention** (`attn: sdpa`) | PyTorch's fused attention (flash or memory-efficient kernel) instead of eager attention | no n × n score matrix is stored |
| **Answer-only logits** (`loss: answer_only`) | the LM head runs only at the positions that have a label | the 128k-way logits exist for a few answer tokens, not for every position |
| **Gradient checkpointing** (`gradient_checkpointing: true`) | each decoder layer's activations are recomputed in the backward pass | only one layer's activations are alive at a time |
| bf16 LoRA compute (`bf16_compute`) | LoRA runs in bf16; the adapters keep fp32 master weights | PEFT otherwise stores an fp32 copy of every LoRA input |
| Encoder checkpointing (`encoder_checkpointing`) | the same recomputation for the time-series encoder | |
| Tiled MLP (`tiled_mlp_chunk: 4096`) | the MLP runs over 4,096-token chunks ([ALST](https://arxiv.org/abs/2506.13996), [MsT](https://arxiv.org/abs/2407.15892)) | the MLP's large intermediate is never whole |
| `expandable_segments` | PyTorch allocator setting | less fragmentation |
| Liger kernels (`liger`) | fused RMSNorm, SwiGLU and RoPE (liger-kernel 0.8.4) | fewer intermediates |
| Fused loss (`loss: fused`) | Liger's fused linear cross-entropy instead of answer-only logits | the logits are never materialised |

### 3.3 One engine window

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-11-08_h200/figures/memory_window_dark.png">
  <img src="../results/2026-11-08_h200/figures/memory_window_light.png" alt="Peak GPU memory of one training step on one engine window of 5,666 tokens: released code 125.7 GiB, 654 ms per step; plus SDPA 26.4 GiB, 196 ms; plus answer-only loss 17.0 GiB, 180 ms; plus gradient checkpointing 4.8 GiB, 243 ms; plus bf16 LoRA, encoder checkpointing and tiled MLP 4.0 GiB, 203 ms." width="100%">
</picture>

| Setting (each row adds one change) | Peak reserved (GiB) | Step |
|---|---:|---:|
| Released OpenTSLM code | 125.7 | 654 ms |
| + SDPA | 26.4 | 196 ms |
| + answer-only logits | 17.0 | 180 ms |
| + gradient checkpointing | **4.8** | 243 ms |
| + bf16 LoRA, encoder checkpointing, tiled MLP | **4.0** | 203 ms |

Batch 1, LoRA, one H200. The first four rows come from the memory sweep (`t1_sweep`, 3 warm-up and
8 measured steps), the last from the long-input run (`t1_long`, 1 warm-up and 2 measured steps).
5,666 tokens is one EngineMT window at 4 samples per token. That is
**26× less memory with the three main changes and 31× with all of them**, and the step is 3× faster
than the released code because eager attention is slow. Liger's fused cross-entropy alone gives
the same memory as the answer-only loss. Liger's other kernels take one window from 4.0 to 3.8 GiB.

### 3.4 Against input length, and a 10-cycle history

| Tokens per input | 1,706 | 2,696 | 3,686 | 4,676 | 5,666 | 10,617 | 15,567 | 50,217 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Released code | 18.5 | 35.4 | 58.7 | 88.6 | 125.7 | OOM | | |
| + SDPA | 9.8 | 14.0 | 18.1 | 22.3 | 26.4 | 47.1 | 67.9 | OOM |
| + answer-only logits | 6.9 | 9.5 | 11.9 | 14.5 | 17.0 | 29.3 | 41.9 | 129.1 |
| + gradient checkpointing | 3.2 | 3.6 | 4.1 | 4.4 | 4.8 | 6.8 | 8.8 | 22.4 |
| + bf16 LoRA compute, encoder checkpointing, tiled MLP | 3.0 | 3.3 | 3.5 | 3.6 | 4.0 | 4.9 | 5.4 | 10.4 |

Peak reserved GiB. 33 channels, 4 samples per token. OOM = out of memory on the 141 GB H200. The
last row is from `t1_long` (1 warm-up and 2 measured steps), the others from `t1_sweep` (3 and 8).
The released code grows quadratically and runs out at 10,617 tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-11-08_h200/figures/memory_10cycle_dark.png">
  <img src="../results/2026-11-08_h200/figures/memory_10cycle_light.png" alt="Peak GPU memory of one training step on a 10-cycle engine history of 50,217 tokens, adding one change per row: released code and SDPA out of memory; answer-only loss 129.1 GiB; gradient checkpointing 22.4 GiB; bf16 LoRA 16.0; encoder checkpointing 14.4; tiled MLP 10.4; expandable_segments 10.3 GiB." width="100%">
</picture>

A **10-cycle engine history** (the reasoning and decision questions, if the whole history is kept)
is 50,217 tokens:

| Setting | Reserved (GiB) | Allocated (GiB) | Step |
|---|---:|---:|---:|
| Released code, + SDPA | out of memory | | |
| + answer-only logits | 129.1 | | 3.2 s |
| SDPA + answer-only logits + gradient checkpointing | 22.4 | 19.7 | 4.2 s |
| + bf16 compute for LoRA | 16.0 | 14.1 | 3.6 s |
| + checkpointing of the time-series encoder | 14.4 | 12.4 | 3.6 s |
| + tiled MLP, 4,096-token chunks | 10.4 | 9.5 | 3.8 s |
| same, with `expandable_segments:True` | **10.3** | 9.5 | 3.8 s |

Every row except 129.1 GiB is from `t1_long` (1 warm-up and 2 measured steps). 22.4 GiB is
exactly an L4's 24 GB, so the three main changes alone are just at the limit; the
other switches bring it well below. The CUDA memory snapshot showed why bf16 LoRA helps: PEFT
casts every LoRA input to fp32 and keeps that copy for the backward pass. Liger's kernels take the
last setting from 10.8 to 8.9 GiB reserved in the November 10 run.

### 3.5 Checks: the switches keep the maths

Each memory change was checked at the same weights and the same input (10,617 tokens), one
forward and backward pass, against rules written before the run (`scripts/check_grads.py`):

| Change | Loss change | Largest gradient change | Rule (loss / gradients) | Result |
|---|---:|---:|---|---|
| Encoder checkpointing | 0 | 0.22% | ≤ 0.01% / ≤ 1% | pass |
| Tiled MLP | 0 | 0.18% | ≤ 0.01% / ≤ 1% | pass |
| bf16 LoRA compute | 0.05% | 1.13% | ≤ 0.5% / ≤ 5% | pass |
| Liger kernels, with all of the above | 0.07% | 1.33% | ≤ 0.5% / ≤ 5% | pass |

Gradient change: relative L2 error of the encoder, projector and LoRA gradients. The first three
rows are from `results/2026-11-08_h200/memory/20261108-074635_t1_parity_grads.csv`, the Liger row
from `results/2026-11-10_h200/memory/20261111-000559_t1_parity_grads.csv` (which repeats the other
three at 0.36%, 0.35% and 1.12%). On a CPU in fp32
the tiled MLP and encoder checkpointing give identical losses and gradients (unit test).

**Do the switches change what is learned?** Two one-epoch runs (10,768 steps, stages 1-2, same
seed and data order, checked by a hash of the sample order at every logged step) differ only in
gradient checkpointing, encoder checkpointing and the tiled MLP. Their loss per 100 steps differs
by 0.13% (median) and 5.4% (largest), and **98.1% of 2,300 test answers are identical**. Peak
memory at batch 8 is **7.2 GiB with the switches and 35.8 GiB without**, so the default training
config fits a 24 GB GPU (`results/2026-11-11_h200`).

Two earlier attempts at this check failed and are kept as negative results
(`results/2026-11-10_h200/curves`):
- A 20-step comparison on one repeated batch drifted after a few optimizer updates.
- A 600-step comparison at batch 1 failed its rule (77% and 70% of steps within 5%, rule 90%).
  A pair of mathematically identical settings failed it too (77%), so at batch 1 rounding alone
  produces that spread and the test cannot separate the two settings. The released arm peaked at
  139.0 GiB on real inputs of up to 5,722 tokens.

### 3.6 Where the time goes

A torch.profiler window on the November 8 training config (60 samples per token, batch 8, fp32
LoRA; `results/2026-11-10_h200/profile`):
- The GPU is busy 71% of the time, with about 6,500 kernels per step.
- Kernel time: 35% matrix multiplies, 29% copies and casts, 19% attention, 15% element-wise.
- Data loading takes 3.6 ms per step.
- bf16 LoRA compute alone raises throughput from **26.5 to 33.8 samples/s**, so the loop is
  limited by the GPU, not by Python overhead.

### 3.7 What it shows, and its limits

- Most of OpenTSLM's memory cost is the training code, not the model. Three standard changes
  bring one window from 125.7 to 4.8 GiB and a whole 10-cycle history from out of memory to
  22.4 GiB; three more switches and an allocator setting bring the history to 10.3 GiB.
- The changes keep the loss and gradients (checked) and what is learned (one-epoch runs).
- **Limits.** All numbers in this section are from an H200: the L4 repeat planned in the proposal is not in the
  repository (issue #7 tracks an L4/H100 profile). Memory is at batch 1; reserved memory depends
  on the allocator. One seed for the one-epoch parity run.

**Files.** `results/2026-11-08_h200/memory` (sweeps and Table 11), `results/2026-11-10_h200/memory`
(the longer ladder, Liger, gradient checks), `configs/memory/*.yaml`, `scripts/memory_sweep.py`,
`scripts/check_grads.py`, `scripts/profile_step.py`, `src/efficient_tslm/models/softprompt.py`,
`src/efficient_tslm/models/tiling.py`, `src/efficient_tslm/profiling/`.

---

## 4. HPML B: channel block-sparse attention

**Question.** Once memory fits, time is the cost of long inputs. At 50k tokens attention is about
two thirds of a training step. Can a mask that skips attention between different channels make
long inputs faster?

### 4.1 The mask

A prompt has a header, one text line plus its series tokens per channel, the question and the
answer. The mask (`attn: flex_channel`):
- each channel's text line and series tokens see the header and their own channel only;
- the header, the question and the answer see everything (causally).

It is built with PyTorch FlexAttention as a `BlockMask` of 128 × 128 blocks, directly from the
token layout (`src/efficient_tslm/models/sparse.py`); decoding uses SDPA, because the answer rows
are dense anyway. Kept blocks at the four lengths tested:

| History steps per cycle | Tokens | Blocks kept | of which full |
|---:|---:|---:|---:|
| 60 | 5,646 | 21.7% | 0% |
| 180 | 15,546 | 8.6% | 1.1% |
| 360 | 30,396 | 5.9% | 1.9% |
| 600 (the whole history) | 50,196 | 5.2% | 2.3% |

`scripts/sparse_layout.py` prints the layout and the kept blocks from the tokenizer alone. The
outputs match SDPA within 7.8e-3 where checked (up to 16k tokens), and the three GPU correctness
tests (G1: forward output and every gradient against masked SDPA) pass.

### 4.2 Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-12-09_h200_sparse/figures/sparse_speedup_dark.png">
  <img src="../results/2026-12-09_h200_sparse/figures/sparse_speedup_light.png" alt="Speed-up of the channel mask against dense attention by tokens per input. Attention kernel, forward plus backward: H200 0.49, 0.89, 1.68, 2.39 times at 5.6k, 15.5k, 30.4k and 50.2k tokens; A100 0.38, 0.43, 0.80, 1.20. Whole training step: H200 0.83, 0.89, 1.19, 1.52; A100 0.79, 0.69, 0.86, 1.07. The pre-set lines were 3 times for the kernel and 1.8 times for the step." width="100%">
</picture>

| Tokens | Kernel, mask vs SDPA, H200 | Step, mask vs dense, H200 | Kernel, A100 | Step, A100 |
|---:|---:|---:|---:|---:|
| 5,646 | 0.49× | 0.83× | 0.38× | 0.79× |
| 15,546 | 0.89× | 0.89× | 0.43× | 0.69× |
| 30,396 | 1.68× | 1.19× | 0.80× | 0.86× |
| 50,196 | **2.39×** | **1.52×** | 1.20× | 1.07× |

Kernel: one forward and backward call at the Llama-3.2-1B shape (32 heads, 8 KV heads, head
dimension 64), bf16, 5 warm-up and 20 timed calls. Step: batch 1, LoRA, the §3 memory switches,
3 warm-up and 5 timed steps, 3 repeats, mask off and on alternating. Peak memory is the same with
and without the mask (allocated 9.55 vs 9.58 GiB, reserved 10.02 GiB for both, at 50k on the H200).

**Verdict by the rules fixed before the GPU runs** (`scripts/sparse_runs/README.md`): the kernel
needed 5× at 50k (gate 3×) and the step 1.8×. Both GPUs fail, so the channel-masked model was not
fine-tuned and its accuracy is not measured.

**What limits the gain** (all measured):
- The kernel times explain the step times: with gradient checkpointing a step is the rest of the
  model plus 16 layers × (attention forward + forward and backward). This predicts the measured
  channel step within 0.6% from 15k tokens up. Attention is 67% of a dense step at 50k, so even
  free attention would give at most 3.06×.
- FlexAttention with a plain causal mask is itself 1.5× slower than SDPA's flash kernel (190 vs
  126 ms at 50k). Against Flex causal the channel mask is 3.6× faster; against SDPA only 2.39×.
- Only 2.3% of the 5.2% kept blocks are full. The rest straddle a channel boundary and are
  masked element by element.
- On the H200 the mask is slower than dense attention below about 20k tokens; on the A100 it is
  still slower at 30k. The H200 gains more than the A100.
- Not tried: aligning each channel to the 128-token block so that every kept block is full;
  FlexAttention tile options.

### 4.3 Inference experiments on the A100

From `results/2026-12-07_a100` (exploratory, small samples):
- A dense model trained on full histories (1,485 of 1,500 planned steps within its 200-minute
  budget, 10.46 GiB peak) scores 34.0% on stage 3 and ROUGE-L 0.5452 on stage 4 (300 questions per
  stage).
- Dropping seven of every eight series patches at inference (12 questions per stage) keeps the
  same stage-3 answers and makes generation 6.98× faster on stage 3 and 2.65× on stage 4. Keeping
  only the text is 15.83× faster on stage 3, but stage-4 ROUGE-L falls from 0.5635 to 0.2968.

**Files.** `results/2026-12-09_h200_sparse` (H200), `results/2026-12-07_a100/performance` (A100),
`scripts/sparse_runs/README.md` (how to run everything, with the rules), `scripts/sparse_bench.py`,
`scripts/sparse_gate.py`, `scripts/sparse_layout.py`, `src/efficient_tslm/models/sparse.py`,
`src/efficient_tslm/profiling/attention_bench.py`, configs `sp_lora_p4_history.yaml` (dense) and
`sp_lora_p4_history_channel.yaml` (mask).

---

## 5. Other HPML measurements you can use

### 5.1 Quantization (Technique 3)

On the level-bypass model of §8 (seed 0, 4 epochs, accuracy 0.877), which reads the series,
scored on all 3,362 test questions and paired with the same model unquantized
(`results/2026-12-09_quantization`). The rounding is simulated (values are rounded and turned back
into bf16), so these are accuracy numbers only, not memory or latency.

| Rounded | Bits | Points lost [95% CI] | Verdict (1-point line, fixed before) |
|---|---:|---|---|
| Decoder weights, LoRA merged, one scale per row | 8 | −0.1 [−0.4, +0.2] | no loss |
| Decoder weights, one scale per 128 inputs | 4 | 1.1 [0.4, 1.8] | unclear |
| Time-series tokens | 4 | 0.3 [−0.2, +0.9] | no loss |
| Time-series tokens | 2 | **14.3** [12.6, 15.9] | loss |
| Time-series tokens, released model (reads the series less) | 2 | 0.0 [−0.9, +0.9] | no loss |
| All input tokens, one scale | 8 | 0.7 [0.2, 1.3] | unclear |
| All input tokens, one scale | 4 | **85.4** [84.2, 86.6] | loss: 94% of answers are not an option |
| All input tokens, separate series and text scales | 4 | 2.1 [1.2, 3.0] | loss |

- The same 2-bit tokens cost the reading model 14.3 points and the released model nothing:
  compressing tokens looks free when the model does not use them.
- The series tokens span 6.4 times the range of the text embeddings. With one 4-bit scale the text
  falls on at most three levels and the model stops answering. **Time-series tokens need their own
  scale at 4 bits**, as image tokens do in vision-language models; at 8 bits one scale costs under
  a point.

The same token quantization on three November models that do not read the series for perception
(`results/2026-11-18_h200`) loses nothing down to 2 bits; the difference between the models only
appears at 1 bit.

### 5.2 Wavelet denoising (Technique 2): no measurable effect

At 60 samples per token (330 instead of 4,950 series tokens), wavelet soft-thresholding before the
patches changed nothing measurable: understanding −0.3 ROUGE-L points (95% CI −1.3 to +0.6),
perception and reasoning McNemar p = 0.77 and 0.38 (one seed, 0.46 epoch,
`results/2026-11-08_h200/train`). §6 explains why: those models did not use the series tokens at
all, so no change to the tokens could show.

### 5.3 Serving check

`scripts/merge_lora.py` writes the fine-tuned language model as a Hugging Face folder,
`scripts/export_embeds.py` builds test prompts as input embeddings and `scripts/bench_latency.py`
sends them to an SGLang server. On 700 test questions SGLang 0.5.23 and PyTorch chose the same
option on 99.2% of the closed questions and scored ROUGE-L 0.630 against 0.624 on the open ones
(`results/2026-11-10_h200/serving`). Latency per format was not measured.

---

## 6. IBM: does the model read the series?

The mentor's question: a TSLM for industrial assets is only useful if its answers come from the
sensor data. We checked this for every model with controls, and found that the released recipe
does not read the series.

### 6.1 The answers come from the statistics text

OpenTSLM's prompt puts "…, it has mean 0.1234 and std 0.5678:" before each channel's series. A
full-epoch model (60 samples per token, all four stages, 14,402 steps) beats a question-only model,
so it uses the input, but replacing only the series with another record's changes almost nothing,
while replacing the series and the text costs 22 points on perception
(`results/2026-11-10_h200`, `scripts/evaluate.py --signal-from`):

| Stage | Series and statistics text replaced | Series only replaced | Answers unchanged, series only |
|---|---|---|---:|
| Understanding (ROUGE-L) | −0.154 [−0.171, −0.136] | −0.001 [−0.005, +0.002] | 92.5% |
| Perception (accuracy, points) | −22.0 [−23.6, −20.4] | −0.18 [−0.37, 0.00] | 99.2% |
| Reasoning (accuracy, points) | −4.8 [−22.7, +12.4] | −0.11 [−0.30, 0.00] | 99.6% |
| Decision (ROUGE-L) | −0.017 [−0.039, +0.001] | −0.002 [−0.007, +0.003] | 91.3% |

95% intervals resample groups of questions that share a signal. Scores of that model on the
clean test split: understanding ROUGE-L 0.694, perception 75.6% (most frequent option 66.0%),
reasoning 34.0% (most frequent 34.6%), decision ROUGE-L 0.603.

The statistics decide the label: a gradient-boosted classifier on the 66 numbers the prompt states
gets 84-97% on six of the seven perception question types (the model: 73-87%), and adding the
waveform does not improve it (`scripts/analysis/label_ceiling.py`).

### 6.2 Why the encoder stops passing on the series

After training, the encoder and projector emit the same vector whatever the input
(`scripts/analysis/encoder_probe.py`):

| Encoder + projector | Token change when the window is replaced | Cosine between two windows |
|---|---:|---:|
| Freshly initialised | 0.44 | 0.87 |
| Fine-tuned model above | 0.0003 | 1.0000 |
| OpenTSLM's released encoders (two curriculum stages) | 0.22 and 0.19 | 0.92 and 0.97 |

**Cause: the position embedding.** The released encoder adds a position embedding drawn with
standard deviation 1.0 to patch content of about 0.57, so 77% of the variance at the encoder's
input is the position. With `model.pos_init_std: 0.02` and nothing else changed, the token change
at step 5,000 is 0.71 instead of 0.03, and 0.79 instead of 0.0003 after a full run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-11-18_h200/figures/position_ablation_dark.png">
  <img src="../results/2026-11-18_h200/figures/position_ablation_light.png" alt="Token change when the series is replaced, over training, with the default prompt: with the position embedding started at standard deviation 1.0 it falls from 0.24 to 0.03 within 5,000 steps; started at 0.02 it stays between 0.5 and 0.8." width="100%">
</picture>

Also found (`results/2026-11-11_h200`): without the statistics text and the per-window z-scoring,
the encoder stays alive and the model reads the series for descriptions (a series swap costs 0.105 ROUGE-L and changes 51% of
the answers); training the encoder alone first makes the collapse faster, not slower.

### 6.3 Where the series is lost: eleven models

Eleven models (ten trained on November 18, plus the model above), each evaluated normally and with
only the series replaced. Rule fixed before the runs: a model reads the series on perception if
the swap changes at least 20% of its answers (`results/2026-11-18_h200`).

| Model | Statistics text | Token change at the end | Perception accuracy | Perception answers changed by the swap | Understanding ROUGE-L lost to the swap |
|---|---|---:|---:|---:|---|
| Default prompt | always | 0.0003 | 76.1% | 0.8% | −0.001 [−0.004, +0.002] |
| Values as stored | always | 0.56 | 75.8% | 2.3% | 0.013 [0.002, 0.025] |
| Position embedding std 0.02 | always | 0.79 | 76.3% | 1.8% | 0.041 [0.027, 0.056] |
| Text hidden for half the samples | half | 0.66 | 64.5% | 3.5% | 0.066 [0.046, 0.087] |
| Another sample's text for half | half wrong | 0.54 | 63.8% | 0.9% | 0.084 [0.061, 0.108] |
| No text | none | 0.63 | 63.8% | 1.4% | 0.105 [0.082, 0.129] |
| No text, stage 2 only, 3 epochs | none | 0.73 | 63.1% | 4.1% | not trained |
| The same with LoRA rank 64 | none | 0.003 | 63.3% | 0.0% | not trained |
| No text, tokens at norm 0.92 | none | 0.85 | 63.7% | 0.3% | 0.064 [0.042, 0.085] |
| OpenTSLM-Flamingo, one media marker | always | 0.018 (latents) | 73.2% | 0.0% | 0.000 |
| OpenTSLM-Flamingo, released prompt | always | 0.099 (latents) | 72.3% | 0.7% | 0.020 [0.009, 0.032] |

**No model passes the rule.** Perception accuracy has two levels: 72-76% when the statistics text
is in the prompt (all of it from the text), and the most frequent option otherwise.

Inside the language model (`scripts/analysis/attention_flow.py`): an untrained model puts up to
45-49% of the answer position's attention on the series tokens; every trained model puts 1-9%
there. Each channel's mean can still be read off its own positions in every layer, but it is not
carried to the answer position. Rescaling the series tokens to the norm of text embeddings changes
nothing. OpenTSLM-Flamingo is no better: its cross-attention gates stay closed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-11-18_h200/figures/attention_flow_dark.png">
  <img src="../results/2026-11-18_h200/figures/attention_flow_light.png" alt="Left: share of the answer position's attention on the time-series tokens per decoder layer; the untrained model peaks at 45%, trained models stay between 0.1% and 6%. Right: accuracy of a linear probe for the answer at the answer position per layer." width="100%">
</picture>

**What this meant for the project.** Accuracy changes caused by the tokens (Technique 2, token
quantization) cannot show on perception questions until the model reads the series. That is why
the IBM track built questions that need the series (§7.2) and changed the model (§8, §9).

---

## 7. IBM: dataset and evaluation fixes

### 7.1 A clean split

The released EngineMT-QA test set leaks: **28,317 of its 42,477 QA pairs (66.7%) also appear
verbatim in the training set** (reported upstream as ITFormer issue #34). There are no engine ids,
so `scripts/make_clean_split.py` groups windows into connected components (10-cycle histories link
windows together) and puts whole components on one side.

| | Train pairs | Test pairs | Windows on both sides |
|---|---:|---:|---:|
| Released | 101,565 | 42,477 | 3,223 |
| **Clean split v1** (`data/splits/clean_v1.json`) | 115,221 | 28,821 | **0** |

Clean test pairs by stage: 12,424 understanding, 10,871 perception, 3,684 reasoning, 1,842
decision. Filtering only the released test set would leave no reasoning or decision questions,
because every 10-cycle history shares windows with training.

### 7.2 Questions whose answers are computed from the series

EngineMT-QA's perception and reasoning labels can be predicted from where in a recording a window
lies: gradient-boosted trees on channel means get 0.968 on "faulty components" with random folds,
but 0.240 with contiguous folds (majority 0.291). So those labels cannot show whether a model reads
the series.

`scripts/make_computed_questions.py` (with `src/efficient_tslm/data/computed.py`) writes three
types of four- or three-option questions about one 600-step window:

| Type | Question | Chance |
|---|---|---:|
| `level` | which of four ranges the mean of one channel falls in (quartiles over training windows) | 0.25 |
| `highest` | which of four channels has the highest mean | 0.25 |
| `change` | whether one channel's mean falls, stays or rises from the first to the second half | 0.33 |

Design choices: near-duplicate channels (window means correlated above 0.95) are asked about
through one representative; answers too close to call are dropped; answers are balanced so the
question text does not hint at them; the test windows come from **engines not seen in training**
(split by engine block). Because a channel's level can be guessed from the other channels (the
operating condition moves them together), part of the training questions have one channel shifted
by a constant, with the answer recomputed. 27,796 training and 3,362 test questions; pooled chance
0.279.

### 7.3 Rules fixed before the runs, and controls

Every computed-question GPU run has its pass/fail rules committed in
`configs/eval/computed_rules.yaml` **before** the run, and each change to a rule records the time
and which results were known then. One departure: the rules ran the 1B residual arm (fix 2) only
if the CPU stand-in did not say "does not work"; it did, and the arm was run anyway on request
(§9.1). `src/efficient_tslm/eval/computed.py` and `eval/attention.py`
apply them:

| Check | What it tests |
|---|---|
| R1 | a question-only model stays at chance (the question does not leak the answer) |
| R3 | with another window's series, the answer follows the new series |
| A1 | attention on the series tokens at the answer position, trained vs untrained |
| A2 | accuracy falls to chance when no text position may attend to a series token, with a text-masking control |
| Asked-channel mask | accuracy lost when only the asked channel's series tokens are masked; a run "reads" the asked channel if this is at least 0.10 |
| Shifted series | does the answer follow? Near shift (one range, as in training); kinds never seen in training: **far** (two or three ranges), scale by 0.25-4, lowering the top channel of a "highest" question |
| Fix checks | far shift followed ≥ 0.45 and "highest" accuracy ≥ 0.45 |
| Paired comparison (`gpu_comparison`) | B minus A per question with 95% bootstrap intervals: "works", "does not work" or "unclear" |
| Convergence (8-epoch runs) | the training loss fell by at most 0.02 over the last six tenths of the steps |

Every evaluation also reports the most-frequent-option and question-only baselines.

### 7.4 Two bugs in the released training path, fixed

1. Prompt pieces are tokenized with padding and then cut to their length from the left, which
   assumes right padding. The public Llama-3.2-1B tokenizer pads on the left, so the model received
   padding instead of most of the prompt. We force right padding. The misplaced padding also made
   SDPA build a full attention mask; all memory numbers were measured after the fix.
2. The released loss appends each answer, starting with BOS, after the padded prompt, so the model
   never learns to continue a prompt that ends in "Answer:". Training runs use `layout: packed`
   (each answer right after its own prompt); memory runs keep the released layout.

### 7.5 How the IBM-track model differs from released OpenTSLM

| | Released OpenTSLM (SoftPrompt) | Computed-question runs |
|---|---|---|
| Scaling of a series | each series z-scored on its own | values as stored (`normalize: none`; EngineMT-QA is already standardised over the dataset) |
| Text before each series | "…, it has mean … and std …:" | "Channel 12:" only (`stats_text: false`) |
| Samples per token | 4 | 60 |
| Position embedding at the start | standard normal | std 0.02 (`pos_init_std`) |
| Encoder, projector | as released | as released, plus the level bypass (§8) |
| Loss and layout | all tokens; answer after the padded prompt | answer tokens only; answer right after its prompt |

---

## 8. IBM: level bypass (fix 1)

### 8.1 The idea

Without the statistics text, nothing tells the model how large a signal is: the bias-free patch
embedding followed by a LayerNorm keeps the shape of a patch and drops its scale (a channel times
2 changes its tokens by 3%). The **level bypass** (`model.level_bypass`, `models/bypass.py`) adds
each patch's mean and standard deviation, standardised with training statistics, through one linear
layer to the patch's token, after the projector. The linear layer starts at zero, so the model
starts identical to the model without it, and a released encoder checkpoint still loads. Where to
add it was compared first (`scripts/analysis/computed_diagnose.py --placement`):

| Bypass enters | Token change when a channel is doubled | Patch mean read from its token (R²) | Patch std (R²) |
|---|---:|---:|---:|
| nowhere | 0.03 | 0.81 | 0.41 |
| after the patch embedding | 0.31 | 0.9998 | 0.997 |
| after the encoder's LayerNorm | 0.32 | 0.9998 | 0.995 |
| **after the projector** | 0.56 | 1.0 | 1.0 |

Configs: `sp_computed_qa.yaml` (encoder as released) and `sp_computed_qa_bypass.yaml` (with the
bypass); nothing else differs.

### 8.2 Four epochs, seed 0

Llama-3.2-1B, LoRA, 4 epochs, final checkpoint (`results/2026-12-09_computed_gpu`):

| | Encoder as released | + level bypass |
|---|---:|---:|
| Accuracy (chance 0.279) | 0.488 | **0.877** |
| Level / highest / change (chance 0.25 / 0.25 / 0.33) | 0.632 / 0.244 / 0.544 | 0.870 / 0.909 / 0.856 |
| Swapped series: answer follows it / keeps the old answer | 0.524 / 0.177 | 0.880 / 0.040 |
| Far shift (never in training): answer follows | 0.268 | **0.468** |
| Accuracy lost when only the asked channel is masked | 0.018 | **0.288** |
| Fix checks | fail | **pass** |

The question-only model scores 0.281. By the paired rule **the bypass works**: far shift followed
+0.200 [+0.172, +0.230], asked-channel mask cost +0.270 [+0.250, +0.291].

### 8.3 A second seed at 4 epochs: the arms swapped

The same pair with `train.seed=1` (`results/2026-12-09_replicate_mix`): the encoder as released
read the asked channel (mask cost 0.217, accuracy 0.751) and the bypass hardly did (0.042, 0.643).
By its rule the gain did not replicate. By the convergence check later fixed for the 8-epoch runs
(loss fall over the last six tenths ≤ 0.02) none of these runs had converged, and bypass seed 0 had
broken away from the others only after about 60% of its steps, so 4 epochs could simply be too
short. A bypass trained with mixed windows (half of its samples take every channel not asked about
from another window) reached 0.432.

### 8.4 Eight epochs, seeds 0 and 1

Both arms, both seeds, 8 epochs (27,792 steps), with the rules (`long_runs`, PR #17) committed
before the runs (`results/2026-12-09_long_runs`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/2026-12-09_long_runs/figures/fix1_bypass_dark.png">
  <img src="../results/2026-12-09_long_runs/figures/fix1_bypass_light.png" alt="Three panels comparing the same model trained for 8 epochs with and without the level bypass, seeds 0 and 1. Accuracy: 0.694 to 0.980 and 0.719 to 0.955 (chance 0.279). Share of answers that follow a shift never seen in training: 0.211 to 0.968 and 0.230 to 0.738 (pass line 0.45). Accuracy lost when only the asked channel is masked: 0.106 to 0.364 and 0.099 to 0.373 (0.10 or more means the model reads it)." width="100%">
</picture>

| | Released, seed 0 | Bypass, seed 0 | Released, seed 1 | Bypass, seed 1 |
|---|---:|---:|---:|---:|
| Accuracy (chance 0.279) | 0.694 | **0.980** | 0.719 | **0.955** |
| Far shift followed (never in training) | 0.211 | **0.968** | 0.230 | **0.738** |
| … moves the full two ranges | 0.243 | **0.975** | 0.266 | **0.812** |
| Accuracy lost when only the asked channel is masked | 0.106 | **0.364** | 0.099 | **0.373** |
| A1: attention on series tokens, trained vs untrained | 0.053 vs 0.177 | 0.066 vs 0.177 | 0.651 vs 0.118 | 0.167 vs 0.118 |
| Main verdict (R1, R3, A1, A2) | fail (A1) | fail (A1) | pass | pass |
| Fix checks | fail | **pass** | fail | **pass** |
| Converged (loss fall over the last six tenths ≤ 0.02) | no (0.151) | no (0.243) | no (0.130) | no (0.311) |

Paired, bypass minus released, 95% intervals:

| Seed | Far shift followed | Asked-channel mask cost | Verdict |
|---|---|---|---|
| 0 | +0.756 [+0.731, +0.780] | +0.259 [+0.237, +0.280] | works |
| 1 | +0.508 [+0.478, +0.538] | +0.274 [+0.253, +0.295] | works |

**Formal verdicts, by the rules set before the runs:**
- **Seed 1 is left out:** its released run neither reads the asked channel (0.099, below 0.10) nor
  has converged.
- **Fix 1 on seeds 0 and 1: too few seeds.** Seed 0 alone says **works**.
- **4 epochs were too short:** released seed 0 reads the asked channel at 8 epochs but not at 4
  (0.018 → 0.106).
- Training loss as a sign of reading: too few runs on one side.

**What it shows.** With the bypass, Llama-3.2-1B answers from the channel it is asked about and
follows a level it never saw in training, with both seeds; without it, the model stays near 0.7
and does not follow the shift. Change questions hardly use the asked channel in any arm (mask cost
0.027 or less); the gain is in level and highest questions.

**Limits.** Two seeds, and formally only seed 0 counts. No run passed the convergence check, so
accuracy may still change with longer training. The plan also had more seeds, 16-epoch re-runs,
DeepStack and mixed windows; it was cut to free the GPUs, each time before the result the change
could affect (listed with commit times in `results/2026-12-09_long_runs/README.md`). One GPU type.

---

## 9. IBM: operating-condition residual (fix 2) and other attempts

### 9.1 Fix 2: operating-condition residual

Each token also carries the mean and std of its patch's residual against a small model that
predicts every channel from the four flight-condition channels (fit on training windows only;
`scripts/fit_condition_model.py`, config `sp_computed_qa_residual.yaml`). On Llama-3.2-1B at 4
epochs, on top of the bypass (`results/2026-12-09_computed_gpu`):

- Accuracy **0.931** (level 0.958, highest 0.943, change 0.894); far shift followed 0.726, +0.257
  [+0.226, +0.290] over the bypass alone; the full two-range move 0.807 against 0.537.
- But the model does not rely more on the asked channel: masking it costs no more than with the
  bypass (−0.014 [−0.032, +0.004]), attention on it falls (−0.009), and with the four channels of a
  "highest" question hidden it still answers 0.629 of them (bypass 0.396). It infers more from the
  other channels.
- **Verdict by the pre-set rule: unclear.** The CPU stand-in had said "does not work" (far shift
  −0.067 [−0.093, −0.040]), and by the rules the 1B arm should then not have run; it was run
  anyway on request, and its result does not change the stand-in verdict. A shifted channel stands out in its residual, so part of the gain may
  come from the residual's size rather than the level. One seed, 4 epochs.

### 9.2 Other attempts

| Attempt | Result | Where |
|---|---|---|
| Mixed windows (bypass; half the samples take the channels not asked about from another window) | 0.432 accuracy at 4 epochs | `results/2026-12-09_replicate_mix` |
| Rotation bypass (bounded features instead of the linear bypass) | pre-check says no: a far shift lengthens the bypass vector by a median of only 21% (1.13×, rule 1.5×), so the arm was not trained | `results/2026-12-09_rotation_precheck` |
| DeepStack for series tokens (encoder layers 1, 3, 5 added to decoder layers 0, 1, 2, as Qwen3-VL does for vision; 793,344 parameters) | code and tests only, not trained: the 8-epoch plan was cut | PR #17 |
| Cycle checkpoint (A100): stage 3 trained on the first 60 samples of each of the ten cycles, one patch per cycle (`sp_stage3_cycle.yaml`) | 26.66% with its own series against 31.00% with another record's: −4.34 points [−15.23, +6.36]; masking whole channels changes choices more than masking single cycle tokens | `results/2026-12-07_a100` |

### 9.3 The CPU stand-in

Before the GPU runs, the same checks ran on a 4-layer Llama trained from random weights on a CPU
(`results/2026-12-08_computed_qa_cpu`). With the bypass and shifted training questions the main
verdict passed, but the far-shift check failed (0.183 against 0.45). It was useful to debug the
rules; on fix 2 it disagreed with the 1B model.

---

## 10. Where everything is

### 10.1 Results folders

Each folder has the raw outputs (metrics, predictions, configs, environment, logs); the newer ones
have their own README. The full index with one line per folder is [`results/README.md`](../results/README.md).

| Folder | GPU | Track | What |
|---|---|---|---|
| `results/2026-11-08_h200` | H200 | HPML A | memory sweeps, Table 11, profiles, accuracy preview, wavelet arm |
| `results/2026-11-10_h200` | H200 | HPML A, IBM | gradient checks, Liger, loss curves, profile, full-epoch model, series swap, encoder probe, serving check |
| `results/2026-11-11_h200` | H200 | IBM, HPML A | 2 × 2 collapse experiment, one-epoch parity runs |
| `results/2026-11-18_h200` | H200 | IBM | eleven models, attention flow, Flamingo, token quantization |
| `results/2026-12-07_a100` | A100 | HPML B, IBM | sparse timing, full-history inference, cycle checkpoint, channel masks |
| `results/2026-12-08_computed_qa_cpu` | CPU | IBM | stand-in for the computed questions |
| `results/2026-12-09_computed_gpu` | H200 | IBM | fix 1 and fix 2, 4 epochs, seed 0 |
| `results/2026-12-09_h200_sparse` | H200 | HPML B | kernel and step timing, gate |
| `results/2026-12-09_quantization` | H200 | HPML | weight and token quantization of the bypass model |
| `results/2026-12-09_rotation_precheck` | H200 | IBM | rotation pre-check |
| `results/2026-12-09_replicate_mix` | H200 | IBM | seed 1 at 4 epochs, mixed windows |
| `results/2026-12-09_long_runs` | H200 | IBM | fix 1, 8 epochs, seeds 0 and 1 |

Checkpoints are not in the repository.

### 10.2 Code

| Piece | File |
|---|---|
| Model with all switches | `src/efficient_tslm/models/softprompt.py` (`EfficientSoftPrompt`) |
| Tiled MLP | `src/efficient_tslm/models/tiling.py` |
| Channel block-sparse mask | `src/efficient_tslm/models/sparse.py` |
| Level bypass, condition residual | `src/efficient_tslm/models/bypass.py` |
| OpenTSLM-Flamingo wrapper | `src/efficient_tslm/models/flamingo.py` |
| EngineMT-QA reader, clean split, denoising | `src/efficient_tslm/data/enginemt.py`, `splits.py`, `denoise.py` |
| Computed questions | `src/efficient_tslm/data/computed.py`, `scripts/make_computed_questions.py` |
| Metrics, paired tests, probes, attention checks | `src/efficient_tslm/eval/` |
| Memory and step-time measurement | `src/efficient_tslm/profiling/`, `scripts/memory_sweep.py`, `scripts/profile_step.py` |
| Training, evaluation | `scripts/train.py`, `scripts/evaluate.py`, `scripts/evaluate_computed.py` |
| Sparse-attention runs | `scripts/sparse_runs/` (README inside), `scripts/sparse_bench.py` |
| Analyses (signal use, probes, attention flow, Flamingo) | `scripts/analysis/` |
| Figures | `scripts/readme_figures.py` (`make figures`) |

### 10.3 Configs

| Config | Run |
|---|---|
| `configs/memory/paper_table11.yaml` | OpenTSLM Table 11 |
| `configs/memory/t1_sweep.yaml`, `t1_long.yaml`, `t1_parity.yaml` | memory ladder, long inputs, gradient checks |
| `configs/train/base.yaml` | defaults for every training run |
| `sp_lora_p60.yaml`, `sp_lora_p60_wavelet.yaml`, `question_only.yaml` | Technique 2 arms and the question-only control |
| `sp_lora_p60_notext.yaml`, `_textdrop`, `_textmismatch`, `_text_raw`, `_pos002`, `_notext_norm` | prompt and encoder variants of §6.3 |
| `flamingo.yaml` | OpenTSLM-Flamingo |
| `sp_lora_p4.yaml`, `sp_lora_p4_history.yaml`, `sp_lora_p4_history_channel.yaml` | 4 samples per token; full history dense and with the channel mask |
| `sp_computed_qa.yaml`, `_bypass`, `_bypass_mix`, `_residual` | computed questions: released, fix 1, mixed windows, fix 2 |
| `sp_stage3_cycle.yaml`, `sp_encoder_only_p60.yaml` | cycle checkpoint (A100); encoder-only fine-tuning |
| `configs/train/cookbook/r0_fixed_tslm.yaml` … `r10_sparse.yaml`, `final.yaml`, `configs/memory/cookbook_parity.yaml` | the fix 1 model with the memory optimizations added one at a time, for a 24 GB GPU ([cookbook](cookbook/README.md)) |
| `configs/eval/computed_rules.yaml` | every pre-set rule of the IBM track |

---

## 11. Limits and open items

Say these in the report; the course asks to state limitations explicitly.

| Item | State |
|---|---|
| Before/after on an L4 | not done; memory was measured on an H200, timing on an H200 and an A100 (issue #7) |
| Seeds | accuracy runs have one seed, except fix 1 (two seeds at 4 and at 8 epochs); timings are repeated within one run |
| Convergence | no run trained with the series passed the 8-epoch convergence check (loss fall over the last six tenths ≤ 0.02), at 4 or 8 epochs; only the question-only control, whose loss is flat, would. By the weaker 4-epoch measure (last tenth within 0.01 of the tenth before) the released seed-0 and mixed-window runs pass |
| Sparse attention | the pre-set speed lines were not met, so the channel-masked model was not fine-tuned; no accuracy number for it |
| Perception questions | no model reads the series for EngineMT-QA perception (§6.3); accuracy there comes from the statistics text |
| Technique 2 (fewer tokens, wavelet) | fewer tokens is what saves memory; the wavelet arm shows no difference, on models that did not read the series |
| Quantization | simulated rounding: accuracy only, no memory or latency; Jetson projection not done |
| LoRA against encoder-only fine-tuning | config exists (`sp_encoder_only_p60.yaml`); no result in the repository |
| Datasets beyond EngineMT-QA | SenTSR-Bench and CWRU loaders were not merged (PR #6); the mentor's three scenarios were not used |
| DeepStack | code only (PR #17) |

---

## 12. Figures

Each figure has a light and a dark version (`_dark.png`).

| Figure | File |
|---|---|
| Diagram: the model and where each change acts | `assets/diagrams/architecture_light.png` |
| Diagram: what the language model reads, and why the length matters | `assets/diagrams/tokens_light.png` |
| Diagram: what each memory change removes | `assets/diagrams/memory_light.png` |
| Diagram: the channel block-sparse mask | `assets/diagrams/sparse_mask_light.png` |
| Diagram: why the series was not read, and the two fixes | `assets/diagrams/ibm_light.png` |
| Diagram: the data and evaluation fixes | `assets/diagrams/data_light.png` |
| Memory, one window | `results/2026-11-08_h200/figures/memory_window_light.png` |
| Memory, 10-cycle history | `results/2026-11-08_h200/figures/memory_10cycle_light.png` |
| Memory against input length | `results/2026-11-08_h200/figures/memory_vs_tokens_light.png` |
| Sparse attention speed-up | `results/2026-12-09_h200_sparse/figures/sparse_speedup_light.png` |
| Accuracy preview, wavelet | `results/2026-11-08_h200/figures/accuracy_effects_light.png` |
| Encoder collapse over training | `results/2026-11-11_h200/figures/token_change_light.png` |
| Series swap per model | `results/2026-11-11_h200/figures/series_swap_light.png` |
| Position embedding fix | `results/2026-11-18_h200/figures/position_ablation_light.png` |
| Attention flow and answer probe | `results/2026-11-18_h200/figures/attention_flow_light.png` |
| Fix 1, 8 epochs, with and without the bypass | `results/2026-12-09_long_runs/figures/fix1_bypass_light.png` |
| Memory at batch 8 on an RTX 3090, one optimization at a time (Dec 15) | `results/2026-12-15_cookbook_ladder/figures/ladder_3090_light.png` |
| Accuracy change against r0 with 95% intervals (Dec 17) | `results/2026-12-17_accuracy_intervals/figures/harm_intervals_light.png` |
| The final r6 model: accuracy by epoch and with the series hidden (Dec 17) | `results/2026-12-17_modal_r6_acceptance/final-epoch-14/figures/r6_final_light.png` |

`python scripts/readme_figures.py` redraws the charts from the result files and
`python scripts/readme_diagrams.py` the diagrams (`--only` for some, in both).

---

## 13. Repository history

Pull requests in order (GitHub user in brackets). Commit history and the individual contribution
statements document who did what; each member writes their own statement.

| PR | Merged (UTC) | Content |
|---|---|---|
| #1 | Nov 8 | Project scaffold: SoftPrompt baseline, memory sweep, data pipeline, clean split (bowenwan6) |
| #2, #3, #4 | Nov 8 | First H200 results (memory down to 10.4 GiB on 10-cycle inputs), training fixes, README figures and badges (bowenwan6) |
| #5 | Nov 18 | Does the model read the series? Swap test, encoder probe, prompt fix, Technique 1 checks (bowenwan6) |
| #6 | closed Dec 9, not merged | SenTSR-Bench and CWRU data loaders (ml7523) |
| #8 | Nov 19 | Where the series is lost: position embedding, attention flow, Flamingo (bowenwan6) |
| #9, #10 | Dec 6 | Technique 4: channel block-sparse attention; GPU runbook and gate (bowenwan6) |
| #11 | Dec 8 | A100 inference experiments, sparse timing and channel sensitivity (GEOFFREY0827) |
| #12, #13 | Dec 9 | Computed questions, level bypass, condition residual, CPU stand-in (bowenwan6) |
| #14, #15, #16 | Dec 9 | Fix 1 and fix 2 on Llama-3.2-1B; H200 sparse timing; quantization and replicate code (bowenwan6) |
| #17 | Dec 9 | DeepStack code and the 8-epoch rules (bowenwan6) |
| #18 | closed, superseded by #19 | seed 1 and mixed windows at 4 epochs (bowenwan6) |
| #19 | Dec 9 | fix 1 at 8 epochs, seeds 0 and 1 (bowenwan6) |
| #20, #21, #22 | Dec 9 | This project record, the README architecture and token diagrams (bowenwan6) |
| #23 | Dec 14 | Small-GPU cookbook: the guide, rung configs r0–r10 and `final`, the convergence and rung-table scripts (bowenwan6) |
| #25 | Dec 16 | Hygon one-component ablations and inference screening; the Dec 14–15 RTX 3090 and RTX A4000 reverse ablations (yuxin0923) |
| #26 | Dec 16 | Hygon follow-up: fused loss, Liger, sparse mask, inference with merged LoRA, fix 1 for 8 epochs on official v3 (yuxin0923) |
| #28 | Dec 17 | Cumulative r0–r9 ladder on RTX 3090 and RTX A4000 (ml7523) |
| #29, #30 | Dec 17 | r6 trained for 15 epochs on one A10G (Modal): attention and masking checks, official-v3 inference, final epoch 14 (yuxin0923) |
| #24, #31 | Dec 18 | Cookbook forward-ablation runners; the Modal r6 training scripts (ml7523) |
| #32 | Dec 18 | Profiler trace summary: the busy window ends at the latest GPU event, across streams (GEOFFREY0827) |
| #33 | closed Dec 18, not merged | accuracy intervals, superseded by #34 (Dalanyooo) |
| #34 | Dec 18 | Accuracy intervals across seeds and across questions (Dalanyooo) |
| #27 | Dec 18 | Two architecture figures matching the report's Fig. 1 (Dalanyooo) |
| #35 | Dec 18 | README rewritten around the report (series repair first), with the December 14–17 results, a redrawn architecture diagram and three new charts; duplicate notes removed (bowenwan6) |
| #36 | Dec 18 | MIT license and `requirements.txt` (Dalanyooo) |
| #37 | closed Dec 18, not merged | final presentation slides, superseded by #38 (Dalanyooo) |
| #38 | Dec 18 | Final presentation slides in `deliverables/` (Dalanyooo) |

Branches not merged: `yhr_ts` (GEOFFREY0827: hooks and a modality-ablation analysis under
`src/efficient_tslm/interp`), `dataset` (the mentor's three diagnosis scenarios).

---

## 14. Glossary

| Term | Meaning |
|---|---|
| TSLM | time-series language model: a language model that reads sensor series as tokens |
| SoftPrompt | OpenTSLM's design: series tokens are placed in the prompt next to the text |
| Patch, samples per token | a run of consecutive samples of one channel that becomes one token (4 or 60 samples) |
| Window, 10-cycle history | one 600-step × 33-channel engine recording; ten consecutive windows |
| SDPA | PyTorch's scaled-dot-product attention, which runs a fused (flash or memory-efficient) kernel |
| Answer-only logits | computing the 128k-way output only at answer positions, where the loss is |
| Gradient checkpointing | not storing activations; recomputing them during the backward pass |
| LoRA | low-rank adapters trained on top of frozen weights |
| Reserved / allocated memory | memory held by PyTorch's allocator / memory used by live tensors |
| FlexAttention, BlockMask | PyTorch attention with a programmable mask; the mask is stored per 128 × 128 block |
| Kept / full block | a block that is computed at all / computed without an element-wise mask |
| Statistics text | the "mean …, std …" text OpenTSLM writes before each series |
| Token change | how much the series tokens change when the input window is replaced (near 0: the encoder ignores its input) |
| Series swap | evaluating with another record's series; if answers do not change, the model does not read the series |
| Asked-channel mask cost | accuracy lost when only the series tokens of the channel the question asks about are hidden |
| Far shift | a constant added to the asked channel that moves its level two or three ranges, never seen in training |
| Level bypass (fix 1) | each patch's mean and std added to its token through one linear layer |
| Condition residual (fix 2) | each patch's deviation from what the flight conditions predict, added the same way |
| Paired bootstrap | resampling questions (or groups of questions sharing a signal) to get a 95% interval for a difference |

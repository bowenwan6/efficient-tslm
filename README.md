<div align="center">

# Efficient Fine-Tuning and Edge Quantization of a Time-Series Language Model

**Industrial sensor data · fine-tuning on one 24 GB GPU · channel block-sparse attention · a model that reads the series**

[![CI](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml/badge.svg)](https://github.com/bowenwan6/efficient-tslm/actions/workflows/ci.yml)
[![Python 3.10+](assets/badges/python.svg)](pyproject.toml)
[![PyTorch 2.9](assets/badges/pytorch.svg)](https://pytorch.org)
[![Transformers 4.57](assets/badges/transformers.svg)](https://github.com/huggingface/transformers)
[![SGLang for serving](assets/badges/sglang.svg)](https://github.com/sgl-project/sglang)
![Status: in progress](assets/badges/status.svg)

HPML (COMS E6998-006) · Columbia University · Fall 2026 · Team 11<br>
Mentored project Dhaval_7 · Dr. Dhaval Patel, IBM Research ([AssetOpsBench](https://github.com/IBM/AssetOpsBench))

[Overview](#overview) · [Results](#results-at-a-glance) · [Architecture](#architecture) · [HPML track](#hpml-track-cheaper-fine-tuning) · [IBM track](#ibm-track-does-the-model-read-the-series) · [Getting started](#getting-started) · [Reproducing](#reproducing-the-results) · [Evaluation records](docs/evaluation/README.md) · [Team](#team) · [**Full project record**](docs/README.md)

</div>

---

## Overview

Machines and inspection robots record long multichannel signals: vibration, pressure,
temperature, speed. A **time-series language model (TSLM)** reads such a signal together with a
question and answers in plain language, for example which sensor shows a fault or whether an
engine needs maintenance. To be useful at an industrial site it has to be cheap to fine-tune on
that site's data, and its answers have to come from the signal, not from shortcuts in the prompt.

We fine-tune **OpenTSLM-SoftPrompt** [1] with **Llama-3.2-1B** and LoRA on **EngineMT-QA** [2], a
turbofan-engine benchmark. Each question comes with a window of 33 sensor channels × 600 time
steps, some with a whole 10-cycle engine history, and the questions go from describing the signal
to choosing a maintenance decision. The project has two tracks.

**HPML track: make fine-tuning cheap.** OpenTSLM reports 93.3 GiB of peak GPU memory at about
5,000 time-series tokens, far beyond the 24 GB GPUs an industrial user has. We measured where the
memory goes: most of it comes from the training code, not from the model.
- **A. Training memory (VRAM reduction).** SDPA attention, logits for the answer tokens only and
  gradient checkpointing take one engine window from **125.7 to 4.8 GiB** (26× less). A whole
  10-cycle history (50k tokens), out of memory on a 141 GB H200 with the released code, needs
  **10.3 GiB** with every switch. The loss and the gradients stay within tolerances set in advance,
  and 98.1% of the answers are identical after one epoch.
- **B. Channel block-sparse attention.** A FlexAttention mask in which each channel attends only to
  itself and the header skips about 95% of the attention blocks at 50k tokens: the attention kernel
  runs **2.39×** and a training step **1.52×** faster on an H200.

**IBM track (the mentor's question): does the model actually read the sensor data?** With
OpenTSLM's prompt it does not. The answers come from the per-channel "mean …, std …" text, and
the trained encoder gives the same tokens for every input. We fixed the data and the evaluation (a
leak-free split, questions whose answers are computed from the series, controls and pass/fail
rules set before the runs), found why the encoder collapses, and changed the model:
- **Level bypass (fix 1):** each patch's mean and standard deviation reach the language model
  through one linear layer. Accuracy on computed questions goes from **0.694 to 0.980** (8 epochs,
  seed 0).
- **Operating-condition residual (fix 2):** also the part of each channel that the flight condition
  does not explain. More accurate (0.931 at 4 epochs), but by our rules the verdict is "unclear".

The **[full project record](docs/README.md)** ([PDF](docs/project_record.pdf)) has every
experiment with its numbers, what it shows and where its files are, the datasets, the limits and a
map to the report. [`results/README.md`](results/README.md) lists every results folder.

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

| Track | What we changed | Result | Details |
|---|---|---|---|
| HPML A | SDPA, answer-only logits, gradient checkpointing; bf16 LoRA compute, encoder checkpointing, tiled MLP | one window 125.7 → 4.8 → 4.0 GiB; 10-cycle history OOM → 22.4 → 10.3 GiB; loss and gradients unchanged within pre-set tolerances; 98.1% identical answers after one epoch | [record §3](docs/README.md#3-hpml-a-training-memory-vram-reduction) |
| HPML B | channel block-sparse attention (FlexAttention `BlockMask`) | kernel 2.39×, step 1.52× at 50k tokens on an H200 (A100: 1.20×, 1.07×); on the H200 slower below about 20k tokens; below the speed-ups set in advance, so the masked model was not fine-tuned | [record §4](docs/README.md#4-hpml-b-channel-block-sparse-attention) |
| HPML | simulated quantization of weights and tokens | 8-bit weights lose nothing; series tokens need their own scale at 4 bits | [record §5](docs/README.md#5-other-hpml-measurements-you-can-use) |
| IBM | diagnosis | the released recipe answers from the statistics text; position embedding std 1.0 makes the encoder collapse; none of eleven models reads the series for EngineMT-QA perception | [record §6](docs/README.md#6-ibm-does-the-model-read-the-series) |
| IBM | dataset and evaluation fixes | clean split (0 shared windows), computed questions with a chance-level question-only control, pass/fail rules committed before the runs, two training-path bugs fixed | [record §7](docs/README.md#7-ibm-dataset-and-evaluation-fixes) |
| IBM | level bypass (fix 1) | 8 epochs: 0.694 → 0.980 (seed 0) and 0.719 → 0.955 (seed 1); formally only seed 0 counts | [record §8](docs/README.md#8-ibm-level-bypass-fix-1) |
| IBM | operating-condition residual (fix 2) | 0.931 at 4 epochs, but no more reliance on the asked channel: unclear | [record §9](docs/README.md#9-ibm-operating-condition-residual-fix-2-and-other-attempts) |

## Architecture

### The model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/architecture_dark.png">
  <img src="assets/diagrams/architecture_light.png" alt="The model: each sensor channel is z-scored, cut into patches, encoded and projected to series tokens; the prompt text with one line per channel is embedded; the soft prompt interleaves each channel's line with its series tokens and goes through Llama-3.2-1B with LoRA to the answer. Blue tags mark where SDPA attention, gradient checkpointing, answer-only logits and the channel mask act; orange marks the IBM-track changes: no z-score or statistics text, position embedding std 0.02 and the level bypass around the encoder." width="100%">
</picture>

OpenTSLM-SoftPrompt turns every sensor channel into a few "soft" tokens that the language model
reads between ordinary text tokens.

1. **Series path, one channel at a time.** The released recipe z-scores each channel over the
   window and writes its mean and standard deviation into the text. The encoder cuts the channel
   into patches of *p* samples: *p* = 4 in the memory runs (150 tokens per channel) and *p* = 60 in
   the accuracy runs (10 tokens per channel). It embeds each patch with a bias-free `Conv1d`, adds
   a learned position embedding, and applies a LayerNorm and six Transformer layers (128
   dimensions, 8 heads). The projector (LayerNorm, linear 128 → 2048, GELU) brings every patch to
   Llama's embedding size.
2. **Text path.** A header, one line per channel ("Channel 7, mean 0.4123, std 0.0871:") and the
   question go through Llama's tokenizer and embedding table.
3. **Soft prompt and language model.** Each channel's text line is followed by its series tokens,
   then come the question and the answer. **Llama-3.2-1B** (16 layers, 2,048 dimensions, 32 query
   and 8 key-value heads) reads this sequence with LoRA adapters (rank 16, alpha 32) on all of its
   linear layers. The encoder, the projector and the adapters are trained; the loss is the
   next-token loss on the answer.

Our model class, `EfficientSoftPrompt` in
[`src/efficient_tslm/models/softprompt.py`](src/efficient_tslm/models/softprompt.py), subclasses
OpenTSLM's `OpenTSLMSP`. Every change is a switch in the config; with all switches off it runs the
released code.

| Change | Track | Acts on | Config |
|---|---|---|---|
| SDPA attention | HPML A | attention in every Llama layer | `model.attn: sdpa` |
| Logits for the answer tokens only | HPML A | LM head and loss | `model.loss: answer_only` |
| Gradient checkpointing | HPML A | every Llama layer | `model.gradient_checkpointing: true` |
| bf16 LoRA compute, encoder checkpointing, tiled MLP | HPML A | adapters, encoder, MLP blocks | `model.bf16_compute`, `model.encoder_checkpointing`, `model.tiled_mlp_chunk` |
| Channel block-sparse mask | HPML B | attention in every Llama layer | `model.attn: flex_channel` |
| No z-score (values as stored), no statistics text | IBM | the series input and the prompt | `data.normalize: none`, `data.stats_text: false` |
| Position embedding started at std 0.02 | IBM | encoder | `model.pos_init_std: 0.02` |
| Level bypass (fix 1) | IBM | projector output | `model.level_bypass: true` |
| Operating-condition residual (fix 2) | IBM | projector output | `model.condition_residual: <fitted model>` |

### Inputs as token sequences

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/tokens_dark.png">
  <img src="assets/diagrams/tokens_light.png" alt="Top: one engine window as the model reads it, schematic: a header, then for each of the 33 channels a text line such as 'Channel 1, mean 0.4123, std 0.0871:' and 150 series tokens that the encoder makes from 600 samples, 4 samples per token, then the question and the answer; 4,950 series tokens and 716 text and answer tokens make 5,666. Bottom: three inputs to the same scale: one window, 5,666 tokens; a 10-cycle history, about 50,200 tokens, 8.9 times as long with 79 times the attention work; a computed question at 60 samples per token, about 570 tokens, 0.10 times as long with 0.01 times the attention work. The released code runs out of memory at 10,617 tokens on a 141 GB H200." width="100%">
</picture>

Llama-3.2-1B never sees the raw signal: it reads one sequence of tokens. For every channel the
prompt has a short text line, and the encoder turns every *p* consecutive samples of that channel
into one series token (*p* is the patch size).

- **One engine window** (33 channels × 600 samples, *p* = 4): 33 × 150 = 4,950 series tokens plus
  716 text and answer tokens, 5,666 in all.
- **A 10-cycle history** (*p* = 4): about 50,200 tokens, 8.9 times as long.
- **A computed question** (one window, *p* = 60, each line only "Channel k:"): about 570 tokens.

Attention compares every token with every earlier one, so its work grows with the square of the
length: a 10-cycle history needs about 79 times the attention work of one window. The released
code already runs out of memory at 10,617 tokens on a 141 GB H200; the HPML track is about making
such long inputs fit and run faster. The accuracy runs use *p* = 60, where a question costs about
1% of one window's attention work.

## HPML track: cheaper fine-tuning

### A. Training memory (VRAM reduction)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/memory_dark.png">
  <img src="assets/diagrams/memory_light.png" alt="What each memory change removes on one engine window: SDPA attention computes the attention tile by tile and stops storing the probabilities of every head and layer (125.7 to 26.4 GiB); computing logits only at the answer positions removes 5,666 by 128,256 logits (26.4 to 17.0 GiB); gradient checkpointing keeps only each layer's input (17.0 to 4.8 GiB, 180 to 243 ms per step)." width="100%">
</picture>

We first reproduced OpenTSLM's memory table (Table 11): 29.6 and 99.2 GiB against the paper's 29.5
and 93.3 for one and two series of 10,000 points. Then we added one change at a time on one engine
window (5,666 tokens, batch 1, one H200):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-11-08_h200/figures/memory_window_dark.png">
  <img src="results/2026-11-08_h200/figures/memory_window_light.png" alt="Peak GPU memory of one training step on one engine window of 5,666 tokens: released code 125.7 GiB; plus SDPA 26.4; plus answer-only loss 17.0; plus gradient checkpointing 4.8; plus bf16 LoRA, encoder checkpointing and tiled MLP 4.0 GiB." width="100%">
</picture>

- **Long inputs.** The released code runs out of memory at 10,617 tokens on a 141 GB H200. With the
  three main changes a 10-cycle history of 50,217 tokens needs 22.4 GiB; with every switch and the
  `expandable_segments` allocator setting, 10.3 GiB.
- **Same maths.** Unit tests check that SDPA, answer-only logits and the checkpointing switches
  give the released loss and gradients. On the GPU, at the same weights and a 10,617-token input,
  encoder checkpointing and the tiled MLP change the gradients by at most 0.22% and bf16 LoRA
  compute by 1.13%, inside rules written before the run. Two one-epoch runs that differ only in
  three memory switches give **98.1% identical answers** on 2,300 test questions; at batch 8 they
  need 7.2 instead of 35.8 GiB, so the default training config fits a 24 GB GPU.
- **Time.** Checkpointing costs time: 180 → 243 ms per step on one window. In a profile of the
  60-samples-per-token training run the GPU is busy 71% of the time, and bf16 LoRA compute raises
  throughput from 26.5 to 33.8 samples/s.
- **Limits.** Measured on an H200; the repeat on the L4 of the proposal is open (issue #7). Batch 1;
  one seed for the one-epoch runs.

Details: [record §3](docs/README.md#3-hpml-a-training-memory-vram-reduction).

### B. Channel block-sparse attention

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/sparse_mask_dark.png">
  <img src="assets/diagrams/sparse_mask_light.png" alt="The channel mask on a small input with a header, four channels, a question and an answer: channel tokens see the header and their own channel, the header, the question and the answer see every earlier token; blocks are kept and full, kept and masked inside, or skipped. On real inputs with 33 channels and 128-token blocks 21.7, 8.6, 5.9 and 5.2 percent of the blocks are kept at 5,646, 15,546, 30,396 and 50,196 tokens, and the kernel is 0.49, 0.89, 1.68 and 2.39 times as fast as SDPA." width="100%">
</picture>

With 33 channels most query-key pairs connect two different channels. The mask keeps what a channel
needs, its own tokens and the header, and lets the header, the question and the answer see
everything. It runs as a FlexAttention `BlockMask` whose block tables are computed from the token
layout ([`src/efficient_tslm/models/sparse.py`](src/efficient_tslm/models/sparse.py)), so blocks
without a kept pair are never loaded and the full mask is never built.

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

Kernel: forward and backward of one attention layer against PyTorch SDPA. Step: one training step
with the mask against the same step with dense attention. Peak memory is the same with and without
the mask.

- **What limits the gain.** FlexAttention with a plain causal mask is itself 1.5× slower than SDPA's
  flash kernel at 50k tokens. Only 2.3% of the 5.2% kept blocks are full; the rest straddle a
  channel boundary and are masked element by element. Attention is 67% of a dense step at 50k, so
  even free attention would give at most 3.06×.
- **Verdict.** The rules set before the GPU runs asked for 5× on the kernel and 1.8× on the step
  at 50k tokens, and fine-tuning with the mask needed at least 3× on the kernel. Neither GPU
  reached these, so no model was fine-tuned with the mask and its accuracy is not measured.

Details: [record §4](docs/README.md#4-hpml-b-channel-block-sparse-attention).

### Other measurements

- **Quantization (simulated, accuracy only).** On a model that reads the series, 8-bit weights and
  4-bit series tokens lose nothing measurable and 2-bit series tokens lose 14.3 points. One 4-bit
  scale shared by the text and the series tokens breaks the model (85.4 points lost); separate
  scales lose 2.1. Time-series tokens need their own scale at 4 bits.
- **Wavelet denoising** before the patches had no measurable effect at 60 samples per token, on
  models that did not use the series tokens.
- **Serving.** The merged model, served with SGLang from input embeddings, chose the same option
  as PyTorch on 99.2% of the closed questions among 700 test questions.

Details: [record §5](docs/README.md#5-other-hpml-measurements-you-can-use).

## IBM track: does the model read the series?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/ibm_dark.png">
  <img src="assets/diagrams/ibm_light.png" alt="Left, the released recipe: the z-score sends each channel's mean and standard deviation into the text, the encoder with position embedding std 1 gives the same tokens for every window after training, and Llama-3.2-1B answers from the text. Right, our runs: values as stored, an encoder with position embedding std 0.02, and two changes added to every series token after the projector: fix 1, the patch mean and std through a linear layer that starts at zero; fix 2, also the mean and std of the patch's residual against a model of the flight condition." width="100%">
</picture>

### What we found

- **The answers come from the statistics text.** Replacing only the series with another record's
  leaves 99.2% of the perception answers unchanged; replacing the series and its text costs 22
  points. A classifier on the 66 numbers the prompt states gets 84-97% on six of the seven
  perception question types.
- **The encoder collapses.** After fine-tuning, the encoder and projector emit the same vector for
  every input (token change 0.0003). The position embedding is drawn with standard deviation 1.0
  against patch content of about 0.57, so 77% of the variance at the encoder's input is position.
  Started at 0.02 instead, the encoder stays alive (token change 0.79 after a full run).
- **The benchmark cannot show reading.** 66.7% of the released test pairs also appear in the
  training set, and the perception and reasoning labels can be predicted from where in a recording
  a window lies. Eleven models, OpenTSLM-Flamingo among them, did not read the series for
  EngineMT-QA perception.

Details: [record §6](docs/README.md#6-ibm-does-the-model-read-the-series).

### Data and evaluation fixes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/data_dark.png">
  <img src="assets/diagrams/data_light.png" alt="From the released split (101,565 train and 42,477 test pairs, 66.7% of the test pairs also in training, 3,223 windows on both sides) to the clean split v1 (115,221 and 28,821 pairs, 0 shared windows), then computed questions (level, highest, change; 27,796 train and 3,362 test, test engines unseen, chance 0.279), and the checks: a question-only model at chance, masking the asked channel, and shifting a channel." width="100%">
</picture>

- **Clean split v1.** Windows linked by 10-cycle histories stay on one side, so no window is
  shared. Filtering only the released test set would have left no reasoning or decision
  questions; the clean split keeps all four stages.
- **Computed questions.** Three question types whose answers are computed from one window, with
  test windows from engines not seen in training. Part of the training questions have one channel
  shifted, so that a level cannot be guessed from the other channels. A question-only model stays
  at chance (0.281 against 0.279).
- **Rules before the runs.** Every computed-question GPU run is judged by pass/fail rules committed
  in [`configs/eval/computed_rules.yaml`](configs/eval/computed_rules.yaml) before it ran, with
  paired 95% bootstrap intervals; each change to a rule records when it was made and what was known,
  and the one departure from them is listed in the record.

Details: [record §7](docs/README.md#7-ibm-dataset-and-evaluation-fixes).

### Level bypass and condition residual

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/2026-12-09_long_runs/figures/fix1_bypass_dark.png">
  <img src="results/2026-12-09_long_runs/figures/fix1_bypass_light.png" alt="Three panels comparing the same model trained for 8 epochs with and without the level bypass, seeds 0 and 1. Accuracy: 0.694 to 0.980 and 0.719 to 0.955 (chance 0.279). Share of answers that follow a shift never seen in training: 0.211 to 0.968 and 0.230 to 0.738 (pass line 0.45). Accuracy lost when only the asked channel is masked: 0.106 to 0.364 and 0.099 to 0.373 (0.10 or more means the model reads it)." width="100%">
</picture>

- **Fix 1, level bypass.** Without the statistics text, nothing told the model how large a signal
  is: the bias-free patch embedding and the LayerNorm keep a patch's shape and drop its scale. The
  bypass adds each patch's mean and standard deviation, standardised on training data, through one
  linear layer that starts at zero. The chart compares the same model trained with and without
  it, for 8 epochs; the two runs of a pair share their seed, data and steps. With the bypass:
  - accuracy rises from 0.694 to **0.980** (seed 0) and from 0.719 to 0.955 (seed 1);
  - when the asked channel is moved further than anything in training, the answer follows it
    0.968 of the time instead of 0.211 (seed 0);
  - masking only the asked channel costs 0.364 instead of 0.106: the model answers from the
    channel it is asked about.

  By the rules only seed 0 counts ("works"): seed 1 is left out because its released run neither
  reads the asked channel nor has converged, so the replication verdict is "too few seeds". No run
  passed the convergence check. The 4-epoch runs are in the record.
- **Fix 2, condition residual.** A small model predicts every channel from altitude, Mach number,
  throttle and inlet temperature, and each token also gets the mean and standard deviation of its
  patch's residual. 0.931 at 4 epochs and better at following far shifts, but the model does not
  rely more on the asked channel: "unclear".
- **Open.** These runs used short prompts of about 570 tokens. More seeds, longer training, and a
  reading model fine-tuned on whole 10-cycle histories, where the HPML changes matter, are next.

Details: [record §8](docs/README.md#8-ibm-level-bypass-fix-1) and
[§9](docs/README.md#9-ibm-operating-condition-residual-fix-2-and-other-attempts).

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

**Training our fixed model on a 24 GB GPU.** [`docs/cookbook/README.md`](docs/cookbook/README.md)
walks through installing, the data, adding the memory optimizations to the fix 1 model one at a
time (rung configs in `configs/train/cookbook/`), and a final 10-epoch run with its evaluation.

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

The pass/fail rules of these runs are in `configs/eval/computed_rules.yaml`, committed before the
runs they judge.

**Figures and diagrams.** `python scripts/readme_figures.py` redraws the charts from the result
files (`--only memory_window,sparse_speedup,fix1_bypass` for some), and
`python scripts/readme_diagrams.py` (or `make diagrams`) redraws the diagrams; both write a light
and a dark version.

## Repository layout

```
efficient-tslm/
├── docs/                  # the full project record (README.md) and its PDF
├── assets/
│   ├── diagrams/          # the README diagrams, light and dark (scripts/readme_diagrams.py)
│   └── badges/            # static README badges
├── configs/
│   ├── memory/            # OpenTSLM Table 11, memory ladder, long inputs, gradient checks
│   ├── eval/              # computed_rules.yaml: pass/fail rules, each committed before its runs
│   └── train/             # base.yaml + one file per run
├── data/splits/           # the clean split (signals are downloaded, not committed)
├── results/               # one folder per session, named by date; index in results/README.md
├── scripts/               # entry points: data, memory sweep, profiling, train, evaluate, figures, diagrams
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

## Hardware and software

The measurements in this repository were made on NVIDIA H200 (141 GB) cards, one per run, and on a
shared A100 80GB for the December 6-7 sparse-attention and inference experiments, with PyTorch 2.9.1
(CUDA 12.8), Transformers 4.57 and PEFT 0.18-0.21. The proposal planned the before/after comparisons
on a Google Cloud L4 (24 GB); that repeat is open (issue #7). Serving uses
[SGLang](https://github.com/sgl-project/sglang) 0.5.23 in its own environment, because it accepts
input embeddings and loads quantized formats.

## Team

| Name | UNI |
|---|---|
| Bowen Wang | bw2953 |
| Haoran Yang | hy2996 |
| Yuetong Lin | yl6399 |
| Jiayin Chen | jc7012 |
| Xin (Catherine) Yu | xy2765 |

Mentor: Dr. Dhaval Patel, IBM Research.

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
14. PyTorch team. *FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention.* PyTorch blog, 2024. [pytorch.org/blog/flexattention](https://pytorch.org/blog/flexattention/)

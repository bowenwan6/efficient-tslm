# Cookbook: train our fixed TSLM on a 24 GB GPU, one optimization at a time

> **Status, December 18.** This guide was written before the runs and is kept as written. It has
> since been followed on RTX 3090, RTX A4000, Hygon and A10G GPUs: r0 runs out of memory at batch 8
> on an RTX 3090 and r1–r6 fit. r6, trained for 15 epochs on one A10G, scores 98.25% on the official
> test with its epoch-14 checkpoint. The results are summarized in the [main README](../../README.md#part-2-fine-tune-on-a-24-gb-gpu)
> and recorded in [`results/`](../../results/README.md) (December 14–17).

This guide is for someone who has this repository and an RTX 3090 (24 GB) or a similar card, and
has never run the model. It takes you from an empty machine to a fully trained and evaluated
model. Every command is written out. Run the steps in order.

**What you will do.** You take our fixed time-series language model (the "fix 1" model of the
project, [record §8](../README.md#8-ibm-level-bypass-fix-1)) and add the HPML memory
optimizations to its training **one at a time**: SDPA attention, answer-only logits, gradient
checkpointing, bf16 LoRA, encoder checkpointing, a tiled MLP, Liger kernels, a fused loss, an
allocator setting, and last the channel block-sparse attention. After each one you check that the
maths did not change and measure memory and speed. Because you add one change at a time, you know
which change caused a problem. A change that breaks something or gives no gain is left out. Then
you train the final model with what you kept for at least 10 epochs and evaluate it.

**What counts as success.**
1. The model trains on a 24 GB RTX 30-series card. That alone is a success.
2. Peak GPU memory goes down as you add optimizations. Lower is better.
3. The final run trains for at least 10 epochs, or until it converges if you have the time, and
   its accuracy is in the range we got on an H200 (section 8.3).

**Expect to debug.** This guide is a starting point, not a recipe that is known to work end to
end. None of it has run on a 30-series card. Some optimizations were only tested on an H200, and
several combinations were never trained on any GPU (section 13). Some rungs will probably fail on
your card, or give numbers that look wrong. Finding and fixing those problems is part of the job,
and the reason the optimizations go in one at a time: when a rung breaks, the cause is the one
change that rung made. When a trial run fails, stop, write down the error and what you tried, and
fix it or drop that optimization (section 12) before you go on. Commands and file names may also
need small corrections; tell us about them.

## Contents

1. [The model in five minutes](#1-the-model-in-five-minutes)
2. [What you need](#2-what-you-need)
3. [Step 1: install](#3-step-1-install)
4. [Step 2: data and questions](#4-step-2-data-and-questions)
5. [Step 3: a first short run](#5-step-3-a-first-short-run)
6. [Step 4: the ladder, one optimization at a time](#6-step-4-the-ladder-one-optimization-at-a-time)
7. [Step 5: does the stack change what is learned?](#7-step-5-does-the-stack-change-what-is-learned)
8. [Step 6: channel block-sparse attention, last](#8-step-6-channel-block-sparse-attention-last)
9. [Step 7: the final run](#9-step-7-the-final-run)
10. [Step 8: evaluate the final model](#10-step-8-evaluate-the-final-model)
11. [Ask the model one question](#11-ask-the-model-one-question)
12. [When something goes wrong](#12-when-something-goes-wrong)
13. [What has not been tested](#13-what-has-not-been-tested)
14. [What to send back](#14-what-to-send-back)

---

## 1. The model in five minutes

### 1.1 The task

Each training example is one flight of one turbofan engine: **33 sensor channels × 600 time
steps** from the EngineMT-QA dataset, plus a multiple-choice question whose answer is **computed
from the numbers**, so the model can only get it right by reading the signal. There are three
question types:

| Type | Question | Options | Chance |
|---|---|---|---:|
| level | What range does the mean of channel k over this cycle fall in? | 4 ranges | 0.25 |
| highest | Which of these four channels has the highest mean over this cycle? | 4 channels | 0.25 |
| change | How does the mean of channel k change from the first half to the second half? | falls / about the same / rises | 0.33 |

The test questions come from engines that never appear in training. A real prompt looks like this
(the series of each channel goes where `[10 series tokens]` is):

```
The following are sensor signals from one turbofan engine during one cycle: 33 channels, 600 time steps each.
Channel 1: [10 series tokens]
Channel 2: [10 series tokens]
...
Channel 33: [10 series tokens]
What range does the mean of channel 2 over this cycle fall in?
a: below -0.68
b: -0.68 to 0.00
c: 0.00 to 0.60
d: above 0.60
Answer: d
```

Training uses 27,796 questions. At batch size 8 one epoch is **3,474 optimizer steps**. The test
set has 3,362 questions. A prompt is about 570 tokens long.

### 1.2 The model

```
 one channel, 600 numbers
        │  cut into 10 patches of 60 numbers
        ▼
 ┌──────────────────────────────┐
 │ encoder (OpenTSLM)           │  Conv1d patch embedding + position embedding
 │                              │  + LayerNorm + 6 transformer layers
 └──────────────┬───────────────┘
                ▼
 ┌──────────────────────────────┐     ┌───────────────────────────────┐
 │ projector                    │  +  │ level bypass (ours, fix 1)     │
 │ LayerNorm → Linear → GELU    │     │ patch mean and std → Linear    │
 └──────────────┬───────────────┘     └───────────────────────────────┘
                ▼   10 tokens per channel, 330 for 33 channels
 ┌──────────────────────────────┐
 │ Llama-3.2-1B + LoRA (r 16)   │  reads text tokens and series tokens in one sequence,
 │                              │  writes the answer letter
 └──────────────────────────────┘
```

This is **OpenTSLM-SoftPrompt** with Llama-3.2-1B. The encoder runs on each channel separately,
and each channel's tokens follow its text label "Channel k:". The base Llama weights are frozen.
Training updates the encoder, the projector, the bypass and the LoRA adapters.

Our model differs from the released OpenTSLM in five ways. All of them are already set in the
configs, and you do not change them:

| Setting (config key) | Released OpenTSLM | Ours | Why |
|---|---|---|---|
| `model.patch_size` | 4 numbers per token | 60 | 330 series tokens instead of 4,950 |
| `model.pos_init_std` | position embedding drawn with std 1.0 | 0.02 | with 1.0 the trained encoder outputs the same tokens for every input ([record §6.2](../README.md#62-why-the-encoder-stops-passing-on-the-series)) |
| `data.stats_text` | "…, it has mean 0.12 and std 0.56" before each series | off | with it the model answers from the text, not the series |
| `data.normalize` | z-score each series on its own | `none` (values as stored) | z-scoring removes the level the questions ask about |
| `model.level_bypass` | none | on | each patch's mean and std reach Llama through one linear layer that starts at zero ([record §8.1](../README.md#81-the-idea)) |

The bypass's input is standardised with statistics of 256 training samples. `scripts/train.py`
computes them before training and saves them in the checkpoint.

### 1.3 Where each optimization acts

| Optimization | Acts on | What it removes from memory |
|---|---|---|
| SDPA attention | Llama attention | the stored attention probabilities of every head and layer |
| Answer-only logits | Llama output layer | logits for the whole prompt (tokens × 128,256 vocabulary) |
| Gradient checkpointing | Llama layers | each layer's inner activations; they are recomputed in the backward pass |
| bf16 LoRA compute | LoRA adapters | fp32 copies of the adapter activations |
| Encoder checkpointing | encoder layers | the encoder's inner activations |
| Tiled MLP | Llama MLP | the MLP's large intermediate tensor, processed in chunks of the sequence |
| Liger kernels | RMSNorm, SwiGLU, RoPE | intermediate tensors, through fused kernels |
| Fused loss | output layer + loss | the answer-position logits |
| `expandable_segments` | PyTorch allocator | memory lost to fragmentation |
| Channel block-sparse attention | Llama attention | attention between different channels; mostly a speed change, and it changes the model |

Our earlier measurements of these optimizations on an H200 are in
[record §3](../README.md#3-hpml-a-training-memory-vram-reduction). Most of them were designed for
inputs of 5,000 to 50,000 tokens. At about 600 tokens per prompt, expect large savings from the
first three and small or no savings from the rest. Measuring this is part of the job.

---

## 2. What you need

| | Needed | Check with |
|---|---|---|
| GPU | RTX 3090 (24 GB). An RTX A4000 (16 GB, same Ampere generation) also works, but the first two rungs may run out of memory | `nvidia-smi` |
| NVIDIA driver | supports CUDA 12.8 (driver 570 or newer) | `nvidia-smi`, top right "CUDA Version" |
| OS | Linux, with a C compiler (Triton compiles kernels for Liger and FlexAttention) | `gcc --version` |
| Python | 3.10–3.12 (we used 3.12) | `python3 --version` |
| Disk | about 35 GB free: data 18.9 GB, Python environment about 7 GB, model 2.5 GB, runs a few GB | `df -h .` |
| CPU RAM | 32 GB or more | `free -g` |
| Time | about 6–8 hours for steps 1–6, then 10–20 hours for the final run (sections 6.5 and 9) | |

Use `tmux` or `screen` for anything longer than a few minutes, so a dropped SSH connection does
not kill the run.

---

## 3. Step 1: install

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git
cd efficient-tslm
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[kernels,dev]" transformers==4.57.3 peft==0.18.0 liger-kernel==0.8.4
```

These are the versions of our H200 runs (torch 2.9.1 with CUDA 12.8, transformers 4.57.3, peft
0.18.0). `kernels` installs Liger-Kernel and `dev` installs pytest and ruff.

**Base model.** Llama-3.2-1B is gated on Hugging Face. Pick one of two options:
- Accept the license on [its page](https://huggingface.co/meta-llama/Llama-3.2-1B), then run
  `hf auth login` and set `LLM=meta-llama/Llama-3.2-1B`.
- Use the public copy with the same weights and no login: `LLM=unsloth/Llama-3.2-1B`.

Every command below passes `--set model.llm_id=$LLM`. Set the variable in each new shell:

```bash
export LLM=unsloth/Llama-3.2-1B
```

**Check the install.**

```bash
python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__, "| peft", peft.__version__)
p = torch.cuda.get_device_properties(0)
print(f"GPU {p.name}, {p.total_memory / 2**30:.1f} GiB, compute capability {p.major}.{p.minor}, bf16 {torch.cuda.is_bf16_supported()}")
import liger_kernel, triton
print("liger", liger_kernel.__version__ if hasattr(liger_kernel, "__version__") else "ok", "| triton", triton.__version__)
PY
make test
```

You should see compute capability 8.6 and bf16 True on a 3090 or an A4000. `make test` runs the
CPU unit tests with a tiny random model and needs no download. It ends with a line like
`129 passed, 7 skipped`. Skipped tests need a GPU, which is fine; there must be no "failed" or
"error" in that line.

Then run the GPU tests once:

```bash
python -m pytest -rA -p no:cacheprovider tests/test_computed_qa.py tests/test_sparse.py 2>&1 | tail -20
```

Look for `PASSED tests/test_computed_qa.py::test_attention_checks_run_on_a_gpu_in_bf16` and the
`test_g1_` tests of `test_sparse.py` (FlexAttention). If a FlexAttention test fails with
"out of resource: shared memory", write it down: it matters only for step 6.

---

## 4. Step 2: data and questions

```bash
make data          # EngineMT-QA from Hugging Face into data/raw/enginemt (about 18.9 GB, no login)
ls -lh data/raw/enginemt
```

You need `time_series_data.h5` (the signals) and the question files `train_qa.jsonl` and
`test_qa.jsonl`. If the download stops, run `make data` again: files that are already there are
skipped.

**Make the computed questions.** This reads the signals, groups windows by engine, puts whole
engines into train or test, and writes the question file:

```bash
python scripts/make_computed_questions.py --out data/computed/computed_v3.json \
    --train-per-window 3 3 3 --shift-share 0.5 --split-by engine_blocks > data/computed/questions_report.json
```

It takes a few minutes and prints a report. The question generation is seeded, so your file
should match ours exactly. Check it against our report:

```bash
python - <<'PY'
import json
mine = json.load(open("data/computed/computed_v3.json"))["report"]
ours = json.load(open("results/2026-12-09_computed_gpu/questions_v3_report.json"))
for key in ("windows", "train", "test", "train_shifted", "engine_blocks"):
    a, b = mine[key], ours[key]
    print(key, "same" if a == b else f"DIFFERENT\n mine {a}\n ours {b}")
PY
```

Every line should say `same`. Expected values: 4,203 training and 1,425 test windows; 27,796
training questions (8,540 level, 9,086 highest, 10,170 change); 3,362 test questions (1,202,
988, 1,172); 73 engine blocks, 14 of them in test; 317 zero-padded windows left out. If anything
differs, stop and send us both reports.

---

## 5. Step 3: a first short run

Run 20 steps with a setting that is sure to fit in memory (rung 3, section 6). This checks that
the model loads, the data reads and a checkpoint is written:

```bash
mkdir -p runs logs
python scripts/train.py --config configs/train/cookbook/r3_grad_ckpt.yaml --out runs/smoke \
    --set model.llm_id=$LLM train.max_steps=20 train.log_every=5 2>&1 | tee logs/smoke.log
```

The first lines print the number of training pairs (27,796), the planned optimizer steps and the
number of trainable parameters. Then one line every 5 steps, for example:

```
{'step': 20, 'samples': 160, 'loss': 1.2, 'grad_norm': 3.1, 'lr': 1.4e-06, 'elapsed_s': 30.5,
 'samples_per_s': 5.2, 'data_wait_s': 0.4, 'peak_reserved_gib': 8.9, 'order_hash': '…',
 'token_change': 0.48, 'lora_training': True}
```

(Your numbers will differ.) Each run writes a folder `runs/smoke/<date>-<time>_<name>/`:

| File | What it is |
|---|---|
| `config.json` | the full resolved config and the software versions, GPU, time |
| `train_log.csv` | the logged lines as a table |
| `summary.json` | steps, minutes, peak memory, at the end of the run |
| `checkpoint.pt` | the trained weights: encoder, projector, bypass, LoRA (tens of MB; the base Llama is not stored) |
| `checkpoint_init.pt` | the model before training; the attention checks of step 8 need it |

The columns of `train_log.csv`:

| Column | Meaning | What is normal |
|---|---|---|
| `loss` | mean training loss since the last logged line | falls over the run; ended at 0.04-0.06 after 8 epochs on our H200 |
| `grad_norm` | gradient norm before clipping (clip 1.0) | finite; `nan` or `inf` is a failure |
| `lr` | learning rate; warm-up over the first 3% of the planned steps, then linear decay to 0 | |
| `samples_per_s` | training speed since the start of the run | use the value at the end of a run |
| `data_wait_s` | total time spent waiting for data | small compared with `elapsed_s`; if not, see section 12 |
| `peak_reserved_gib` | the most GPU memory PyTorch has reserved so far | **the memory number you report** |
| `order_hash` | a hash of the training samples seen so far | equal in two runs with the same seed: same data in the same order |
| `token_change` | how much the series tokens change between different inputs | must stay well above 0; near 0 means the encoder collapsed |
| `lora_training` | whether LoRA is being updated | True |

`nvidia-smi` shows more memory than `peak_reserved_gib`, because the CUDA context itself takes
about 0.5 GB. Always compare `peak_reserved_gib`.

---

## 6. Step 4: the ladder, one optimization at a time

### 6.1 The rungs

Each config in `configs/train/cookbook/` inherits the one before it and changes **one** setting:

| Rung | Config | Change | Kind | What we expect at about 600 tokens, batch 8 |
|---|---|---|---|---|
| 0 | `r0_fixed_tslm.yaml` | our fixed model with the released training path: eager attention, full-vocabulary logits, no checkpointing, fp32 LoRA | reference | the most memory; may not fit in 24 GB, which is a result too |
| 1 | `r1_sdpa.yaml` | `attn: sdpa` | kernel | large saving |
| 2 | `r2_answer_only.yaml` | `loss: answer_only` | recompute-only | large saving (no 600 × 128,256 logits) |
| 3 | `r3_grad_ckpt.yaml` | `gradient_checkpointing: true` | recompute-only | clear saving, about 30% slower |
| 4 | `r4_bf16_lora.yaml` | `bf16_compute: true` | precision | some saving, faster |
| 5 | `r5_encoder_ckpt.yaml` | `encoder_checkpointing: true` | recompute-only | small saving |
| 6 | `r6_tiled_mlp.yaml` | `tiled_mlp_chunk: 128` | recompute-only | little or none, slower |
| 7 | `r7_liger.yaml` | `liger: true` (RMSNorm, SwiGLU, RoPE kernels) | kernel | some saving and speed |
| 8 | `r8_fused_loss.yaml` | `loss: fused` | kernel | little (the answers are short) |
| 9 | no new file: rerun the last kept rung with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | allocator | small |
| 10 | `r10_sparse.yaml` | `attn: flex_channel` + channel mask | changes the model | step 6, judged by accuracy |

"Kind" decides the tolerance of the gradient check in 6.2.

**Dropping a rung.** Each file changes only its own setting, so to leave rung *k* out, open the
next rung's file and point its `inherit:` past *k*. For example, to drop rung 6, change the first
line of `r7_liger.yaml` from `inherit: r6_tiled_mlp.yaml` to `inherit: r5_encoder_ckpt.yaml`.
Check the result with:

```bash
python -c "from efficient_tslm.config import load_config as l; import json; print(json.dumps(l('configs/train/cookbook/r7_liger.yaml')['model'], indent=1))"
```

### 6.2 Check 1: the maths does not change (all rungs at once, a few minutes)

`scripts/check_grads.py` builds the model once per rung with the same seed, runs one training step
on the same synthetic input (one engine window, batch 1), and compares the loss and the gradients
of the encoder, the projector and LoRA with the rung before:

```bash
python scripts/check_grads.py --config configs/memory/cookbook_parity.yaml --length 600 \
    --set model.llm_id=$LLM --out results/cookbook 2>&1 | tee logs/grads.log
```

It prints one line per comparison and writes a CSV to `results/cookbook/`. For every rung, read
the line whose `compared_with` is the rung before it:
- `loss_rel_diff` is the relative loss change;
- `encoder_rel_l2`, `projector_rel_l2`, `lora_rel_l2` are the relative gradient changes.

| Kind | Loss change | Each gradient change |
|---|---|---|
| recompute-only (rungs 2, 3, 5, 6) | ≤ 0.0001 (0.01%) | ≤ 0.01 (1%) |
| kernel or precision (rungs 1, 4, 7, 8) | ≤ 0.005 (0.5%) | ≤ 0.05 (5%) |

These are the tolerances of our H200 checks ([record §3.5](../README.md#35-checks-the-switches-keep-the-maths)).
A rung that exceeds them **fails**: stop and look at it (section 12) before training anything with
it. A rung printed as `skipped` could not be built, for example rung 7 without Liger installed.
That is a failure too.

If you drop a rung, edit `runs:` in `configs/memory/cookbook_parity.yaml` the same way (remove the
dropped setting from every later line) and run the check again, so that each rung is compared with
the rung it is really added to.

### 6.3 Check 2: memory and speed (one rung at a time, 5–15 minutes each)

Define this shell function once per shell (bash):

```bash
rung() {   # rung <config name> [more --set overrides]
  local name=$1; shift
  python scripts/train.py --config configs/train/cookbook/$name.yaml --out runs/ladder \
      --set model.llm_id=$LLM train.max_steps=300 train.log_every=20 train.save_initial=false "$@" \
      2>&1 | tee logs/$name-$(date +%H%M%S).log
}
```

Then run the rungs **one by one**, and look at each before you start the next:

```bash
rung r0_fixed_tslm
```

```bash
rung r1_sdpa
```

…and so on up to `r8_fused_loss`. Rung 9 is the last rung you kept, rerun with the allocator
setting and a new name, for example:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True rung r8_fused_loss name=r9_expandable
```

Every run uses seed 0 and trains on the same 2,400 samples in the same order (check that
`order_hash` at step 300 is the same in every run). 300 steps fall inside the learning-rate
warm-up, so the loss barely moves. These runs measure memory and speed, not learning.

After each run, make the table. List the folders in rung order: the rungs you kept, then the one
you just ran:

```bash
python scripts/analysis/rung_table.py runs/ladder/*_r0_fixed_tslm runs/ladder/*_r1_sdpa
```

```
| Rung | Steps | Peak reserved (GiB) | Samples/s | Last logged loss | Decision |
|---|---:|---:|---:|---:|---|
| r0_fixed_tslm | 300 | … | … | … | reference |
| r1_sdpa | 300 | … | … | … | keep (saves … GiB) |
```

### 6.4 The keep rule

Fixed before any run. A rung is **kept** if all of these hold:
1. it passed check 1 (6.2);
2. its 300-step run finished, with finite `loss` and `grad_norm` and `token_change` above 0.05;
3. it lowers `peak_reserved_gib` by at least 0.25 GiB, **or** it raises `samples_per_s` by at least
   5% without raising `peak_reserved_gib` by more than 0.25 GiB.

`rung_table.py` applies rule 3. Rules 1 and 2 are yours to check. If a rung fails rule 1 or 2,
stop, find the cause (section 12), and either fix it and rerun that rung or drop it. If a rung
only fails rule 3, it is not worth having: drop it and go on.

**If rung 0 runs out of memory** (`torch.OutOfMemoryError` in its log, and no `summary.json`):
write "out of memory" in your table and use rung 1 as the reference for rung 2. That the released
training path does not fit and the next rung does is exactly the kind of result we want.

### 6.5 How long

We have not measured a 30-series card. On our H200 the fix 1 model trained at 56.5 samples/s with
SDPA, answer-only logits and bf16 LoRA. For planning, assume a 3090 is 6 to 12 times slower:
roughly 5–10 samples/s, and slower with checkpointing. A 300-step rung (2,400 samples) then takes
5–10 minutes, plus a minute to load the model. Your rung 4–8 numbers replace this guess: section 9
shows how to use them.

---

## 7. Step 5: does the stack change what is learned?

Check 1 shows that each optimization keeps one step's maths within tolerance. It does not show
that a whole training run learns the same thing, because small differences add up over thousands
of steps. So train two models for **one epoch** each, the same seed and data, and compare their
accuracy:
- **A:** the first rung that trained (rung 0, or rung 1 if rung 0 ran out of memory);
- **B:** the last dense rung you kept (all kept optimizations except the sparse attention).

```bash
python scripts/train.py --config configs/train/cookbook/r1_sdpa.yaml --out runs/acc \
    --set model.llm_id=$LLM train.epochs=1 name=acc_A 2>&1 | tee logs/acc_A.log
python scripts/train.py --config configs/train/cookbook/r8_fused_loss.yaml --out runs/acc \
    --set model.llm_id=$LLM train.epochs=1 name=acc_B 2>&1 | tee logs/acc_B.log
```

(Use the rung names that apply to you. For rung 9, put `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
in front of the B command.) `train.epochs=1` makes the learning-rate schedule span one epoch, 3,474
steps.

Evaluate both on all 3,362 test questions, on their own series (`own`) and with one channel moved
far outside anything seen in training (`far`). Evaluate each model with the config it was trained
with (set `A_CFG` and `B_CFG` to your A and B rungs):

```bash
A_CFG=r1_sdpa; B_CFG=r8_fused_loss
A=$(ls -d runs/acc/*_acc_A | tail -1); B=$(ls -d runs/acc/*_acc_B | tail -1)
python scripts/evaluate_computed.py --config configs/train/cookbook/$A_CFG.yaml --checkpoint $A/checkpoint.pt \
    --set model.llm_id=$LLM --conditions own far --out $A/computed_eval 2>&1 | tee logs/acc_A_eval.log
python scripts/evaluate_computed.py --config configs/train/cookbook/$B_CFG.yaml --checkpoint $B/checkpoint.pt \
    --set model.llm_id=$LLM --conditions own far --out $B/computed_eval 2>&1 | tee logs/acc_B_eval.log
python scripts/analysis/standin_computed.py compare --section cookbook --out $A/computed_eval --against $B/computed_eval
```

The comparison prints JSON and writes `comparison_with_A.json` into `$B/computed_eval`:
- `accuracy`: A's and B's pooled accuracy, B minus A, and its 95% paired bootstrap interval
  (`low`, `high`);
- `accuracy_by_type`: the same per question type;
- `answers_changed`: the share of questions where A and B give different answers;
- `verdict`.

The rule (in `configs/eval/computed_rules.yaml`, section `cookbook`, fixed before any run):
- **"no loss":** the whole interval of A's accuracy minus B's is at or below 0.03. Keep the stack.
- **"loss":** the whole interval is above 0.03. Find the rung that causes it: train one-epoch runs
  of the rungs in between (start with the precision and kernel rungs 4, 7 and 8, then 1) and
  compare each with A the same way. Drop the rung that causes the loss.
- **"unclear":** treat it like "loss".

We have no one-epoch accuracy of our own (our fix 1 model reached 0.877 at 4 epochs and 0.980
at 8). Expect A and B above chance (0.279) and well below the final numbers. If both are at
chance, something is wrong with the data or the model: see section 12.

---

## 8. Step 6: channel block-sparse attention, last

`r10_sparse.yaml` adds the channel mask on top of the dense stack. The mask hides most of the
attention between different channels: a channel's label and series tokens see the header and their
own channel, and only the header, the question and the answer see everything. A question like
"which of these four channels has the highest mean" can still compare channels at the question and
answer tokens. But this changes the model, so it can cost accuracy. That is why it comes last and
is judged by accuracy.

What to expect at about 600 tokens: the mask was built for 10-cycle inputs of 5,000–50,000 tokens.
On an H200 it is **slower** than dense attention below about 20,000 tokens, and it does not change
peak memory ([record §4.2](../README.md#42-speed)). Expect it to fail the keep rule on memory and
speed. Measure it anyway: whether it costs accuracy is the question here.

1. Point `inherit:` in `r10_sparse.yaml` to the last dense rung you kept.
2. Memory and speed, as in 6.3:
   ```bash
   rung r10_sparse
   python scripts/analysis/rung_table.py runs/ladder/<last kept dense rung folder> runs/ladder/*_r10_sparse
   ```
   The first steps are slow while FlexAttention compiles its kernels.
3. Accuracy, as in section 7, with B from section 7 as the new A:
   ```bash
   python scripts/train.py --config configs/train/cookbook/r10_sparse.yaml --out runs/acc \
       --set model.llm_id=$LLM train.epochs=1 name=acc_sparse 2>&1 | tee logs/acc_sparse.log
   run=$(ls -d runs/acc/*_acc_sparse | tail -1)
   python scripts/evaluate_computed.py --config configs/train/cookbook/r10_sparse.yaml \
       --checkpoint $run/checkpoint.pt --set model.llm_id=$LLM --conditions own far --out $run/computed_eval
   python scripts/analysis/standin_computed.py compare --section cookbook \
       --out $(ls -d runs/acc/*_acc_B | tail -1)/computed_eval --against $run/computed_eval
   ```
   A model trained with the mask is evaluated under the mask, one question at a time, so this
   evaluation is slower. `--attention` does not work with it, on purpose: the attention checks
   run the model with dense attention.

**Keep the mask** only if the comparison says "no loss" **and** the rung table says "keep".
Otherwise leave it out of the final run, and report the numbers either way.

Possible failures on a 30-series card: Triton runs out of shared memory when it compiles the
kernel, or `torch.compile` errors. See section 12. If you cannot fix them in reasonable time, drop
the mask and say so.

---

## 9. Step 7: the final run

1. **Write down what you kept**, with the reason for each rung you dropped. That table is a result.
2. **Point `configs/train/cookbook/final.yaml` at it:** set `inherit:` to the last rung you kept.
   `final.yaml` sets 10 epochs (34,740 steps) and writes `checkpoint.pt` once per epoch.
3. **Estimate the time** from your kept rung's `samples_per_s` (from step 4 or 5):
   `hours = 277,960 / samples_per_s / 3,600`. For example, 8 samples/s gives 9.7 hours.
4. **If you have more time, train longer from the start.** A run cannot be resumed: the checkpoint
   holds the weights, not the optimizer state, and the learning rate decays to zero at the
   planned end. So choose the epochs before you start, for example `train.epochs=16` instead of 10.
5. **Start it in tmux:**
   ```bash
   tmux new -s final
   source .venv/bin/activate; export LLM=unsloth/Llama-3.2-1B
   python scripts/train.py --config configs/train/cookbook/final.yaml --out runs/final \
       --set model.llm_id=$LLM 2>&1 | tee logs/final.log
   ```
   (Put `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in front if you kept rung 9.) Leave
   tmux with Ctrl-b d, and come back with `tmux attach -t final`.
6. **Watch it:** `tail -3 runs/final/*/train_log.csv` from time to time. The loss should fall,
   `token_change` should stay above 0.05, and `grad_norm` should stay finite.
7. **Has it converged?** When it ends:
   ```bash
   python scripts/analysis/loss_tenths.py runs/final/<run folder>
   ```
   This prints the mean loss of each tenth of the run and applies our convergence rule: the loss
   may fall by at most 0.02 over the last six tenths (L5 − L10 ≤ 0.02). Our 8-epoch H200 runs did
   **not** pass it (0.243 and 0.311). If yours does not either, report it. If you have the time,
   train again with more epochs. If you do not, 10 epochs is enough.

**Also train the question-only control.** It sees the question text but no series, so it shows
what can be guessed without reading. One epoch is enough because its loss is flat:

```bash
python scripts/train.py --config configs/train/cookbook/final.yaml --out runs/final \
    --set model.llm_id=$LLM data.use_signal=false train.epochs=1 name=question_only 2>&1 | tee logs/question_only.log
run=$(ls -d runs/final/*_question_only | tail -1)
python scripts/evaluate_computed.py --config configs/train/cookbook/final.yaml --checkpoint $run/checkpoint.pt \
    --set model.llm_id=$LLM data.use_signal=false --out $run/computed_eval
```

It should land near chance (0.279 pooled). Ours scored 0.281. If the final model uses the
channel mask, train and evaluate the control with the last dense rung's config instead of
`final.yaml`.

---

## 10. Step 8: evaluate the final model

```bash
run=$(ls -d runs/final/*_final | tail -1)
ctl=$(ls -d runs/final/*_question_only | tail -1)
python scripts/evaluate_computed.py --config configs/train/cookbook/final.yaml --checkpoint $run/checkpoint.pt \
    --set model.llm_id=$LLM --attention --question-only $ctl/computed_eval/metrics.json \
    --out $run/computed_eval 2>&1 | tee logs/final_eval.log
```

Leave out `--attention` if the final model uses the channel mask. On our H200 this took about 17
minutes, so expect 1–2 hours on a 3090.

It answers every test question under six conditions and writes `metrics.json`,
`predictions.jsonl` (one line per answer) and `attention_rows.jsonl` to `$run/computed_eval/`:

| Condition | What is changed | What a model that reads the series does |
|---|---|---|
| `own` | nothing | answers correctly |
| `swap` | the whole series comes from another test window; the answer is recomputed | follows the new series |
| `near` | the asked channel is shifted by one range (as in training) | follows |
| `far` | the asked channel is shifted two or three ranges, further than anything in training | follows |
| `scale` | the asked channel is multiplied by 0.25–4 | follows |
| `lower` | the winner of a "highest" question is lowered | follows |

Read these from `metrics.json`:

| Field | Meaning | Ours, H200, 8 epochs, seeds 0 / 1 |
|---|---|---:|
| `summary.own.pooled.accuracy` | accuracy on the test questions | **0.980 / 0.955** (chance 0.279) |
| `summary.own.level` / `highest` / `change` `.accuracy` | per type | 0.992 / 0.989 / 0.962 (seed 0) |
| `summary.far.pooled.follows_new_series` | share of far-shifted questions where the answer follows the shift | 0.968 / 0.738 |
| `summary.swap.pooled.follows_new_series` | the same for a swapped series | 0.980 (seed 0) |
| `attention.A2.asked_series_masked.pooled.accuracy` | accuracy when only the asked channel's series tokens are hidden from attention | 0.616 (seed 0); own minus this = 0.364: the model needs the asked channel |
| `attention.A2.series_masked.pooled.accuracy` | accuracy with every series token hidden | 0.279: chance, so the answer comes from the series |
| `rules.main` | our pass/fail checks R1, R3, A1, A2 | R1, R3, A2 true; A1 false (even our best model; A1 asks for more attention on the series than at the start of training, and the untrained model already puts much of it there) |
| `rules.fix.shift_follows` | far shift followed at least 0.45 of the time | true |

At 4 epochs our model reached 0.877 accuracy. After 10 epochs, expect 0.95–0.98 if the stack
changes nothing. Clearly lower means something went wrong: compare with your step 5 numbers.

---

## 11. Ask the model one question

```python
import torch
from efficient_tslm.config import load_config
from efficient_tslm.data.enginemt import dataset_from_config
from efficient_tslm.models import build_model

cfg = load_config("configs/train/cookbook/final.yaml", ["model.llm_id=unsloth/Llama-3.2-1B"])
model = build_model(cfg["model"], "cuda")
model.load_from_file("runs/final/<run folder>/checkpoint.pt")   # also restores the bypass statistics
model.set_gradient_checkpointing(False)
model.eval()

test = dataset_from_config([], cfg["data"])      # the 3,362 computed test questions
s = test[0]                                      # a dict: pre_prompt, time_series [33, 600], post_prompt, reference, type
print(s["post_prompt"])
with torch.no_grad():
    if getattr(model, "sparse_mask", None):     # a model trained with the channel mask
        answer = model.generate_sparse(s, max_new_tokens=4)
    else:
        answer = model.generate_left_padded([s], max_new_tokens=4)[0]
print("model:", answer.strip(), "| correct:", s["reference"])
```

To ask about your own signal, build the same dict: `time_series` a float tensor of shape
`[33, 600]` with values on the dataset's scale, `time_series_text` the list `["Channel 1:", …,
"Channel 33:"]`, `pre_prompt` and `post_prompt` text in the format of section 1.1.

---

## 12. When something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| `torch.OutOfMemoryError` | the rung does not fit | expected for rung 0 (6.4); for a later rung, lower `train.batch_size=4` with `train.grad_accum=2` (same effective batch) and say so |
| `ModuleNotFoundError: liger_kernel` | Liger not installed | `pip install liger-kernel==0.8.4` |
| Triton error about a C compiler | no `gcc` | install `build-essential` (Ubuntu) |
| `out of resource: shared memory` (Triton) | a kernel tile too large for the 30-series' shared memory | for Liger: drop that rung; for FlexAttention: try `model.sparse.block=64`, else drop rung 10 |
| `nan` loss or `grad_norm` | usually bf16 overflow | rerun without the last precision or kernel rung; if that fixes it, drop that rung |
| `token_change` near 0 | the encoder collapsed | check that `model.pos_init_std` is 0.02 in the resolved config (`config.json`); report it |
| accuracy at chance after one epoch | data or labels wrong | rerun the check in step 2; check that `data.use_signal` is not false |
| check 1 fails a tolerance by a little | rounding of a kernel | rerun it once. If it fails again, train the one-epoch comparison of section 7 for that rung and let accuracy decide |
| `data_wait_s` large | slow disk | put `data/raw/enginemt` on a local SSD; raise `train.num_workers` |
| very slow first steps | kernel compilation (FlexAttention, Liger) | wait; compare `samples_per_s` only at the end of the 300 steps |
| run killed when SSH drops | not in tmux | use tmux (section 9) |
| `evaluate_computed.py: error: --attention is for dense models` | evaluating a channel-masked model | run it without `--attention` |
| Hugging Face 401 or 403 | gated model | use `LLM=unsloth/Llama-3.2-1B` |

When you fix something in the code, keep the change in a git branch and send it with your results.

---

## 13. What has not been tested

Be careful with these, and report what you find:
- Nothing here has run on a 30-series GPU. Our numbers come from an H200 (141 GB) and an A100.
- The fix 1 model with gradient checkpointing, encoder checkpointing, the tiled MLP, Liger kernels
  or the fused loss has never been trained on a GPU. Our fix 1 runs used SDPA, answer-only logits
  and bf16 LoRA only.
- The fused loss together with the channel mask has not run anywhere.
- FlexAttention on compute capability 8.6 (3090, A4000) has not been run by us.
- `expandable_segments` was measured only in a memory benchmark, not in a training run.
- A tiled MLP chunk of 128 tokens has only run on a CPU. On the H200 we used 4,096 tokens on inputs
  of 10,000 tokens or more.

What we did check: the dense rungs, the sparse rung, the question-only control, the evaluation,
the comparison and the one-question snippet ran on a CPU with a tiny random Llama and fake data.
That only shows that the code paths start and finish. Liger (rungs 7 and 8) cannot run on a CPU,
and nothing here says anything about memory, speed or accuracy on your GPU.

---

## 14. What to send back

Pack the small files, without checkpoints or data:

```bash
tar czf cookbook_results.tgz logs results/cookbook data/computed/questions_report.json \
    $(find runs -name config.json -o -name summary.json -o -name train_log.csv \
      -o -name metrics.json -o -name predictions.jsonl -o -name attention_rows.jsonl -o -name 'comparison_with_A.json')
sha256sum cookbook_results.tgz
```

Also send:
1. the rung table (6.3) with your keep or drop decision and the reason for each rung;
2. the check 1 lines (6.2), or the CSV in `results/cookbook/`;
3. the two section 7 comparisons (`comparison_with_A.json`);
4. the final run's `loss_tenths.py` output and its evaluation summary (section 10);
5. `nvidia-smi` output, and every code change you made, as a git diff or a branch.

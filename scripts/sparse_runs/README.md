# Technique 4 on a GPU: channel block-sparse attention

This folder runs every GPU experiment of Technique 4 on your own machine. Follow this page from
top to bottom. On two H100 cards the experiments take about **3 hours** of wall time, plus about
15 minutes of setup. At the end you send back one small archive. Checkpoints and data stay on
your machine.

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git && cd efficient-tslm
bash scripts/sparse_runs/preflight.sh          # read-only: GPUs, disk, compiler, Hugging Face
bash scripts/sparse_runs/setup.sh all          # venv, Llama-3.2-1B, EngineMT-QA (about 15 min)
tmux new -d -s sparse "bash scripts/sparse_runs/run_all.sh 0 1"   # GPU 0 and GPU 1
tail -f ~/sparse_runs/logs/queue.log           # progress
bash scripts/sparse_runs/pack.sh               # when ALL_DONE: the archive to send back
```

Contents:

1. [What we did](#1-what-we-did)
2. [The experiments](#2-the-experiments)
3. [How to run them](#3-how-to-run-them)
4. [Reading the results](#4-reading-the-results)

## 1. What we did

### The problem

The model is OpenTSLM-SoftPrompt on Llama-3.2-1B, fine-tuned with LoRA on EngineMT-QA. Questions
of stages 3 and 4 come with a history of 10 cycles of 600 steps on 33 sensor channels. Until now
the pipeline kept only the first 60 steps of every cycle (as ITFormer does), that is 10% of the
history. With the whole history and 4 samples per token, one input is about **50,000 tokens**.

Attention cost grows with the square of the input length. A fit to our Nov 8 H200 measurements
(`results/2026-11-08_h200/memory/`, all Technique 1 memory switches on, batch 1) gives

    step seconds = 2.91e-5 * n + 9.39e-10 * n^2     (n = tokens)

At 50k tokens one training step takes 3.83 s, and the n² term, which is attention, is 62% of it.
To make long inputs faster we have to make attention cheaper.

### The idea: a channel mask

An input is a header, then for every channel a text line ("Channel c, mean m, std s:") followed
by that channel's series tokens, then the question and the answer. Most query-key pairs connect
two different channels. We let only the tokens that need the whole input see it:

| Tokens (rows) | May attend to (causal, earlier tokens only) |
|---|---|
| header | the header |
| channel *c*: text line and series tokens | the header and channel *c* |
| question and answer | everything before them |
| padding | itself |

Information still moves between channels: the question and answer rows read every channel. The
header stays visible to every token, so the first tokens keep their usual role as attention
sinks. At 50k tokens the mask keeps **5.2%** of the 128 × 128 blocks of the causal attention
matrix.

### The code (PR #9, merged)

| File | What it does |
|---|---|
| `src/efficient_tslm/models/sparse.py` | Token layout, mask rules, block tables built directly from the layout and passed to FlexAttention's `BlockMask.from_kv_blocks` (`create_block_mask` would first build a 2.5 GB boolean matrix per sample at 50k tokens). Registers the attention function `flex_channel` with Transformers: a `BlockMask` runs FlexAttention, anything else (decoding with a cache) runs SDPA. |
| `src/efficient_tslm/models/softprompt.py` | `set_sparse_attention`, `segment_runs` (the layout of every sample), `generate_sparse` (prefill under the mask, batch 1). |
| `configs/train/sp_lora_p4_history.yaml` | Dense baseline: stages 3-4, the whole history (`history_steps_per_cycle: 600`), patch size 4, Technique 1 memory switches, batch 1, 1,500 steps. |
| `configs/train/sp_lora_p4_history_channel.yaml` | The same with `attn: flex_channel` and the channel mask. Nothing else differs. |
| `scripts/evaluate.py` | A channel-mask model answers one question at a time under the mask; `--dense-inference` evaluates the same weights with the mask off. |
| `scripts/sparse_bench.py` | `kernel`: one attention call at Llama-3.2-1B's shape (SDPA, Flex causal, Flex channel). `steps`: whole training steps, mask off and on. |
| `scripts/sparse_layout.py` | Token counts, kept blocks and predicted speed-ups from the tokenizer alone. |
| `tests/test_sparse.py` | Mask rules, block tables, FlexAttention against masked SDPA (outputs and gradients), training and generation with the mask. Three of these tests (G1) need a GPU. |

### What was checked without a GPU

* The test suite passes on CPU: 80 passed, 6 skipped. The skipped ones are the three G1 tests and
  three that need a GPU or the optional `flamingo` extra; on the GPU machine all of them should run.
* The block tables built from the layout equal the `BlockMask` that FlexAttention's own
  `create_block_mask` builds by evaluating the mask at every query-key pair.
* FlexAttention with the mask gives the same outputs and gradients as SDPA with the same mask
  written out as a boolean matrix.
* A channel model with the mask off gives the same logits as the plain SDPA model.
* Both training configs see the same samples in the same order (`order_hash` in `train_log.csv`).
* Training and evaluation in both modes, and the scripts in this folder, ran end to end with a
  tiny Llama and toy data.

### What we expect

Predictions from the fit above, assuming attention time shrinks with the share of kept blocks.
They are not measurements; G3 measures them.

| History steps per cycle | Tokens | Kept blocks | Attention share of a dense step | Predicted step speed-up |
|---:|---:|---:|---:|---:|
| 60 | 5,646 | 21.7% | 15% | 1.14× |
| 180 | 15,546 | 8.6% | 33% | 1.44× |
| 360 | 30,396 | 5.9% | 50% | 1.87× |
| 600 | 50,196 | 5.2% | 62% | 2.41× |

Even free attention would give at most about 2.6× at 50k tokens, because the other 38% of the
step stays. Only 2.3% of the causal blocks are full; the other kept blocks straddle a channel
boundary and evaluate the mask element by element, which costs some of the gain.

## 2. The experiments

The pass rules were fixed before any GPU data. Do not change them after seeing numbers, and do
not re-run an experiment to get a different answer; if something looks wrong, report it.

| | Measures | Pass rule | GPU | H100 time (estimate) |
|---|---|---|---|---|
| **G0** | The whole test suite on the GPU machine | No failure | A | 10 min, with G1 |
| **G1** | Compiled FlexAttention, bf16, forward and backward against masked SDPA at about 2.0k and 5.6k tokens, plus one training step of a small model | Output max error ≤ 2e-2; every gradient's max error ≤ 2% of the largest reference gradient | A | in G0 |
| **G2** | One attention call at 4 lengths: SDPA, Flex causal, Flex channel; 5 warm-up and 20 timed calls | Flex channel forward + backward ≥ **5×** faster than SDPA at 50k tokens | A | 15 min |
| **G3** | Whole training steps at 4 lengths, mask off and on, 3 repeats each | ≥ **1.8×** faster per step at 50k, peak memory ≤ 105% of dense | A | 15-20 min |
| **Gate** | Decides whether the channel arm of G5 runs | G1 passes, kernel ≥ **3×** at 50k, no out-of-memory at 50k | A | seconds |
| **G5** | Fine-tuning, dense and channel configs, 1,500 steps each, same seed and data order | Mean loss over the last 100 steps within 3% | dense: B; channel: A | dense 1.9-2.3 h, channel 0.8-2.3 h |
| **G6** | 300 questions each of stages 3 and 4, three evaluations: dense model; channel model with the mask; channel model with `--dense-inference` | Paired 95% interval of the difference includes 0, or the difference is at most 2 points (accuracy) / 0.02 (ROUGE-L) | after each G5 arm, same GPU | 25-40 min each |

* **The gate decides automatically** (`scripts/sparse_gate.py`). If it fails, GPU A stops and we
  fall back to option C: a training-free sparse prefill at inference time (the SpargeAttn
  family). Option C needs a dense fine-tuned model, which is why GPU B trains the dense arm
  whatever the gate says.
* **G4** (per-head attention recall on the dense model) is not in this round; its script is not
  written yet.
* **Both arms of G5 must run on the same GPU model.** All pass rules are ratios between two arms
  on the same card, so they hold on any GPU.
* **Timing.** Estimates are the H200 numbers times 1.1-1.3. G2 and G3 time is mostly compilation.
  A PCIe H100 is slower than the SXM version: add 20-30%.

| GPU A (`run_all.sh` first argument) | GPU B (second argument) |
|---|---|
| G0 + G1 → G2 → G3 → gate → (passed) channel arm 1,500 steps → 2 evaluations | waits for the data (minutes) → dense arm 1,500 steps → 1 evaluation |
| about 2.4-4.5 h | about 2.3-2.9 h |

With two GPUs the wall time is about 3 hours (2.6-4.7). With one GPU everything runs in a row:
about 5.5 hours, at most about 8.

## 3. How to run them

### 3.1 What the machine needs

| | Needed | Notes |
|---|---|---|
| GPU | 1 or 2 NVIDIA GPUs, Hopper (H100, H200) preferred | A training step at 50k tokens needs about 11 GiB. On an A100 everything runs but slower; we have no measurement. Below 40 GB set `SPARSE_EVAL_BATCH=1`. |
| Driver | supports CUDA 12.8 (driver 570 or newer) | Older driver: `export TORCH_INDEX=https://download.pytorch.org/whl/cu126` before setup. |
| Disk | about 30 GB free | data 18.8 GB, model 2.5 GB, venv about 7 GB, checkpoints under 1 GB. |
| C compiler | `gcc` (or `cc`) on `PATH` | Triton compiles FlexAttention with it. Without it G0 fails at the first compiled call. |
| Python | 3.10 or newer, or `uv` | `setup.sh` uses `uv` if it is on `PATH` (it fetches Python 3.12 itself), otherwise `python3 -m venv`. |
| Network | access to `huggingface.co` and `download.pytorch.org` | No Hugging Face token: the model is the public `unsloth/Llama-3.2-1B` copy, the data is a public dataset. |
| Session | `tmux` (or `nohup`) | The runs take hours; they must survive a closed SSH session. |

Everything this page creates goes to one work folder, `~/sparse_runs` by default. To use
another, `export SPARSE_WORK=/path/with/space` in every shell you use for these scripts.

### 3.2 Check the machine

```bash
git clone https://github.com/bowenwan6/efficient-tslm.git && cd efficient-tslm
bash scripts/sparse_runs/preflight.sh
```

It starts nothing. Check:

* **Which GPUs are free.** The second table lists processes on each GPU. Use cards with none; if
  the server is shared, ask before using a busy card.
* **GPU type and driver.** Note them; they go into the report.
* **Disk** at least 30 GB free, a **C compiler** found, **Hugging Face** answers `200`.

### 3.3 Set up

```bash
bash scripts/sparse_runs/setup.sh all
```

Three steps, each can be run alone and re-run safely:

| Step | Does | Ends with (in `~/sparse_runs/logs/queue.log`) |
|---|---|---|
| `setup.sh env` | venv in `~/sparse_runs/venv`, torch 2.9.1 (CUDA 12.8), the project with transformers 4.57.6, peft 0.21.2, liger-kernel 0.8.4; prints versions and GPUs | `SETUP_ENV_DONE` |
| `setup.sh model` | Llama-3.2-1B at a pinned revision into `~/sparse_runs/hf` | `SETUP_MODEL_DONE <path>` |
| `setup.sh data` | EngineMT-QA (18.8 GB) into `data/raw/enginemt` | `SETUP_DATA_DONE` |

* **Using your own environment.** `export SPARSE_PYTHON=/path/to/python` (conda or venv, Python
  3.10+) before `setup.sh env`; it installs into that Python instead of making a venv. Keep the
  export for every later command.
* **EngineMT-QA already on the machine.** `export ENGINEMT_DIR=/path/to/enginemt` (the folder
  with `time_series_data.h5`, `train_qa.jsonl`, `test_qa.jsonl`) before `setup.sh data`; it
  links that folder instead of downloading.
* Check the versions line: `torch 2.9.1+cu128 cuda 12.8 | transformers 4.57.6 | peft 0.21.2 |
  C compiler: /usr/bin/gcc`, and one `GPU i: NVIDIA H100 ...` line per card. If it says CUDA is
  not available, see [Troubleshooting](#39-troubleshooting).

### 3.4 Start the runs

Pick the two free GPUs from the preflight (here 0 and 1) and start once:

```bash
tmux new -d -s sparse "bash scripts/sparse_runs/run_all.sh 0 1"
```

Without tmux:

```bash
nohup bash scripts/sparse_runs/run_all.sh 0 1 > ~/sparse_runs/logs/run_all.out 2>&1 &
```

With one GPU, give it once: `run_all.sh 0`. You can log out; the runs keep going.

### 3.5 Watch progress

```bash
tail -f ~/sparse_runs/logs/queue.log
```

Every step writes one line, with the time in UTC. A healthy run looks like this (`<...>` stands
for your numbers):

```
[run_all 14:02:11] start: gpus 0 and 1, commit 1a2b3c4, work folder /home/you/sparse_runs
[gate 14:02:11] G0+G1 tests (gpu 0)
[setup 14:02:12] EngineMT-QA (files already in data/raw/enginemt are kept)
[setup 14:02:14] SETUP_DATA_DONE
[arm 14:02:14] g5_dense train start (gpu 1)
[gate 14:11:40] G0 rc=0 <n> passed in <s>s
[gate 14:11:40] G2 kernel
[gate 14:26:03] G2 rc=0 12 of 12 rows ok
[gate 14:26:03] G3 steps
[gate 14:43:55] G3 rc=0 longest input: speedup x<step speed-up>
G1 pass | G2 x<kernel speed-up> pass | G3 x<step speed-up> memory <ratio> pass | not ok: none
[gate 14:43:56] GATE_PASS: channel arm next on gpu 0
[arm 14:43:56] g5_channel train start (gpu 0)
[arm 16:10:30] g5_dense train rc=0 (step,loss,seconds,GiB) 1500,<loss>,<seconds>,<GiB>
[arm 16:41:02] eval 20261207-140214_g5_dense/eval_dense rc=0
[arm 16:41:02] g5_dense_DONE
...
[arm 17:30:12] g5_channel_DONE
[run_all 17:30:12] ALL_DONE
```

What to look at while it runs:

| File (in `~/sparse_runs`) | Shows |
|---|---|
| `logs/g0_pytest.log` | Test output; the end lists every test with PASSED, SKIPPED or FAILED. |
| `logs/g2_kernel.log`, `logs/g3_steps.log` | One line per length and variant, with times and speed-ups. |
| `results/gate.json` | The gate verdict and every number behind it. |
| `logs/g5_dense.log`, `logs/g5_channel.log` | One line per training step: loss, seconds, memory. |
| `runs/<time>_g5_*/train_log.csv` | The same as CSV. |
| `runs/<time>_g5_*/eval_*.log` | Evaluation progress. |

`nvidia-smi` should show one Python process on each GPU you gave.

### 3.6 When it is done

After `ALL_DONE` (or `GATE_FAIL` on GPU A and `g5_dense_DONE` on GPU B):

```bash
bash scripts/sparse_runs/pack.sh
```

It writes `~/sparse_runs/sparse_results_<time>.tar.gz` with the logs, CSVs, JSON files,
predictions and training logs, a `versions.txt` (Python packages, GPUs, driver, commit) and
`SHA256SUMS`; usually a few MB. **Send that archive to Bowen.** Keep `~/sparse_runs` (with the
checkpoints) until he confirms the results are complete; the checkpoints may be needed for G4 or
option C.

Write down for the report: GPU model (SXM or PCIe), driver, and anything unusual you saw.

### 3.7 Running one piece by hand

Each experiment can also be run alone, for example after fixing a problem. Load the settings
first, in bash:

```bash
source scripts/sparse_runs/env.sh        # sets PY, LLM, WORK, DENSE_CFG, CHANNEL_CFG; moves to the repo
export CUDA_VISIBLE_DEVICES=0
```

| Experiment | Command |
|---|---|
| G0 + G1 | `$PY -m pytest -rA -p no:cacheprovider` (G1 only: `$PY -m pytest -rA tests/test_sparse.py -k g1`) |
| G2 | `$PY scripts/sparse_bench.py kernel --tokenizer $LLM --out $WORK/results/kernel` |
| G3 | `$PY scripts/sparse_bench.py steps --config $CHANNEL_CFG --set model.llm_id=$LLM --out $WORK/results/steps` |
| Gate | `$PY scripts/sparse_gate.py --pytest-log $WORK/logs/g0_pytest.log --kernel-dir $WORK/results/kernel --steps-dir $WORK/results/steps --out $WORK/results/gate.json` |
| G5 + G6, one arm | `bash scripts/sparse_runs/arm.sh 0 dense` or `bash scripts/sparse_runs/arm.sh 0 channel` |
| G6, one evaluation | `$PY scripts/evaluate.py --config $CHANNEL_CFG --checkpoint $WORK/runs/<run>/checkpoint.pt --set model.llm_id=$LLM model.bf16_compute=false --per-stage 300 --batch-size 4 --out $WORK/runs/<run>/eval_channel` (add `--dense-inference` for the mask-off evaluation) |

`sparse_bench.py` takes `--history-steps 600` to measure only the longest input, and the gate
needs the 600 row in both CSVs. The step benchmark prints every recompilation when started with
`TORCH_LOGS=recompiles` (as `gate.sh` does).

### 3.8 Re-running after a failure

* A failed piece leaves its log; fix the cause, then run that piece by hand (3.7). The gate
  reads the newest CSV in each results folder.
* `arm.sh` has no resume: a stopped training arm starts over from step 0. Delete or rename the
  stopped run's folder in `~/sparse_runs/runs` first, so `pack.sh` and the comparisons pick the
  complete one.
* An experiment that finished and produced its numbers is not re-run, even if the numbers are
  disappointing.

### 3.9 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `CUDA is not available` after setup | The driver is older than the torch build. `export TORCH_INDEX=https://download.pytorch.org/whl/cu126`, then `setup.sh env` again. |
| G0 fails with `Failed to find C compiler` or `CC` errors | Triton needs gcc: install it (`sudo apt install gcc`, or `conda install -c conda-forge gcc`) or `export CC=/path/to/gcc`. |
| Downloads from Hugging Face hang or fail | `export HF_ENDPOINT=<a Hugging Face mirror you trust>` and re-run `setup.sh model` / `setup.sh data`, or copy the model folder and the three data files from another machine (`ENGINEMT_DIR`). |
| `OutOfMemoryError` in an evaluation | Retried at batch 1 automatically (the first attempt is kept as `eval_*.oom.log`). On a card below 40 GB start with `SPARSE_EVAL_BATCH=1`. |
| `OutOfMemoryError` in training or G3 | Not expected (about 11 GiB at 50k). Check `nvidia-smi` for other processes on that card. |
| Many recompilations, or `torch._dynamo hit config.recompile_limit` in a log | Report it: FlexAttention fell back to an uncompiled path and the timings are not valid. |
| `GATE_FAIL` | Not an error of yours: GPU A stops by design. Let GPU B finish, then pack and send. |
| G1 tests listed as SKIPPED in `g0_pytest.log` | The tests did not see a GPU: check `CUDA_VISIBLE_DEVICES` and `nvidia-smi`. |
| `run setup.sh env and setup.sh model first` | `run_all.sh` found no Python at `$SPARSE_PYTHON` / `~/sparse_runs/venv`, or no `llm_path`. Same `SPARSE_WORK` and `SPARSE_PYTHON` in every shell? |

### 3.10 Dry run on a laptop (optional)

The scripts can run end to end on a CPU with a tiny model and toy data, to check the plumbing (not
the numbers). Put the overrides in a file and point `SPARSE_DRY_ENV` at it; `env.sh` reads it
last:

```bash
LLM=/path/to/a/tiny/llama            # e.g. a 2-layer Llama with the Llama-3.2 tokenizer
export SPARSE_SKIP_DOWNLOAD=1 HF_HUB_OFFLINE=1
BENCH_ARGS="--history-steps 2 4"
TRAIN_EXTRA="data.root=/path/to/toy data.split=/path/to/toy_split.json data.history_steps_per_cycle=8 train.max_steps=4"
DATA_EXTRA="data.root=/path/to/toy data.split=/path/to/toy_split.json data.history_steps_per_cycle=8"
EV="--per-stage 2 --batch-size 2"
GATE_ARGS="--expect-steps 4"
```

On a CPU the gate fails by design (the GPU tests are skipped).

## 4. Reading the results

Bowen does this after receiving the archive; the commands are here so anyone can check.

**G1-G3 and the gate.** `results/gate.json` has every verdict and the numbers behind it. The CSVs
in `results/kernel` and `results/steps` have every length (`scripts/plot_memory.py` and the W&B
import read the step CSV like a memory sweep).

**G5.** Loss curves of the two arms on the same samples:

```bash
python scripts/compare_runs.py curves --ref runs/<time>_g5_dense --runs runs/<time>_g5_channel \
    --out results/g5_curves.json --plot results/g5_curves.png
```

G5 passes when `same_order` is true and `tail_rel_diff` (the last 100 steps) is at most 0.03. The
other curve checks in that script are Technique 1 rules and do not decide G5.

**G6.** Question by question, paired:

```bash
python scripts/compare_runs.py accuracy --ref runs/<time>_g5_dense/eval_dense --run runs/<time>_g5_channel/eval_channel
python scripts/compare_runs.py accuracy --ref runs/<time>_g5_channel/eval_channel --run runs/<time>_g5_channel/eval_channel_dense_inference
```

The first is G6 (does training and answering with the mask lose accuracy?). The second shows
whether the channel-trained model needs the mask at inference. Each group (`closed` = stage 3
accuracy, `open` = stage 4 ROUGE-L) has `difference` and `ci95`. G6 passes when `ci95` contains 0
or `|difference|` ≤ 0.02. The script's own `verdict` uses tighter Technique 1 tolerances; for G6
use the rule above. Stage 3-4 test questions come from only 15 independent window groups, so
expect wide intervals.

### Files in the work folder

```
~/sparse_runs/
├── venv/  hf/  llm_path              environment, model cache (not sent back)
├── logs/                             queue.log, g0_pytest.log, g2_kernel.log, g3_steps.log, gate.log,
│                                     g5_dense.log, g5_channel.log, versions.txt
├── results/
│   ├── kernel/<time>_sparse_kernel.csv (+ .env.json: GPU, versions, settings)
│   ├── steps/<time>_sp_lora_p4_history_channel_steps.csv (+ .env.json)
│   └── gate.json
└── runs/
    ├── <time>_g5_dense/       train_log.csv, summary.json, config.json, checkpoint.pt (kept here),
    │                          eval_dense/ (metrics.json, predictions.jsonl), eval_dense.log
    └── <time>_g5_channel/     the same, with eval_channel/ and eval_channel_dense_inference/
```

# Channel block-sparse attention on one H200 (Technique 4)

December 9, 2026. One H200 (141 GB), PyTorch 2.9.1 (CUDA 12.8), Transformers 4.57.3, bf16.
Llama-3.2-1B is `unsloth/Llama-3.2-1B` at revision `9535bd9b`. The code is `main` after #13; the
sparse code of #9 is unchanged there.

The commands are G0 to G3 and the gate of
[`scripts/sparse_runs/gate.sh`](../../scripts/sparse_runs/gate.sh), run alone on the card. G5 and
G6 (fine-tuning and accuracy) did not fit in this window.

Inputs are stage-3 prompts over a 10-cycle history with random series
(`enginemt_history_sample`), patch size 4, at the shape of Llama-3.2-1B (32 heads, 8 KV heads,
head dimension 64).

## Verdicts

The rules were fixed before any GPU data ([`scripts/sparse_runs/README.md`](../../scripts/sparse_runs/README.md)).

| Check | Rule | H200 (this run) | A100, Dec 6 ([coffee_inference](../coffee_inference/README.md)) |
|---|---|---|---|
| G1 | the three GPU tests pass; no failure in the suite | pass (119 passed; 2 skipped: the `flamingo` extra and Liger) | pass |
| G2 | kernel forward + backward ≥ 5× SDPA at 50,196 tokens | **2.39×**: fail | 1.20×: fail |
| G3 | training step ≥ 1.8× at 50k, peak memory ≤ 105% | **1.52×**, 100.3%: fail | 1.07×, 100.3% reserved: fail |
| Gate | G1 passes and kernel ≥ 3× at 50k | fail: the channel arm (G5) is not trained | fail |

`scripts/sparse_gate.py` counted its own unit tests (named `test_g1_...`) as GPU tests: 6 instead of
3. It therefore reported G1 as failed, here as on the A100. This branch counts only
`tests/test_sparse.py`. [`gate.json`](gate.json) was recomputed with the fix from the same logs.
G2, G3 and the gate do not change.

## The attention kernel

One call of forward and backward, 5 warm-up and 20 timed calls
([`kernel/`](kernel/)). SDPA runs its flash backend.

| Tokens | Kept blocks (full) | SDPA | Flex, causal | Flex, channel mask | Channel against SDPA | Channel against Flex causal |
|---:|---:|---:|---:|---:|---:|---:|
| 5,646 | 21.7% (0%) | 2.10 ms | 4.15 ms | 4.32 ms | 0.49× | 0.96× |
| 15,546 | 8.6% (1.1%) | 12.95 ms | 22.84 ms | 14.53 ms | 0.89× | 1.57× |
| 30,396 | 5.9% (1.9%) | 47.12 ms | 75.07 ms | 28.09 ms | 1.68× | 2.67× |
| 50,196 | 5.2% (2.3%) | 126.27 ms | 190.00 ms | 52.76 ms | **2.39×** | 3.60× |

Outputs match SDPA within 7.8e-3 where checked (up to 16k tokens). Building the block mask takes
1.8 ms.

## Whole training steps

Batch 1, LoRA, the Technique 1 memory switches; 3 warm-up and 5 timed steps, 3 repeats, mask off
and on alternating ([`steps/`](steps/)).

| Tokens | Dense step | Channel step | Speed-up | Planned prediction | Peak memory, dense / channel |
|---:|---:|---:|---:|---:|---:|
| 5,647 | 201 ms | 243 ms | 0.83× | 1.14× | 3.53 / 3.54 GiB |
| 15,547 | 650 ms | 727 ms | 0.89× | 1.44× | 4.70 / 4.71 GiB |
| 30,397 | 1,699 ms | 1,426 ms | 1.19× | 1.87× | 6.78 / 6.79 GiB |
| 50,197 | 3,804 ms | 2,496 ms | **1.52×** | 2.41× | 9.55 / 9.58 GiB |

The dense step at 50k tokens matches the fit to the Nov 8 H200 measurements (3.83 s predicted).

## What limits the gain

- **The kernel times explain the step times.** Gradient checkpointing runs each layer's forward
  twice, so a step is the rest of the model plus 16 layers × (attention forward + forward and
  backward).
  - With the measured kernel times, this predicts the channel step within 0.6% at 15k to 50k
    tokens, and within 6% at 5.6k.
  - Attention is 67% of a dense step at 50k tokens; the plan assumed 62%. Even free attention would
    make a step at most 3.06× faster there.
- **Most of what the mask saves is lost against SDPA's kernel.** Against FlexAttention with a plain
  causal mask, the channel mask is 3.6× faster at 50k tokens. But Flex causal itself takes 1.5× as
  long as SDPA's flash kernel (190 against 126 ms; 190 against 286 TFLOP/s).
- **Most kept blocks are partial.** Of the 5.2% of blocks kept at 50k tokens, 2.3% are full. The
  other 2.9% straddle a channel boundary, and FlexAttention evaluates the mask element by element
  there.
- **Below about 20k tokens the mask is slower than dense attention.**
- **The H200 gains more than the A100:** 2.39× against 1.20× for the kernel, 1.52× against 1.07×
  per step.

Not tested here: aligning each channel's tokens to the 128-token block so that every kept block is
full; FlexAttention tile options (`--kernel-options`).

## Files

| Path | Contents |
|---|---|
| `kernel/*.csv` | Kernel timings. Its `.env.json` records the GPU, versions and inputs. |
| `steps/*.csv` | Step timings, in the columns of `scripts/memory_sweep.py` plus the mask columns. |
| `gate.json` | The verdicts. |
| `logs/g0_pytest_summary.log` | The G1 lines and the summary line of the GPU test run. |
| `logs/g2_kernel.log`, `logs/g3_steps.log` | The printed tables. |

To recompute the verdicts:

```bash
python scripts/sparse_gate.py --pytest-log results/2026-12-09_h200_sparse/logs/g0_pytest_summary.log \
  --kernel-dir results/2026-12-09_h200_sparse/kernel --steps-dir results/2026-12-09_h200_sparse/steps
```

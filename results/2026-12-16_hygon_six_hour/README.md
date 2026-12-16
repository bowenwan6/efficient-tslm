# Hygon single-component ablation

The December 16, 2026 run tested whether each memory or speed optimization helps on its own when added to the repaired Fix 1 training baseline. It also measured several inference changes on a shared trained checkpoint. The training and inference benchmarks address separate questions and use separate metric tables.

## Training design

The seven arms used HCU 1–7 on the same Hygon server. Each candidate changed one setting from R0. Runs used the pinned Llama-3.2-1B revision `9535bd9b1d1dea6acafbdc4813b728796aeb28da`, the same question bank, and batch size 8. Within each seed the arms started from the same base model and seed-controlled initialization and used the same data shuffle. Every arm started with a 20-step smoke test, then restarted for a 300-step benchmark and a one-epoch fit. The queue evaluated the trained weights under the same inference configuration and repeated the fit and evaluation with new seeds as time allowed.

| HCU | Arm | Single change from R0 | Peak reserved GiB | Samples/s | Completed seeds | Own | Far | Swap |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | R0 | Reference | 30.09 | 13.66 | 11 | 43.57% | 16.06% | 44.37% |
| 2 | SDPA | LLM attention implementation | 28.46 | 13.42 | 11 | 46.02% | 15.05% | 46.90% |
| 3 | Answer-only logits | Compute logits at supervised positions | 22.92 | 15.25 | 13 | 46.48% | 14.24% | 47.81% |
| 4 | LLM gradient checkpointing | Recompute LLM activations in backward | 12.22 | 10.64 | 9 | 43.57% | 16.06% | 44.37% |
| 5 | BF16 LoRA | Compute the LoRA branch in BF16 | 26.25 | 15.97 | 13 | 44.79% | 14.98% | 44.66% |
| 6 | Encoder checkpointing | Recompute time-series encoder activations in backward | 29.96 | 13.62 | 11 | 43.57% | 16.06% | 44.37% |
| 7 | MLP tiling | Tile the decoder MLP at 128 tokens | 23.82 | 7.09 | 6 | 41.55% | 19.73% | 42.39% |

Training throughput and peak reserved memory come from the final row of the 300-step benchmark. Quality is the arithmetic mean of the pooled metrics on seeds 0–5, the six seeds shared by all seven arms. Own is original-series accuracy. Far and Swap measure how often the model follows the new answer among examples whose correct answer changed after the far shift or series swap.

Answer-only logits reduced peak reserved memory by 7.17 GiB and increased throughput by 11.6%. Own and Swap rose by 2.91 and 3.44 percentage points. Far fell by 1.82 points. LLM checkpointing saved 17.87 GiB with a 22.1% throughput cost and matched the R0 quality means at the reported precision. BF16 LoRA led training throughput. These figures are specific to this hardware, batch size and question bank.

## Fixed-checkpoint inference screening

Benchmarks cover end-to-end generation with the time-series encoder and projector included. The comparisons below use batch size 1, up to four generated tokens, and the reference and candidate from the same card and job. Each row has its own reference to account for card-to-card timing differences.

| Comparison | Reference → candidate p50 (ms) | Reference → candidate requests/s | Reference → candidate peak reserved GiB |
|---|---:|---:|---:|
| Eager → SDPA | 112.2 → 94.3 | 8.90 → 10.50 | 2.66 → 2.58 |
| Untiled → tiled MLP | 99.7 → 104.4 | 9.98 → 9.59 | 2.58 → 2.58 |
| Unmerged → merged LoRA | 94.1 → 56.4 | 10.64 → 17.82 | 2.58 → 2.72 |

The archived TS controls include target-channel masking, random-channel masking, and reversals whose correct answers change. The standalone inference quality sweep and the long-context batch and sparse comparisons produced no artifacts in this run.

## Inputs, environment, and limitations

- The queue used the existing validation bank with 21,515 training questions and 2,084 test questions. The pinned EngineMT-QA question download needed to generate the canonical computed v3 bank failed. Treat the quality results as screening results.
- The DTK 26.04 image uses an isolated Python environment with vendor PyTorch, Triton and FlashAttention. `pip check` and a BF16 SDPA test passed on Hygon before the queue launched.
- Some training runs printed a warning that PyTorch lacked its memory-efficient attention implementation. Report the SDPA setting as tested on this Hygon build.
- The queue ran from 15:12:30 to its six-hour budget at 21:12:30 on December 16, 2026 (UTC+8). All seven workers exited normally. The GPU 0 workload was outside the queue.

## Reproduction and artifact layout

The run snapshot contains the Hygon Dockerfile, input preparation, launcher, inference harness, training code and configurations used at run time. The host-specific paths are declared in `hygon-overnight/six_hour.sh`. The resolved configurations under each arm also record the parameters used for each stage.

The results archive contains the worker logs, benchmark CSVs, resolved configurations, per-seed summaries, evaluation metrics and predictions, and the completed inference outputs. The four checkpoint archives contain all 88 saved `checkpoint.pt` files. During longer runs the training loop overwrote the same checkpoint path periodically, so these are the saved files present when the queue finished.

Download the artifacts for the commit, verify them with `sha256sum -c SHA256SUMS`, and extract the results and all four checkpoint archives into the same directory to restore the run tree. Run `sha256sum -c checkpoints.sha256` from that directory to check individual checkpoints. The base Llama weights and original EngineMT data are referenced inputs and are acquired separately.

[Checkpoint archives and download instructions](https://github.com/bowenwan6/efficient-tslm/releases/tag/hygon-six-hour-20261216)

[Per-seed quality metrics](quality-by-seed.csv)

# Hygon follow-up and single-component ablations

This record covers the follow-up experiments started December 17, 2026, in the Hygon server's local time. The [previous six-hour run](../2026-12-16_hygon_six_hour/README.md) provides the original R0 comparison and the checkpoint used for the inference screenings.

## Follow-up single-component training

Every arm starts from R0 with seed 0, batch size 8 and the same validation bank and training order. Memory is peak reserved device memory. Throughput and runtime are measured over 300 steps. Quality uses 2,084 original test questions, with 763 Far and 1,297 Swap cases where the correct answer changed. The R0 throughput was measured again in the follow-up. Its quality comes from the previous seed-0 one-epoch R0 run.

| Arm | Peak reserved GiB | Samples/s | 300-step seconds | Own | Far | Swap |
|---|---:|---:|---:|---:|---:|---:|
| R0 default allocator | 30.09 | 13.82 | 173.7 | 48.27% | 9.70% | 52.04% |
| R0 with expandable segments | — | — | — | — | — | — |
| R0 with Liger | 28.41 | 14.63 | 164.0 | 43.76% | 16.51% | 46.18% |
| R0 with fused loss | 22.91 | 13.83 | 173.5 | 49.23% | 10.88% | 53.20% |
| R0 with Sparse Attention | 23.91 | 13.22 | 181.5 | 44.53% | 12.98% | 45.64% |

The Hygon PyTorch allocator preflight reported that expandable segments are unsupported and skipped the benchmark. The three other candidates finished 2,689 steps and evaluation. Fused loss used 7.18 GiB less than R0 and had similar training throughput in this one-seed comparison. Liger improved throughput with lower Own and Swap. Sparse lowered training memory and also lowered throughput, Own and Swap.

## Fixed-checkpoint Dense inference

All arms used the same one-epoch R0 checkpoint and the same evaluation items. The following throughput and latency are for batch 1 and at most four generated tokens. Quality uses the existing validation bank.

| Arm | p50 / p95 ms | Requests/s | Peak reserved GiB | Own | Far | Swap |
|---|---:|---:|---:|---:|---:|---:|
| Eager | 113.6 / 116.1 | 8.79 | 2.66 | 45.96% | 10.27% | 47.78% |
| SDPA | 96.5 / 103.9 | 10.13 | 2.58 | 46.09% | 11.30% | 47.78% |
| Eager + LoRA merge | 75.8 / 76.7 | 13.18 | 2.72 | 46.48% | 10.27% | 47.38% |
| SDPA + LoRA merge | 58.7 / 59.1 | 17.11 | 2.72 | 45.96% | 10.27% | 48.39% |

All three candidates passed the paired Own noninferiority gate at a 3 percentage point margin. SDPA plus merge cut median latency by 48.3% at batch 1. At batch 8, eager plus merge led this comparison at 35.72 requests/s. The raw results include both batch sizes and generation lengths.

## Sparse inference and time-series controls

The Sparse mask was applied to the same trained Dense checkpoint. At batch 1 and four generated tokens, Sparse was slower and reserved more memory at all three measured history lengths.

| Samples per history cycle | Dense → Sparse p50 ms | Dense → Sparse peak reserved GiB |
|---:|---:|---:|
| 60 | 91.7 → 113.9 | 2.58 → 2.86 |
| 180 | 93.9 → 116.8 | 2.66 → 3.16 |
| 600 | 127.5 → 165.8 | 2.96 → 4.02 |

On the short-input quality subset, the Dense arm scored 48.05% Own, 10.99% Far and 45.96% Swap. The Sparse arm scored 43.36%, 8.79% and 37.27%. The paired Own loss was 4.69 points with a 95% interval of −0.78 to 10.16 points, yielding an inconclusive gate. This quality subset covered short inputs.

On the one-epoch R0 checkpoint the A1 attention-share rule did not pass and the A2 series-masking rule passed. In the separate 512-question input masking test, Own was 48.05%, target-channel masking scored 43.55%, and random-channel masking scored 43.95%. The 126 reversal examples whose answer changed scored 38.89%.

## Official computed v3 training

The generated v3 bank contains 27,796 training questions and 3,362 test questions, split by engine. Fix 1 ran eight epochs, 27,792 optimizer steps, and 222,336 training samples on HCU 4 in 209.2 minutes. Mean training throughput was 17.71 samples/s and peak reserved memory was 17.48 GiB.

| Checkpoint | Own | Far | Swap |
|---|---:|---:|---:|
| Fix 1, official v3, 8 epochs | 97.26% | 93.01% | 97.09% |

These scores use the official v3 test bank with the newly trained checkpoint. The earlier one-epoch inference screening used a separate checkpoint and validation bank. The final 3090 inference comparison remains pending.

## Artifacts

The results archive preserves both batches' raw logs, predictions, timing measurements, configurations, status files, and launch scripts. It also includes the initial container mount failure logs and the v3 preparation logs. The archive contains 159 files, including 19 logs. The release also holds all 13 saved checkpoints and their individual SHA-256 hashes.

Download the [raw results and logs](run-results-and-logs.tar.gz) or open the [release with the checkpoint archive](https://github.com/bowenwan6/efficient-tslm/releases/tag/hygon-followup-20261217). The [checkpoint hashes](checkpoints.sha256) retain the original run paths. The [archive checksums](SHA256SUMS) cover all release assets listed in the manifest.

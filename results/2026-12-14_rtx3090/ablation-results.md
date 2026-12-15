# RTX 3090 overnight results

## Overnight reverse ablation

RTX 3090 GPU 2. All valid arms ran 300 steps with seed 0, microbatch 1, accumulation 8, and matching sample order.

| Arm | Peak reserved GiB | Samples/s | Status |
|---|---:|---:|---|
| r6 | 3.00 | 2.38 | reference |
| no_tiles | 3.04 | 4.60 | pass |
| no_encoder_gc | 3.00 | 2.54 | pass |
| no_gc | 3.26 | 2.92 | pass |
| no_bf16 | 3.02 | 2.38 | pass |
| full_logits | 5.25 | 2.42 | pass |
| no_sdpa | 3.20 | 2.22 | pass |
| combined | 3.04 | 4.43 | pass |

Single-arm candidates meeting the resource threshold: no_tiles, no_encoder_gc. The combined run met the same resource threshold. Numerical parity, accuracy, and time-series evaluations remain pending.

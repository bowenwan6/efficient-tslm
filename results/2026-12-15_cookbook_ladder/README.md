# Fixed TSLM cumulative training ladder (R0–R9)

The December 15, 2026 runs start with the repaired TSLM and progressively enable training optimizations.
R0–R6 use an RTX 3090 for training and profiling. The R6 checkpoint was evaluated on an RTX A4000.
R7–R9 use RTX A4000s for training, profiling, and evaluation. Each rung is trained independently
from the same initialization recipe and seed. “Cumulative” refers to configuration switches.

| Rung | Change | Training GPU | Controlled GiB | Controlled samples/s | Target GiB | Target samples/s | Own | Far |
|---|---|---|---:|---:|---:|---:|---:|---:|
| R0 | Fixed TSLM | RTX 3090 | 16.33 | 8.50 | OOM | — | 47.31% | 11.80% |
| R1 | SDPA | RTX 3090 | 12.71 | 9.53 | 22.69 | 9.46 | 44.48% | 15.99% |
| R2 | Answer-only logits | RTX 3090 | 8.98 | 5.60 | 14.76 | 7.14 | 50.29% | 7.99% |
| R3 | LLM gradient checkpointing | RTX 3090 | 3.67 | 4.46 | 4.29 | 8.03 | 47.60% | 12.84% |
| R4 | BF16 LoRA compute | RTX 3090 | 3.50 | 4.84 | 3.75 | 9.46 | 39.59% | 24.64% |
| R5 | Encoder checkpointing | RTX 3090 | 3.44 | 9.30 | 3.67 | 9.44 | 38.68% | 38.40% |
| R6 | Tiled MLP, chunk 128 | RTX 3090 | 3.29 | 6.85 | 3.38 | 7.26 | 43.09% | 11.40% |
| R7 | Liger | RTX A4000 | 3.23 | 5.74 | 3.26 | 6.10 | 41.41% | 28.57% |
| R8 | Fused loss replaces Answer-only | RTX A4000 | 3.23 | 4.91 | 3.26 | 5.54 | 46.64% | 14.29% |
| R9 | R8 with expandable allocator segments | RTX A4000 | 2.93 | 4.97 | 3.16 | 5.55 | 40.88% | 24.25% |

GiB is the peak PyTorch device memory reserved. Controlled profiling used microbatch 4 for
300 steps. Target profiling used microbatch 8 for 20 steps. The one-epoch quality runs used
seed 0, microbatch 4, gradient accumulation 2, and 2,689 optimizer steps with a matched sample
order. Own is accuracy on 2,084 original validation questions. Far is the share following the
recomputed answer on 763 changed-answer examples. This validation bank holds out training engines.

On the RTX 3090, SDPA was the first measured rung to fit target microbatch 8. Adding LLM gradient
checkpointing at R3 brought target peak reserved memory from 14.76 GiB to 4.29 GiB relative to R2.
Own and Far fluctuate across this one-seed ladder. The R6-to-R7 transition changes GPUs, so the
main table cannot isolate the effect of Liger on speed. The archive also contains an A4000
controlled profile at R6 (3.29 GiB, 4.94 samples/s).

- [Machine-readable summary](ladder.csv), including train/eval hardware and one-epoch resource measurements.
- [Run records](run-records.tar.gz), including resolved configs, status, metrics, per-question
  predictions where archived, and logs. User-specific path prefixes and GPU UUIDs were redacted.
  Paths inside the records describe the original runs. The R0/R1 reused evidence is under
  `r0-r1-reused/`, the R6 cross-device evaluation is under `a4000-r6-cross-device/`, and the completed
  R7–R9 reruns are under `a4000-r7-r9/`.
- [Archive checksums](SHA256SUMS).

# RTX 3090 reverse ablation, December 14–15, 2026

Single RTX 3090 runs based on repository commit `008a62f`. Memory figures are peak reserved GPU memory. Throughput is in samples per second.

## Smoke and reverse ablation

The initial `r6` smoke test completed 20 optimizer steps and 160 samples at 3.00 GiB peak reserved. The 300-step comparisons below used seed 0, microbatch 1, gradient accumulation 8, and matched sample order.

| Configuration | Optimization removed | Peak reserved (GiB) | Samples/s |
|---|---|---:|---:|
| `r6` | Reference | 3.00 | 2.38 |
| `no_tiles` | MLP tiling | 3.04 | 4.60 |
| `no_encoder_gc` | Encoder gradient checkpointing | 3.00 | 2.54 |
| `no_gc` | Gradient checkpointing | 3.26 | 2.92 |
| `no_bf16` | BF16 | 3.02 | 2.38 |
| `full_logits` | Selective logits | 5.25 | 2.42 |
| `no_sdpa` | SDPA | 3.20 | 2.22 |
| `combined` | MLP tiling and encoder gradient checkpointing | 3.04 | 4.43 |

Throughput for `no_gc` is provisional because the GPU was shared during that run.

## Microbatch 8

| Phase | `r6` peak GiB | `no_tiles` peak GiB | `r6` samples/s | `no_tiles` samples/s |
|---|---:|---:|---:|---:|
| Smoke, 20 steps | 3.66 | 3.92 | 7.23 | 9.45 |
| Benchmark, 300 steps | 3.66 | 3.92 | 7.57 | 10.08 |

Removing MLP tiling increased throughput by 33.2% and peak reserved memory by 0.26 GiB in the 300-step comparison.

## One-epoch quality

Each arm trained for 3,474 optimizer steps at microbatch 8. Within each seed, both arms used the same sample order and training schedule.

| Seed | Configuration | Own accuracy | Far follows | Swap follows | Cookbook accuracy verdict |
|---:|---|---:|---:|---:|---|
| 0 | `r6` | 43.3% | 16.6% | 44.5% | Reference |
| 0 | `no_tiles` | 50.6% | 11.0% | 52.7% | No loss |
| 1 | `r6` | 50.8% | 14.9% | 55.0% | Reference |
| 1 | `no_tiles` | 43.0% | 17.0% | 47.5% | Loss |

The accuracy verdict for `no_tiles` varied by seed. The `no_encoder_gc` and combined runs completed resource measurements. Their quality evaluations are pending. The seed 0 near, scale, and lower perturbation results are in [quality-results.md](quality-results.md).

## Code and run artifacts

- [run3090.py](run3090.py), [run_ablation.py](run_ablation.py), [run_batch.py](run_batch.py), and [run_quality.py](run_quality.py) are the scripts used for these runs.
- [run-artifacts.zip](run-artifacts.zip) preserves the run directory layout, configurations, CSV traces, logs, evaluation metrics, paired verdicts, per-example predictions, and progress scripts. Model weights and checkpoints are omitted.
- [Ablation notes](ablation-results.md), [batch notes](batch-results.md), and [quality notes](quality-results.md) contain the original result summaries.

To reproduce the runs, place `run3090.py` at the repository root, use a fresh output directory, point the scripts to the repository, and update the recorded model and data paths for your machine.

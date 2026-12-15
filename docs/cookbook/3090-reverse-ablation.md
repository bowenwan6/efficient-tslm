# RTX 3090 reverse ablation

On a single RTX 3090 at microbatch 8, disabling MLP tiling improved throughput by 33.2% and raised peak reserved VRAM by 0.26 GiB. The one-epoch accuracy check passed for seed 0 and failed for seed 1.

## What ran

- Ran a 20-step `r6` smoke test, then screened five single changes and one combined configuration on one RTX 3090. Each screening arm ran 300 steps with seed 0, microbatch 1, gradient accumulation 8, and matching sample order.
- Benchmarked `r6` and `no_tiles` (MLP tiling disabled) for 300 steps at microbatch 8, then trained each for one epoch (3,474 optimizer steps) with seeds 0 and 1. Each pair used the same samples and training schedule.

## Results

| 300-step screen | Peak reserved VRAM (GiB) | Samples/s |
| --- | ---: | ---: |
| `r6` | 3.00 | 2.38 |
| `no_tiles` | 3.04 | 4.60 |
| `no_encoder_gc` | 3.00 | 2.54 |
| `no_gc` | 3.26 | 2.92 |
| `no_bf16` | 3.02 | 2.38 |
| `full_logits` | 5.25 | 2.42 |
| `no_sdpa` | 3.20 | 2.22 |
| `no_tiles` + `no_encoder_gc` | 3.04 | 4.43 |

`no_tiles` and `no_encoder_gc` met the screening resource threshold, as did their combination. Another job shared the GPU during `no_gc`, so treat its throughput as provisional.

At microbatch 8, both configurations fit on one 24 GiB RTX 3090. Disabling tiling raised throughput from **7.57 to 10.08 samples/s (+33.2%)** and peak reserved VRAM from **3.66 to 3.92 GiB**.

| Seed | Own accuracy (`r6` → `no_tiles`) | Far follows | Swap follows | Cookbook accuracy verdict |
| ---: | --- | --- | --- | --- |
| 0 | 43.3% → 50.6% | 16.6% → 11.0% | 44.5% → 52.7% | No loss |
| 1 | 50.8% → 43.0% | 14.9% → 17.0% | 55.0% → 47.5% | Loss |

# Experiment log, December 14–15, 2026

| When | What we ran | Outcome |
|---|---|---|
| Dec 14–15, single RTX 3090 | 20-step r6 smoke test. 300-step reverse ablation at microbatch 1. Matched r6 vs no_tiles benchmark at microbatch 8. | The smoke passed. At microbatch 8, disabling tiling raised throughput by 33.2% and peak reserved memory by 0.26 GiB. |
| Dec 15, single RTX 3090 | r6 vs no_tiles for one epoch with seeds 0 and 1. | Accuracy gate passed for seed 0 and failed for seed 1. |
| Dec 15, Multilingual RTX A4000 GPUs 4–7 | Separate matched r6 pairs for no_encoder_gc seeds 0 and 1, no_tiles seed 2, and combined seed 0. Each arm ran a 20-step smoke and a 300-step benchmark at microbatch 8. | All four pairs completed the benchmark. no_tiles and combined improved throughput by about 30%. no_encoder_gc alone gave no material speedup. |
| Dec 15, same A4000 batch | The four epoch runs were interrupted at approximately 1,540–1,620 steps. | Their 300-step results were retained. The interrupted epochs lacked final checkpoints and quality results. |
| Dec 15, A4000 GPUs 6–7 | Reran the epoch stage for no_tiles seed 2 and combined seed 0. Evaluated both arms in each pair on own, far and swap. | Both pairs completed. no_tiles had an unclear accuracy verdict and combined had a loss. |

The epoch comparisons used the same model variant, data and order within each pair, with only the selected optimization switches changed. The A4000 evaluations used 3,362 original questions per model. The quality decisions above compare with r6. The cookbook's formal Dense comparison uses the first trainable rung.

The [results tables](README.md) link to the evidence archive. It contains the A4000 configs, CSV traces, train/eval logs, predictions and paired verdicts. The local backup holds generated checkpoints.

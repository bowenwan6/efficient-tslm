# Dense reverse ablation on RTX A4000 and RTX 3090

We started with the dense `r6` cookbook configuration and removed MLP tiling (`no_tiles`), encoder gradient checkpointing (`no_encoder_gc`), or both (`combined`). Each pair used a single GPU, the same seed and sample order, and effective batch 8.

**Decision.** Keep `r6` as the Dense reference for the next stage. The faster candidates did not clear the accuracy gate consistently. Cookbook acceptance against the first trainable rung and the Sparse Attention comparison remain open.

## Training efficiency

300 optimizer steps, microbatch 8. Memory is PyTorch peak reserved GPU memory. Each change compares runs on the same GPU.

| GPU | Seed | Candidate | Peak reserved GiB (r6 → candidate) | Samples/s (r6 → candidate) | Throughput change |
|---|---:|---|---:|---:|---:|
| RTX 3090 | 0 | no_tiles | 3.66 → 3.92 | 7.57 → 10.08 | +33.2% |
| RTX A4000 | 0 | no_encoder_gc | 3.66 → 3.74 | 5.55 → 5.56 | +0.2% |
| RTX A4000 | 1 | no_encoder_gc | 3.66 → 3.74 | 5.54 → 5.54 | 0.0% |
| RTX A4000 | 2 | no_tiles | 3.66 → 3.92 | 5.55 → 7.20 | +29.7% |
| RTX A4000 | 0 | combined | 3.66 → 4.00 | 5.49 → 7.17 | +30.6% |

## One-epoch accuracy and time-series evaluation

3,474 optimizer steps per arm. Entries show `r6` → candidate. Own accuracy covers the original test questions. Far and Swap follow rates measure whether answers follow the recomputed labels after a large value shift or a series replacement. The accuracy gate uses the paired 95% interval for the loss in own accuracy, with a 3 percentage point margin.

| GPU | Seed | Candidate | Own accuracy | Far follows | Swap follows | Accuracy gate vs. r6 |
|---|---:|---|---:|---:|---:|---|
| RTX 3090 | 0 | no_tiles | 43.3% → 50.6% | 16.6% → 11.0% | 44.5% → 52.7% | No loss |
| RTX 3090 | 1 | no_tiles | 50.8% → 43.0% | 14.9% → 17.0% | 55.0% → 47.5% | Loss |
| RTX A4000 | 2 | no_tiles | 49.08% → 44.85% | 9.15% → 22.63% | 52.47% → 48.45% | Unclear |
| RTX A4000 | 0 | combined | 47.53% → 42.27% | 5.66% → 18.47% | 50.92% → 46.12% | Loss |

On A4000, the paired accuracy loss interval was 2.59–5.83 percentage points for `no_tiles` and 3.66–6.87 for `combined`. Far improved in both A4000 pairs while Swap declined. The `no_encoder_gc` arms completed the efficiency benchmark and have no completed one-epoch quality comparison in this batch.

## Run log

| When | GPUs | What ran | Outcome |
|---|---|---|---|
| Dec 15 | RTX A4000 GPUs 4–7 | Matched `r6` pairs for `no_encoder_gc` seeds 0 and 1, `no_tiles` seed 2 and `combined` seed 0; each arm a 20-step smoke and a 300-step benchmark at microbatch 8 | All four benchmarks completed (table above) |
| Dec 15 | same batch | The four one-epoch runs | Interrupted at about 1,540–1,620 steps, without final checkpoints or quality results; their 300-step results were kept |
| Dec 15 | RTX A4000 GPUs 6–7 | The epoch stage again for `no_tiles` seed 2 and `combined` seed 0, then Own, Far and Swap for both arms of each pair | Both pairs completed (table above) |

Within each pair only the selected switches change; model, data and sample order are the same. The A4000 evaluations used 3,362 original questions per model. The quality verdicts compare with `r6`; the cookbook's formal comparison is against the first trainable rung.

[A4000 evidence archive](run-artifacts.zip) (configs, CSV traces, training and evaluation logs, predictions, paired verdicts; the checkpoints are in a local backup, not in the repository) · [RTX 3090 results](../2026-12-14_rtx3090/README.md)

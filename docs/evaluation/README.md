# Evaluation

Use this page to find the December 14–16 ablation records, compare results within each run, and locate the evaluation entry points.

## Experiment records

| Date and hardware | Comparison | Finding |
|---|---|---|
| [Dec 14–15, RTX 3090](../../results/2026-12-14_rtx3090/README.md) | Remove one optimization from the Dense r6 configuration, then test the tiling and encoder-checkpointing combination | Removing MLP tiling increased 300-step training throughput by 33.2% at microbatch 8 and added 0.26 GiB of reserved memory. Own accuracy moved in opposite directions across two seeds. |
| [Dec 15, RTX A4000](../../results/2026-12-15_a4000/README.md) | Repeat the reverse ablation with paired seeds and evaluate the faster candidates | Removing tiling alone or with encoder checkpointing increased training throughput by about 30%. Own and Swap declined in both quality comparisons. The study kept r6 as its Dense reference. |
| [Dec 16, Hygon](../../results/2026-12-16_hygon_six_hour/README.md) | Add each of six components independently to R0 and benchmark inference on a shared R0 checkpoint | Answer-only logits lowered training memory and increased throughput. LLM checkpointing saved the most memory. LoRA merge improved batch-1 inference latency. Hygon quality results use the local validation bank. |

Use the matched baseline, batch size, checkpoint and question set recorded with each experiment. The RTX reverse-ablation runs start from r6. The Hygon single-component runs start from R0. Training samples per second and inference requests per second describe different workloads.

## Metrics and code

- **Own accuracy** is correctness with the original series. **Far** and **Swap** are the fractions following the recomputed answer among examples whose correct answer changes after a far shift or a series swap.
- [Computed QA evaluator](../../scripts/evaluate_computed.py) runs Own, Far and Swap and writes aggregate metrics and per-example predictions. See the [Cookbook](../cookbook/README.md) for the computed v3 question bank and paired accuracy procedure.
- [EngineMT-QA evaluator](../../scripts/evaluate.py) covers the original QA tasks. [Latency benchmark](../../scripts/bench_latency.py) provides serving-time measurements.
- [Hygon runner](../../hygon-overnight/six_hour.sh) records the hardware and time budget. [Hygon checkpoints](https://github.com/bowenwan6/efficient-tslm/releases/tag/hygon-six-hour-20261216) are linked to the experiment commit.

The [results index](../../results/README.md) lists the dated evidence directories. Each record gives the inputs and links to logs, configurations, raw outputs, and any retained run scripts.

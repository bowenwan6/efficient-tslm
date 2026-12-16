# Microbatch capacity and throughput · GPU 1

Seed 0 and effective batch 8. The 300-step comparison uses the same microbatch for both arms.

| Microbatch | Phase | Arm | Peak reserved GiB | Samples/s |
|---:|---|---|---:|---:|
| 8 | smoke | r6 | 3.66 | 7.23 |
| 8 | smoke | no_tiles | 3.92 | 9.45 |
| 8 | bench | r6 | 3.66 | 7.57 |
| 8 | bench | no_tiles | 3.92 | 10.08 |

At microbatch 8, removing tiling changed peak reserved memory by +0.26 GiB and throughput by +33.2%. Both 300-step arms saw the same samples in the same order.

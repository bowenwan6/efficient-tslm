# RTX 3090 one-epoch MLP tiling quality comparison

GPU 1, microbatch 8, 3,474 optimizer steps per arm. Same seed, samples, and training schedule within each pair.

| Seed | Arm | Own accuracy | Far follows | Swap follows |
|---:|---|---:|---:|---:|
| 0 | r6 | 0.433 | 0.166 | 0.445 |
| 0 | no_tiles | 0.506 | 0.110 | 0.527 |
| 1 | r6 | 0.508 | 0.149 | 0.550 |
| 1 | no_tiles | 0.430 | 0.170 | 0.475 |

Seed 0 cookbook accuracy verdict: no loss.

Seed 1 cookbook accuracy verdict: loss.

Seed 0 supplemental perturbations

| Arm | Near follows | Scale follows | Lower follows |
|---|---:|---:|---:|
| r6 | 0.265 | 0.289 | 0.219 |
| no_tiles | 0.269 | 0.316 | 0.272 |

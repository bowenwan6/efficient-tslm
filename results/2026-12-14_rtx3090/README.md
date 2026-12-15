# RTX 3090 experiments, December 14–15, 2026

This package covers the 20-step smoke, the 300-step r6/no_tiles comparison,
reverse ablation, the microbatch-8 benchmark, and the two-seed one-epoch quality comparison.
The training code was based on repository commit ee29038.

The ZIP preserves the original layout. Place run3090.py at the repository root for
run_ablation.py, which imports it. The script subdirectories and the dense/no_tiles
folders should stay alongside one another in a scratch directory. Pass the path to
the repository to the scripts. Before rerunning, replace the recorded local model
path with the local Llama-3.2-1B model and make the dataset available under data/.
Use a fresh output folder so that the bundled results are preserved.

The ZIP includes original run configurations, CSV traces, logs, evaluation metrics,
paired verdicts, and per-example predictions. Model weights and checkpoints are omitted.

# Results

One folder per measurement session, named by date and then the GPU or the topic. Each folder holds
the raw outputs of its runs: metrics, predictions, resolved configs, environment records
(`*.env.json`: GPU, versions, and the git commit where the code ran from a git checkout), training
logs and, where drawn, figures. Checkpoints and datasets are not committed.
What each result shows, with the numbers, is in the [project record](../docs/README.md) for the work up to
December 9 and in each folder's own README for December 14–17; the [main README](../README.md) summarizes both.

Tracks: **HPML A** = training memory, **HPML B** = channel block-sparse attention, **HPML T3** =
quantization, **IBM** = does the model read the series, and the fixes.

| Folder | Date | GPU | Track | What is inside | Main result | PR |
|---|---|---|---|---|---|---|
| [`2026-11-08_h200`](2026-11-08_h200) | Nov 8 | H200 | HPML A | `memory/`: Table 11 and the memory ladder from 1.7k to 50k tokens; `profile/`; `train/`: question-only, SoftPrompt and wavelet arms; `figures/` | one window 125.7 → 4.8 GiB (4.0 with all switches); 10-cycle 22.4 → 10.4 GiB; wavelet no effect | #2, #3 |
| [`2026-11-10_h200`](2026-11-10_h200) | Nov 10 | H200 | HPML A, IBM | `memory/`: long-input ladder with Liger and the gradient checks; `curves/`: loss-curve comparisons (negative result); `profile/`; `train/`: full-epoch model and question-only control, with a series swap; `analysis/`: encoder probe, label ceiling, signal report; `serving/` | gradient checks pass; answers come from the statistics text; the trained encoder emits a constant | #5 |
| [`2026-11-11_h200`](2026-11-11_h200) | Nov 11 | H200 | IBM, HPML A | `train/`: 2 × 2 collapse experiment (`x*`) and one-epoch runs (`y*`, `z0` without recomputation); `analysis/`; `figures/` | without the statistics text the encoder stays alive; switches keep 98.1% of answers | #5 |
| [`2026-11-18_h200`](2026-11-18_h200) | Nov 18 | H200 | IBM, HPML T3 | ten trained models with series swaps, attention flow, Flamingo read-outs, token quantization; `analysis/signal_report_*.json`; `figures/` | no model reads the series for perception; position embedding std 1.0 is the collapse cause | #8 |
| [`2026-12-07_a100`](2026-12-07_a100/README.md) | Dec 6-7 | A100 | HPML B, IBM | `performance/`: sparse kernel and step timing and the gate; `dense_eval/`; inference pilot; cycle checkpoint and channel masks | kernel 1.20×, step 1.07× at 50k; channel-level sensitivity | #11 |
| [`2026-12-08_computed_qa_cpu`](2026-12-08_computed_qa_cpu/README.md) | Dec 8 | CPU | IBM | CPU stand-in for the computed questions: diagnosis, two changes, attention checks | main verdict passes with both changes; far-shift check fails | #12 |
| [`2026-12-09_computed_gpu`](2026-12-09_computed_gpu/README.md) | Dec 9 | H200 | IBM | fix 1 and fix 2 on Llama-3.2-1B, 4 epochs, seed 0; question-only control; placement and condition-model reports | fix 1 works (0.488 → 0.877); fix 2 unclear (0.931) | #14 |
| [`2026-12-09_h200_sparse`](2026-12-09_h200_sparse/README.md) | Dec 9 | H200 | HPML B | `kernel/`, `steps/`, `gate.json`, logs, `figures/` | kernel 2.39×, step 1.52× at 50k; gate not met | #15 |
| [`2026-12-09_quantization`](2026-12-09_quantization/README.md) | Dec 9 | H200 | HPML T3 | weight and token quantization of the fix 1 model, paired with the unquantized model | 8-bit weights no loss; series tokens need their own 4-bit scale | #16 |
| [`2026-12-09_rotation_precheck`](2026-12-09_rotation_precheck/README.md) | Dec 9 | H200 | IBM | size of the bypass vector under far shifts | rotation arm not trained | #16 |
| [`2026-12-09_replicate_mix`](2026-12-09_replicate_mix/README.md) | Dec 9 | H200 | IBM | fix 1 with seed 1 at 4 epochs; bypass with mixed windows | at 4 epochs the arms swap; 4 epochs were too short | #19 |
| [`2026-12-09_long_runs`](2026-12-09_long_runs/README.md) | Dec 9 | H200 | IBM | fix 1 at 8 epochs, seeds 0 and 1; paired and 4-vs-8-epoch comparisons; convergence checks; `figures/` | seed 0: 0.694 → 0.980, far shift 0.211 → 0.968 | #19 |
| [`2026-12-14_rtx3090`](2026-12-14_rtx3090/README.md) | Dec 14–15 | RTX 3090 | HPML A | Matched reverse ablations, logs and scripts | Removing tiling improves training throughput with mixed accuracy across seeds | #25 |
| [`2026-12-15_a4000`](2026-12-15_a4000/README.md) | Dec 15 | RTX A4000 | HPML A | Paired efficiency and Own, Far, Swap comparisons | Faster candidates do not consistently meet the accuracy gate | #25 |
| [`2026-12-15_cookbook_ladder`](2026-12-15_cookbook_ladder/README.md) | Dec 15 | RTX 3090, RTX A4000 | HPML A | Cumulative R0–R9 ladder with memory, throughput, Own, and Far; `figures/` | SDPA first fits target batch 8 on RTX 3090. R3 reduces target memory to 4.29 GiB | #28 |
| [`2026-12-16_hygon_six_hour`](2026-12-16_hygon_six_hour/README.md) | Dec 16 | Hygon | HPML A | Single-component ablations, fixed-checkpoint inference, and 74 seed evaluations | Answer-only lowers training memory and increases throughput | #25 |
| [`2026-12-17_hygon_followup`](2026-12-17_hygon_followup/README.md) | Dec 17 | Hygon | HPML A, IBM | Single-component ablations, Dense and Sparse inference, and eight-epoch Fix 1 | Fused loss lowers training memory and SDPA with merged LoRA lowers batch-1 latency on Hygon | #26 |
| [`2026-12-17_modal_r6_acceptance`](2026-12-17_modal_r6_acceptance/README.md) | Dec 17 | A10G | HPML A, IBM | R6 epochs 7–12, attention and masking, and paired official-v3 inference; `final-epoch-14/` with `figures/` | Final delivery uses epoch 14 with merged LoRA: 98.19% Own on official v3 (98.25% unmerged). A10G batch-1 p50 falls 26.6% after warm-up | #29, #30 |
| [`2026-12-17_accuracy_intervals`](2026-12-17_accuracy_intervals/README.md) | Dec 17 | CPU | HPML A, HPML B | Accuracy intervals across seeds and across questions, computed from the committed ladder and Hygon records; `figures/` | r6 and the channel mask are both unclear under the 3-point rule at one epoch, seed 0. SDPA, answer-only logits and bf16 LoRA exclude a loss above 3 points across 11 seeds | #34 |
| [`memory`](memory) | | | | output folder of `make memory-paper`, `make memory-t1` and `make plot` | | |

All figures in the folders are drawn by `scripts/readme_figures.py` from the files next to them.

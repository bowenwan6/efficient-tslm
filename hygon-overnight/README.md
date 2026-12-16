# Overnight Hygon inference study

The default setup uses the Fix 1 seed 0 eight-epoch configuration. Use the corresponding trained checkpoint, Llama-3.2-1B snapshot, EngineMT-QA files and computed v3 question bank. The channel-mask experiment uses the Dense weights to screen an inference-time mask.

| HCU slot | Job |
|---:|---|
| 0 | Eager attention vs Dense SDPA |
| 1 | Dense SDPA with MLP tiling off vs tiles of 128 |
| 2 | Separate vs merged LoRA |
| 3 | Batch 1, 4 and 8 at short and real multi-cycle input lengths |
| 4 | Dense SDPA vs channel mask at short and real multi-cycle lengths, plus accuracy and TS |
| 5 | Full Own, Far and Swap for the Dense single-optimization arms |
| 6 | Time reversal on change questions with recomputed labels, and zeroing target vs equal-count random non-target channels |
| 7 | Eager with separate LoRA vs SDPA with merged LoRA, including long-input timing and quality |

The launcher checks idle devices and selects the first jobs in the table if fewer than eight are free. Every job has a separate bounded smoke test and result directory. The default wall-clock deadline is six hours from launch. A failed smoke stays local to that slot.

The job records synchronized p50 and p95 latency from the raw sample already loaded in host memory, and allocated/reserved device memory. The one-output-token measurement is a local first-token proxy. Batch sweeps measure batched calls. End-to-end server latency, concurrent requests with queueing and real INT8 require a separate serving backend.

## Start on m01r2n08

Build the isolated application image from inside this folder. The Dockerfile retains the Hygon PyTorch build already in the DTK 26.04 image.

```bash
docker build -t hpml-fix1-hygon:dtk2604 .
bash launch.sh /path/to/repo /path/to/checkpoint.pt /path/to/Llama-3.2-1B \
  /path/to/enginemt /path/to/computed_v3.json
```

```bash
bash launch.sh --status
tmux capture-pane -pt hpml-hygon-overnight:progress -S -30
python3 report.py "$(cat latest-output)"
```

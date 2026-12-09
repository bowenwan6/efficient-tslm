# Quantizing a model that reads the series: weights and input tokens (Technique 3)

December 9, 2026, one H200. The model is the level-bypass arm (fix 1, seed 0) of the computed
questions: Llama-3.2-1B with LoRA, accuracy 0.877 on 3,362 test questions
([`2026-12-09_computed_gpu`](../2026-12-09_computed_gpu/README.md)). The released arm (0.488)
gives one contrast.

The rules are `quant_runs` in [`configs/eval/computed_rules.yaml`](../../configs/eval/computed_rules.yaml).
- Commit 771a5d1 (06:07 UTC) holds the first six settings; it predates every quantized evaluation.
- Commit 0fa8a53 (06:10 UTC) adds the three all-token settings, before any result was read.

The rounding is simulated: values are rounded and turned back into bf16. These are accuracy
numbers, not memory or latency.

| Setting | What is rounded |
|---|---|
| `none` | nothing; a re-run of the unquantized model |
| `w8` | LoRA merged, then every linear weight of the 16 decoder layers (112 matrices, 973M weights) to 8 bits, one scale and zero point per output row |
| `w4g128` | the same weights to 4 bits, one scale and zero point per 128 inputs |
| `t4`, `t2` | the time-series tokens entering the LLM, to 4 or 2 bits over one range (−0.89 to 3.28, from the first 64 test questions) |
| `released_t2` | as `t2`, on the released arm (range −0.17 to 2.89) |
| `s8`, `s4` | every input token, series and text, to 8 or 4 bits over one shared range |
| `sep4` | every input token to 4 bits; series over its own range, text over the embedding matrix's range (−0.30 to 0.35) |

How each setting is scored:
- It is compared with the same model's unquantized evaluation, question by question, on the 3,362
  questions with their own series and the 1,202 far-shifted level questions.
- Intervals are 95% paired bootstrap intervals.
- The verdict reads the accuracy lost, using the 1-point line fixed in advance:
  - "no loss" if the whole interval is at or below 0.01;
  - "loss" if the whole interval is above it;
  - "unclear" otherwise.

## Results

| Setting | Accuracy | Accuracy lost [95% CI] | Verdict | Answers changed | Far shift followed: change [95% CI] |
|---|---:|---|---|---:|---|
| `none` | 0.877 | 0 | (control) | 0 of 3,362 | 0.468 → 0.468 |
| `w8` | 0.878 | −0.001 [−0.004, +0.002] | no loss | 0.007 | 0.458: −0.010 [−0.018, −0.003] |
| `w4g128` | 0.866 | 0.011 [0.004, 0.018] | unclear | 0.050 | 0.432: −0.037 [−0.052, −0.022] |
| `t4` | 0.873 | 0.003 [−0.002, +0.009] | no loss | 0.027 | 0.429: −0.039 [−0.052, −0.027] |
| `t2` | 0.734 | **0.143** [0.126, 0.159] | loss | 0.261 | 0.200: −0.269 [−0.296, −0.241] |
| `released_t2` | 0.488 (from 0.488) | 0.000 [−0.009, +0.009] | no loss | 0.121 | 0.256 (from 0.268): −0.012 [−0.020, −0.004] |
| `s8` | 0.869 | 0.007 [0.002, 0.013] | unclear | 0.025 | 0.433: −0.036 [−0.048, −0.023] |
| `s4` | 0.023 | **0.854** [0.842, 0.866] | loss | 0.976 | 0.018: −0.450 [−0.480, −0.420] |
| `sep4` | 0.856 | 0.021 [0.012, 0.030] | loss | 0.074 | 0.365: −0.103 [−0.122, −0.085] |

Accuracy per question type (level / highest / change; chance 0.25 / 0.25 / 0.33):

| Setting | Level | Highest | Change |
|---|---:|---:|---:|
| unquantized | 0.870 | 0.909 | 0.856 |
| `w8` | 0.873 | 0.911 | 0.855 |
| `w4g128` | 0.856 | 0.894 | 0.852 |
| `t4` | 0.868 | 0.905 | 0.852 |
| `t2` | 0.678 | 0.733 | 0.792 |
| `s8` | 0.856 | 0.905 | 0.853 |
| `s4` | 0.018 | 0.019 | 0.031 |
| `sep4` | 0.854 | 0.873 | 0.843 |
| released, unquantized / `released_t2` | 0.632 / 0.636 | 0.244 / 0.240 | 0.544 / 0.545 |

## What this shows

- **The pairing is exact.** Re-running the unquantized model changes none of the 3,362 answers, so
  every changed answer above comes from the rounding.
- **Weights.** At 8 bits the model loses nothing. At 4 bits with groups of 128 (plain round to
  nearest, no calibration such as GPTQ or AWQ) it loses 1.1 points. The interval straddles the
  1-point line, so the verdict is "unclear".
- **Series tokens cost only a model that reads them.** At 4 bits the bypass model loses nothing; at
  2 bits it loses 14.3 points. The same 2-bit tokens cost the released model nothing, although 12%
  of its answers change (35% of its "highest" answers, where it is at chance). This is the November
  18 finding seen from the other side, on one set of questions: compressing the series looks free
  when the model does not use it.
- **Time-series tokens need their own scale at 4 bits.** The series tokens span 6.4 times the range
  of the text embeddings (4.18 against 0.65).
  - With one 4-bit scale, the text embeddings fall on at most three levels. The model stops
    answering: 94% of its outputs are not an option ("and and and", "is is is", "____").
  - With separate scales it loses 2.1 points.
  - At 8 bits one scale costs 0.7 points [0.2, 1.3]: the text then keeps about 40 levels.

  This is the image-token problem of vision-language models (MQuant), here for time-series tokens.
- **Following a far shift is the most fragile read-out.** It falls under every setting, even where
  accuracy holds (`w8` −1.0, `t4` −3.9 points). Under token rounding part of this can be
  saturation: the range comes from unshifted questions, so a series moved two or three ranges can
  leave it.

Not measured: memory and latency of real 8- and 4-bit kernels, GPTQ or AWQ instead of round to
nearest, 8-bit activations inside the decoder layers, other seeds.

## Files

Each setting's folder holds:
- `predictions.jsonl`: every answer, conditions `own` and `far`;
- `metrics.json`: the summary, the ranges or weight counts in `quantization`, the environment;
- `comparison_with_A.json`: the paired comparison with the unquantized evaluation and the verdict.

To recompute a comparison against the unquantized predictions in `2026-12-09_computed_gpu` (added
by #14; this reproduces the stored file exactly):

```bash
python scripts/analysis/standin_computed.py compare --section quant_runs \
  --out results/2026-12-09_computed_gpu/llama_bypass --against results/2026-12-09_quantization/t2
```

The commands that produced the folders:

```bash
python scripts/evaluate_computed.py --config configs/train/sp_computed_qa_bypass.yaml \
  --checkpoint runs/gpu/bypass/<run>/checkpoint.pt --conditions own far --weight-bits 4 --weight-group-size 128
python scripts/evaluate_computed.py ... --token-bits 4 --token-quant separate
```

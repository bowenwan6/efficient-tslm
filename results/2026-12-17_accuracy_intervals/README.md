# Accuracy intervals for the report

Intervals for the accuracy comparisons in the final report, computed from predictions and scores
that were already in this repository. No new training or inference was run.

```bash
python scripts/analysis/accuracy_intervals.py --out results/2026-12-17_accuracy_intervals
```

| File | Comparison | Method | The interval covers | Sign |
|---|---|---|---|---|
| [`seeds.csv`](seeds.csv) | one optimization added to r0, 6 to 11 seeds | paired t interval over the seeds | training again with another seed | positive = better |
| [`questions.csv`](questions.csv) | r6 against r0, and r0 + channel mask against r0, seed 0 | paired bootstrap over 2,084 questions, 10,000 samples | another draw of test questions | positive = worse |

All models were trained for one epoch and scored on the 2,084-question validation bank (Own).

**Across seeds.** For SDPA, answer-only logits and bf16 LoRA the interval excludes a loss of more
than 3 points. It also contains 0, so these runs do not show a gain. Gradient checkpointing and
encoder checkpointing score the same as r0 with every seed. Six seeds are too few for the tiled MLP.

**Across questions.** r6 loses 4.22 points (2.11 to 6.29) and the channel mask 3.74 points
(1.58 to 5.90). Both intervals contain the 3-point margin of `configs/eval/computed_rules.yaml`, so
both verdicts are "unclear". One seed cannot separate these losses from the spread of r0 itself,
which ranges from 38.4% to 48.6% over 11 seeds.

**Limits.** The intervals across seeds and the split by question type were chosen after the results
were known. The 3-point rule was set for all questions together, so the rows by type have no verdict.

The sources are the committed archives of `2026-12-15_cookbook_ladder`, `2026-12-16_hygon_six_hour`
and `2026-12-17_hygon_followup`.
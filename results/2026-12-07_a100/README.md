# EngineMT-QA experiments on Coffee, December 6–7, 2026

On a shared A100-SXM4-80GB, the stage-3 cycle model changed its answers when
the sensor signal changed, but the correct signal did not improve accuracy over
a swapped signal. Masking whole channels affected choices much more than masking
individual projected cycle tokens. The following experiments use two different checkpoints.

## Full-history checkpoint: training performance and inference pilot

At 50,196 input tokens the sparse attention kernel was 1.204× faster than SDPA
(forward + backward), below the 3× training gate. Whole training steps were
1.066× faster with 1.003× the reserved memory. All 111 tests passed; the gate
incorrectly counted three parser tests as additional G1 GPU tests. Correcting
that count would still leave the kernel below threshold. The channel training
arm was skipped. The dense arm reached its 200-minute budget at step 1,485 of
1,500, using 10.46 GiB peak reserved memory. Evaluation on 300 questions per
stage gave 34.0% stage-3 accuracy and 0.5452 stage-4 ROUGE-L.
[Performance records](performance/) · [Dense evaluation](dense_eval/metrics.json)

A separate inference pilot used the same checkpoint, 12 questions per stage,
batch one and shuffled method order per question. Speed is the median paired
ratio of complete generation times (including encoding, selection and decoding).

| Series patches retained | Stage 3 correct | Stage 3 speed | Stage 4 ROUGE-L | Stage 4 speed |
|---|---:|---:|---:|---:|
| All | 4/12 | 1.00× | 0.5635 | 1.00× |
| Every eighth patch | 4/12 | 6.98× | 0.5652 | 2.65× |
| Random eighth | 4/12 | 6.89× | 0.5613 | 2.65× |
| Largest projected feature change in each bin of eight | 4/12 | 6.81× | 0.5230 | 2.62× |
| Text only (including channel statistics) | 4/12 | 15.83× | 0.2968 | 4.37× |

All stage-3 outputs matched the dense outputs verbatim. Physical deletion also
compresses RoPE positions. These 24 questions and shared-GPU timings are
exploratory; no larger pruning confirmation is included. [Per-question records](pilot.jsonl)

## Cycle checkpoint: does the signal help?

The [stage-3 configuration](../../configs/train/sp_stage3_cycle.yaml) trains
on the first 60 samples of each of ten cycles, with one patch per cycle and
33 channels. The prompt retains channel names and omits their statistics.
Training ran for 1,500 steps. On all 3,684 clean test questions, accuracy was
26.66% with the original signal and 31.00% after replacing only the series
with another record's series. Generated text changed on 57.79% of questions.
The paired accuracy difference was −4.34 percentage points (95% cluster
bootstrap interval −15.23 to +6.36, 15 groups connected by shared windows).
[Paired evaluation outputs and training summary](cycle_experiment/)

## Which projected tokens affect the selected answer?

Masks block attention to specified projected tokens after the encoder. The
remaining tokens keep their original RoPE positions. Inputs, question, weights
and greedy decoding are held fixed. The encoder can already mix information
across cycles. A mask on one output position does not erase the corresponding
raw measurements from every other representation.

| Mask | Choices changed / 96 | Correct / 96 | Choices changed / 192 | Correct / 192 |
|---|---:|---:|---:|---:|
| Dense | 0 | 25 | 0 | 57 |
| All 330 series tokens | 43 | 30 | 94 | 66 |
| Channel 1 (10 tokens) | 18 | 27 | 45 | 47 |
| Channel 2 | 14 | 26 | 44 | 47 |
| Channel 3 | 13 | 24 | 39 | 58 |
| Random 10 | 1 | 25 | 4 | 57 |

The initial 96 questions covered all 33 channel masks and all ten cycle masks.
Masking a whole cycle changed 0–6 choices, versus 4 for 33 random tokens.
The follow-up used 192 questions excluding the exact histories from discovery;
histories can still share windows. It masked each of the 30 individual tokens
in channels 1–3. Individual masks changed 3–11 choices, with net changes of
−2 to +2 correct answers. Channel 3, cycle 1 changed 11 choices but lost and
rescued three correct answers each. The random single-token mask changed six
choices. Channel identity and prompt position remain confounded. These data
support channel-level sensitivity, without identifying a single cycle token
that reliably improves task accuracy.

[Discovery counts](cycle_masks.csv) · [Discovery predictions](cycle_masks.jsonl) ·
[Follow-up counts](cycle_single.csv) · [Follow-up predictions](cycle_single.jsonl)

From the repository root, run the following against the corresponding run
directory (containing the checkpoint and config), with EngineMT-QA under the
configured data root. Each output JSONL must be a new file.

```sh
python scripts/analysis/prefill_ablation.py "$FULL_HISTORY_RUN" pilot.jsonl
python scripts/analysis/cycle_masks.py "$CYCLE_RUN" cycle_masks.jsonl
python scripts/analysis/cycle_masks.py "$CYCLE_RUN" cycle_single.jsonl --single --count 192
python scripts/analysis/summarize_cycle_masks.py cycle_single.jsonl
```

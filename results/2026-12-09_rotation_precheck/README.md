# How large is the level bypass next to the token? (pre-check for a rotation bypass)

December 9, 2026, one H200. The model is the level-bypass arm (fix 1, seed 0) of
[`2026-12-09_computed_gpu`](../2026-12-09_computed_gpu/README.md) (added by #14).

**The idea checked.** The bypass adds W·z + c to every time-series token, where z is the
standardised mean and std of the token's patch. Its length grows without bound as the level
moves. A far shift (two or three ranges, never in training) could therefore give tokens the
language model never learned to read. If so, a rotation bypass might do better: W·φ(z), with φ
the cos and sin of z at several frequencies, keeps the length fixed.

**The rule.** `rotation_precheck` in `configs/eval/computed_rules.yaml` was committed before the
measure was computed (e1cecc2, 07:25 UTC; the run started 11 seconds later). The arm is trained only if both checks hold:
- **scale:** the median shifted ratio is at least 1.5 times the median stored ratio;
- **link:** unfollowed shifts have a higher ratio than followed ones (interval above 0).

**How it is measured.** `scripts/analysis/bypass_scale.py` takes the 1,202 far-shift questions.
On the asked channel's patches it computes ratio = ‖W·z + c‖ / ‖projector token‖, once on the
series as stored and once as shifted. The median is taken over the patches, then over the
questions.

| | Stored | Far-shifted |
|---|---:|---:|
| Ratio, median [quartiles] | 0.053 [0.032, 0.076] | 0.059 [0.045, 0.069] |
| ‖W·z + c‖, median | 1.00 | 1.16 |
| ‖projector token‖, median | 18.42 | 18.43 |
| ‖text embedding‖, median over the vocabulary | 0.99 | |

| Check | Result |
|---|---|
| scale: shifted ratio ≥ 1.5 × stored ratio | 1.13×: fail |
| link: unfollowed minus followed shifted ratio, 95% interval above 0 | +0.011 [+0.006, +0.017]: pass |
| **Decision** | **do not train the rotation arm** |

What this shows:
- A far shift lengthens the bypass vector by a median of 21%, not by multiples. The unbounded
  growth that the rotation would remove does not happen at these shift sizes.
- The level reaches the language model as a vector about as long as one text embedding (1.0), on
  top of a token 18 times longer. It is about 5% of the token.
- Not part of the rule, found afterwards: shifts that lengthen the bypass vector (the level moves
  away from the training mean) are followed 0.358 of the time (677 questions), and shifts that
  shorten it 0.611 (525 questions). The difference is −0.254 [−0.310, −0.200]. The model follows
  moves toward the middle of the training range far better than moves outward. That fits a model
  that has not learned to read levels beyond those it saw, more than a bypass that is too long.

Also not tested: a bypass whose token is first scaled to the text embeddings' length, so the level
is not a 5% change of a long vector.

`bypass_scale.json` holds the summary, the rule and one row per question (stored and shifted
ratio, both norms, whether the answer followed).

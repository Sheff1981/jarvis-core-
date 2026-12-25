# Architecture selection v0.4.6.5
Commit tested: f542b011365d804a8fe5f3b737439c43a82eeb84
Actions run 51799276041: 35 unit tests passed per OS.
Development accuracy: learned positions 13/24, fixed sinusoidal 8/24.
Mean losses (Ubuntu): learned 1.9522427057083824, fixed 2.649217205846624.
Neither architecture meets acceptance gate. Retain learned model as reference only; reject fixed position candidate for this experiment, not universally.
Next controlled candidate: position-free model, identical initialization of shared parameters and training schedule, same development benchmark. Compare to both prior variants. Reserve fresh independent final evaluation before acceptance. No production scaling or corpus admission.

## v0.4.6.6 — position-free candidate

Reproduce with `python -m jarvis.training_position` (code c76cda6).
All runs use identical shared initialization per seed, causal masking,
160 updates on four rotations and eight teacher-forced predictions per seed
at prefix lengths 4 and 5. Zero additive positions keep causal order information.

| Encoding | Trainable | Seed 42 | Seed 43 | Seed 44 | Mean loss | Development gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Learned | 320 | 3/8 | 5/8 | 5/8 | 1.95224 | fail |
| Sinusoidal | 288 | 2/8 | 3/8 | 3/8 | 2.64922 | fail |
| None | 288 | 6/8 | 8/8 | 6/8 | 0.90310 | pass |

Local per-seed losses without positions: 1.19818, 0.14616, 1.36495.
Every seed must reach at least 75% accuracy and loss below ln(4).
The same eight targets recur across seeds. A last-token successor rule gets
100%, so this task cannot establish order-sensitive reasoning or language ability.

Advance only to independent evaluation. Freeze the candidate and schedule.
For the next transfer check use seeds 101, 202, 303, cycles 0132, 0213,
0231, 0312, 0321, training each cycle separately on all four rotations.
Score all rotations at prefix lengths 6, 7 and 8. Require the same gate per
cycle and seed, report every result, and retire the split after use.
A separate order-sensitive task is still required before architecture selection.
No production acceptance, corpus changes or scaling.

## v0.4.6.7 — transfer gate failed (split retired)

Replay with `python -m jarvis.training_transfer` at 01fa42017d670ad816839cb73e9fc872d471388f.
Fresh 288-parameter model per row, 160 updates, four rotations.
Each length column counts correct predictions out of four. Acceptance
requires at least 9/12 and mean cross-entropy strictly below ln(4) in every row.

| Cycle | Seed | 6 | 7 | 8 | Total | Loss | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 0132 | 101 | 3 | 3 | 3 | 9/12 | 2.189341 | fail |
| 0132 | 202 | 3 | 3 | 2 | 8/12 | 2.013736 | fail |
| 0132 | 303 | 3 | 3 | 3 | 9/12 | 0.780309 | pass |
| 0213 | 101 | 2 | 2 | 2 | 6/12 | 2.425273 | fail |
| 0213 | 202 | 4 | 4 | 3 | 11/12 | 0.196742 | pass |
| 0213 | 303 | 2 | 2 | 2 | 6/12 | 1.599522 | fail |
| 0231 | 101 | 4 | 4 | 4 | 12/12 | 0.026097 | pass |
| 0231 | 202 | 4 | 4 | 4 | 12/12 | 0.041704 | pass |
| 0231 | 303 | 4 | 4 | 4 | 12/12 | 0.092936 | pass |
| 0312 | 101 | 4 | 4 | 4 | 12/12 | 0.011439 | pass |
| 0312 | 202 | 4 | 4 | 4 | 12/12 | 0.009837 | pass |
| 0312 | 303 | 4 | 4 | 3 | 11/12 | 0.581495 | pass |
| 0321 | 101 | 4 | 4 | 4 | 12/12 | 0.130021 | pass |
| 0321 | 202 | 4 | 4 | 4 | 12/12 | 0.076304 | pass |
| 0321 | 303 | 4 | 4 | 3 | 11/12 | 0.445078 | pass |

155/180 correct, loss 0.707989. Only 11/15 passed. Cycle 0132 seed 101
met the accuracy threshold but failed on loss. Do not select or scale.
The cycles were learned separately. This tests length extrapolation after
retraining, not zero-shot transfer. A successor lookup can solve all cases.
Replays serve reproducibility only. Next diagnostic: matched prefixes with
identical token counts and final token, but different penultimate tokens
as targets. Compare against a last-token baseline on held-out pairs.

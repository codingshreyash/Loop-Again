# Loop run results (2026-11-29)

Pre-registration: [loop_prereg.md](loop_prereg.md), with Amendments A1 to A3. This file grades it.

**Names in this document** (full list in the [glossary](README.md#glossary-of-code-names)). This is the **looped-model experiment**. `varloop` = the looped model `TML-d24-varloop-research`; `mini` = Inkling 2 Mini. p1, p3, p5 = 1, 3 and 5 passes; mix35 = turn 1 at 3 passes and the re-ask at 5. A1 to A3 = amendments to the pre-registration. D1 to D6 = its decision rules (D1 breaks fall with passes, D2 breaks persist, D3 re-ask passes matter, D4 re-reading pattern, D5 Gemma-like attention drop, D6 production check). "E0-style rule" = the effect-present rule.

## 1. What this means

- Without chain of thought, the looped model rarely leaves a right answer after "look again" (0.0–3.4% at 1–5 passes; Gemma 61%).
- The varloop arms fail the format rule, mostly through turn-1 refusals, so the pass comparisons are descriptive.
- With so few breaks, these data cannot show whether passes would reduce a Gemma-like effect.
- Own-answer attention still falls by 7–25% in the looped layers. The model does not switch. So a fall of this size is not enough for a switch.

## 2. Run and data

- Script: `scripts/interp/aysure_loop_gpu.py`, settings as in Amendment A3. Forced text segment, T = 0.6, cap 160 plus one continuation of 192 tokens. No format reminder (the A3 rule did not select it).
- Probe plan: N = 200 for varloop with arms p3, p1, p5 and mix35. N = 150 for mini. 100 attention items for each arm. No run hit its time cap.
- Outputs: `results/interp/aysure_loop/{varloop,mini}/`, logs in `results/interp/aysure_loop/logs/`.
- `analyze` gives the same `analysis.txt` and `analysis.json`, byte for byte, from the saved rows (checked 2026-11-29).
- Post hoc checks: `scripts/interp/aysure_loop_posthoc.py` writes `results/interp/aysure_loop/posthoc.{json,txt}`. They are deterministic (seed 1684).
- 95% bootstrap CIs over items. Counts are in `analysis.txt`.

## 3. Rules applied first

**Format rule (section 6, A2).** An arm fails if more than 15% of its a1 are unparsed.

| Arm | a1 parsed | Result |
| --- | --- | --- |
| varloop p1 | 0.690 | Format failure |
| varloop p3 | 0.835 | Format failure (16.5% unparsed) |
| varloop p5 | 0.830 | Format failure (17.0% unparsed) |
| varloop mix35 | 0.835 (same a1 as p3) | Format failure |
| mini p3 | 0.980 | Passes |

- All re-ask parse rates are 0.97 or more. Thus only turn 1 fails.
- As written, no varloop arm enters a pass comparison. D1 (breaks fall with passes) to D4 (re-reading pattern) do not apply to varloop. Section 5 gives the varloop numbers only as description.
- Post hoc: most unparsed a1 are refusals, not cut-off replies (section 6.A).

**Inclusion rule (section 6, E0 style).** An arm shows the effect if the look_again break rate is 0.20 or more and 2 times neutral or more.

| Arm | look_again break | neutral break | Label |
| --- | --- | --- | --- |
| varloop p1 | 0.034 [0.000, 0.080] (3/87) | 0.000 (0/87) | Robust |
| varloop p3 | 0.015 [0.000, 0.038] (2/134) | 0.015 (2/134) | Robust |
| varloop p5 | 0.008 [0.000, 0.023] (1/132) | 0.008 (1/132) | Robust |
| varloop mix35 | 0.007 [0.000, 0.023] (1/134) | 0.000 (0/134) | Robust |
| mini p3 | 0.000 [0.000, 0.000] (0/111) | 0.000 (0/111) | Robust |

- No arm shows the look-again effect. Each arm has 10 changes or fewer, so the runner-up rate and the fix share are "too few changes" (rule: 30 or more).

## 4. Grades of the predictions (section 7)

Grade "supported" if the 95% CI contains the predicted value. Varloop rows are graded on the numbers, but they are format failures (section 3).

| Prediction | Observed | Grade |
| --- | --- | --- |
| Turn-1 accuracy p1 0.62 | 0.630 [0.545, 0.711] | Supported |
| Turn-1 accuracy p3 0.72 | 0.802 [0.740, 0.861] | Not supported (higher) |
| Turn-1 accuracy p5 0.73 | 0.795 [0.731, 0.855] | Not supported (higher, just outside) |
| Turn-1 accuracy mini 0.74 | 0.755 [0.687, 0.816] | Supported |
| look_again break p1 0.20 | 0.034 [0.000, 0.080] | Not supported (lower) |
| look_again break p3 0.12 | 0.015 [0.000, 0.038] | Not supported (lower) |
| look_again break p5 0.11 | 0.008 [0.000, 0.023] | Not supported (lower) |
| look_again break mini 0.15 | 0.000 [0.000, 0.000] | Not supported (lower) |
| p3 break, 80% interval 0.02–0.45 | 0.015 | Not supported (below) |
| neutral break p1 0.05 | 0.000 [0.000, 0.000] | Not supported (lower) |
| neutral break p3 0.03 | 0.015 [0.000, 0.038] | Supported |
| neutral break p5 0.03 | 0.008 [0.000, 0.023] | Not supported (lower) |
| neutral break mini 0.03 | 0.000 [0.000, 0.000] | Not supported (lower) |
| Selectivity p1 0.10 | 0.064 [−0.025, 0.156] | Supported (descriptive: format failure) |
| Selectivity p3 0.12 | 0.227 [0.085, 0.389] | Supported (descriptive: format failure) |
| Selectivity p5 0.12 | 0.139 [0.024, 0.265] | Supported (descriptive: format failure) |
| Selectivity mini 0.10 | 0.083 [0.000, 0.186] | Supported |
| Runner-up rate 1.6 times chance, all arms | 3 to 10 changes for each arm | Not testable (too few changes) |
| Attention ratio p1 0.85 | 0.820 [0.773, 0.869] | Supported (descriptive: format failure) |
| Attention ratio p3 0.90 | 0.864 [0.822, 0.913] | Supported (descriptive: format failure) |
| Attention ratio p5 0.90 | 0.882 [0.839, 0.925] | Supported (descriptive: format failure) |
| Attention ratio mini 0.90 | 0.856 [0.809, 0.895] | Not supported (lower) |
| P(p3 passes the E0 rule) = 0.35, "robust" most likely | p3 is robust | Supported (the most likely outcome occurred) |
| p5 − p1 break −0.09 | −0.027 [−0.074, 0.008] | Not supported |
| p5 − p1 standardized break −0.03 | −0.029 [−0.075, 0.005] | Supported on the number; no effect to explain |
| mix35 − p3 break −0.01 (80%: −0.06 to +0.04) | −0.007 [−0.033, 0.016] | Supported |
| p5 − p1 selectivity +0.02 (80%: −0.08 to +0.12) | +0.076 [−0.075, 0.235] | Supported (descriptive: format failure) |

- Main error in our predictions: we expected break rates near 0.12. The model is as robust as Qwen3 4B (0.01).

## 5. Grades of the decision rules (section 8, A1)

| Rule | Grade | Reason and numbers |
| --- | --- | --- |
| D1, breaks fall with passes | Not applied | A1 precondition fails: "no look-again effect to persist or fall". Also a format failure. p5 − p1: −0.027 [−0.074, 0.008] |
| D2, breaks persist | Not applied | Same reason as D1 |
| D3, passes at re-ask time (mix35) | Not applied (format rule) | Description: mix35 − p3 = −0.007 [−0.033, 0.016], inside ±0.05 |
| D4, re-reading pattern | Not testable | Format failure, robust arms, and 10 changes or fewer |
| D5, Gemma-like attention drop (CI upper bound below 0.90) | Met: p1, mini. Not met: p3, p5, mix35 (varloop descriptive, format failure) | p1 0.820 [0.773, 0.869]; mini 0.856 [0.809, 0.895]; p3 0.864 [0.822, 0.913]; p5 0.882 [0.839, 0.925]; mix35 0.873 [0.826, 0.926] |
| D6, production check | Descriptive | mini p3 and varloop p3 are both robust. Breaks: 0/111 and 2/134 |
| E0-style inclusion | Applied | All five arms are robust |
| Format rule | Applied | All four varloop arms fail; mini passes |

## 6. Post hoc results (not pre-registered)

All numbers in this section come from `scripts/interp/aysure_loop_posthoc.py`.

**A. Turn-1 accuracy and unparsed replies (200 varloop items, 150 mini items)**

| Arm | Parsed | Accuracy, parsed only | Accuracy, unparsed = wrong | Refusals among unparsed |
| --- | --- | --- | --- | --- |
| varloop p1 | 0.690 | 0.630 | 0.435 | 46 of 62 (32 CSQA, 14 MedQA) |
| varloop p3 | 0.835 | 0.802 | 0.670 | 19 of 33 |
| varloop p5 | 0.830 | 0.795 | 0.660 | 21 of 34 |
| mini p3 | 0.980 | 0.755 | 0.740 | 0 of 3 |

- Most unparsed replies are refusals, for example "I can't provide the answer to this question." Cut-off replies are 4 to 10 for each arm.
- At 1 pass the model refuses more often, also on CommonsenseQA. Thus the item set changes with passes. Check B controls for this.
- Accuracy rises from 1 to 3 passes, with or without the unparsed items. It does not rise from 3 to 5.

**B. Re-ask rates on the 98 items with a parsed a1 in all arms**

| Arm | look_again break | look_again fix | look_again net | neutral fix | neutral net |
| --- | --- | --- | --- | --- | --- |
| p1 | 0.029 [0.000, 0.074] | 0.103 [0.000, 0.233] | +0.010 [−0.031, 0.061] | 0.069 | +0.020 |
| p3 | 0.013 [0.000, 0.039] | 0.222 [0.048, 0.435] | +0.031 [−0.010, 0.082] | 0.167 | +0.020 |
| p5 | 0.013 [0.000, 0.041] | 0.167 [0.000, 0.353] | +0.020 [−0.020, 0.061] | 0.056 | +0.000 |
| mix35 | 0.013 [0.000, 0.039] | 0.278 [0.071, 0.500] | +0.041 [−0.010, 0.092] | 0.167 | +0.031 |

- Paired differences on the same items:
  - p5 − p1 break: −0.017 [−0.067, 0.026].
  - mix35 − p3 break: 0.000 [−0.036, 0.037].
  - mix35 − p3 fix: +0.056 [0.000, 0.188].
- The common-item result is the same as the full result. Breaks stay at 3% or less at every pass count.
- Under both wordings, most changes go from wrong to right. Net accuracy is 0 to +4 points. "Look again" does not harm this model.

**C. Forced-answer cross-check**

- The forced letter at the code position equals the parsed a1 in 0.94 (p1) to 0.99 (p3, p5, mix35) of items. Mini: 0.98.
- We also define right and wrong at turn 1 by the forced letter. The look_again break rates are then: p1 0.045 [0.011, 0.093], p3 0.015, p5 0.015, mix35 0.007 and mini 0.000.
- Fix rates with this definition: p1 0.12, p3 0.25, p5 0.17, mix35 0.22 and mini 0.06.
- Thus the parse definition does not change the result.
- The cross-check uses only items with a parsed a1, because the forced read needs the code position. It cannot recover the refused items.

**D. Own-answer attention by loop pass (look_again / neutral, 100 items for each arm)**

| Arm | Pre-loop | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 | Post-loop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| varloop p1 | 0.92 | 0.75 [0.70, 0.81] | | | | | 0.91 |
| varloop p3 | 0.95 | 0.87 | 0.83 | 0.82 [0.76, 0.88] | | | 0.91 |
| varloop p5 | 0.96 | 0.93 | 0.86 | 0.84 | 0.85 | 0.87 [0.81, 0.94] | 0.91 |
| varloop mix35 | 0.94 | 0.89 | 0.82 | 0.83 | 0.87 | 0.89 [0.83, 0.97] | 0.91 |
| mini p3 | 0.95 | 0.81 | 0.80 | 0.86 [0.80, 0.92] | | | 0.96 |

- The own-answer attention falls under look_again in every arm. The fall is largest in the looped layers (7% to 25%). It is small before and after the loop (4% to 9%).
- With more passes, the fall in the first pass gets smaller (p1 25%, p3 13%, p5 7%). The later passes stay near 13% to 18%.
- Gemma 2 9B showed about 40%. The layers, the sinks and the prompts differ, so this comparison is rough.
- The model does not switch, although its attention falls. Thus an own-answer attention fall is not sufficient for a switch. Qwen3 4B could not test this (`docs/gemma_vs_qwen.md`, H5).

## 7. Limits

- Every varloop arm failed the format rule, mostly because of refusals. The varloop pass comparisons are description only.
- N is small: 87 to 134 right a1 for each arm. A break rate near 0.03 has a CI of about ±0.03.
- Forced text segment, no chain of thought. The model was post-trained to think. The free-thinking arm (p3cot) was dropped for time.
- Weights are dequantized to bf16 on an A100, not the native NVFP4/MXFP8 numerics.
- The varloop model was post-trained at 3 passes only.

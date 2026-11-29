# Takeaways: why "look again" does not make a model look again

Date: 2026-11-29. This page is the short version. Each line points to the full results.

**One-line summary:** in Gemma 2 9B, "look again" acts as a cue to switch answers, not a request to re-check: it breaks 59% of right answers vs 7% when asked to re-derive; Qwen and looped models barely move; the interventions we tested remove fixes along with breaks.

## The question

We ask a model a question. Then we say "look again".

- We expect the model to check its answer and fix mistakes.
- Gemma 2 9B does not do this. It changes right answers about as often as wrong answers.
- We want to know why. We also want to know if a model that re-reads inside its layers (a looped transformer) acts differently.

## What we found

### 1. "Look again" makes Gemma worse

| Gemma 2 9B, held-out items | Value | Source |
| --- | --- | --- |
| Right answers changed by "look again" | 0.59 to 0.61 | `docs/gemma_vs_qwen.md` section 8 |
| Wrong answers changed by "look again" | 0.72 | `docs/gemma_vs_qwen.md` section 8.3 |
| Net accuracy, "always look again" against "never re-ask" | -32.3 points [-37.3, -27.2] | `docs/interp_results.md`, signal-and-gate test ("GPU gate run") |

The decision to change does not depend on whether the answer was right.

### 2. The model knows that it will change, but not if the change is good

- An attention signal read **after** the "look again" cue tells changed answers from unchanged answers (AUC **0.993**; broken vs. kept **0.992**).
- Pre-cue signals are weak (**<= 0.604** for the turn-1 probe).
- Among changed answers, the post-cue attention signal does not tell a fix from a break: AUC is **0.525 [0.455, 0.595]**.
- This test had enough data to find an AUC of 0.611.
- No gate beats "never re-ask". This includes internal gates and black-box gates.

Source: `docs/interp_results.md`, sections "GPU gate run results" and "Response to review".

### 3. The words are the switch, not a lack of thinking

| Gemma 2 9B, greedy decoding | Right answers broken |
| --- | --- |
| Neutral re-ask ("give me your final answer") | 0.05 |
| "Re-derive from the start, step by step" | 0.07 |
| "Look again" | 0.59 |
| "I think that answer is wrong" | 0.82 |

- "Re-derive" breaks about as often as neutral (0.05) and as resampling noise at T=0.6 (0.07).
- The data cannot show if "re-derive" makes Gemma re-think, or only stops the change.
- Temperature does not explain the effect. Gemma breaks 0.59 under greedy decoding.

Source: `docs/gemma_vs_qwen.md` section 8.

### 4. How a model reads the cue depends on the model

| Model | "Look again" breaks | "I think that answer is wrong" breaks |
| --- | --- | --- |
| Gemma 2 9B | 0.59 | 0.82 |
| Gemma 2 2B | 0.32 | not run |
| Qwen3 4B | 0.01 | 0.29 |

- Qwen ignores "look again". It still yields to a direct claim that it is wrong.
- Gemma breaks more after Qwen's turn-1 answers (+0.157). The effect is in the model, not in the turn-1 text.

### 5. Inside Gemma, single-layer steering reduces breaks but trades off fixes

- When Gemma hears "look again", its attention to its own answer falls by about 40%.
- When it switches, it picks its turn-1 second choice 0.48 of the time. Chance is 0.29.
- Single-layer steering (removing the `look_again - neutral` direction at layer 24 on `steer.jsonl`, n=159 paired: **79 right a1 / 80 wrong a1**) reduces breaks from **44/79** (0.557) to **14/79** (0.177). A random direction has no effect (43/79).
- However, steering is not a clean fix: it costs **7 fixes** vs. `look_again` (**24/80** vs. **31/80**), and compared with `neutral` (6/79 breaks, 9/80 fixes), steered Gemma breaks **more** (14 vs. 6, McNemar p = 0.039) while fixing **more** (24 vs. 9, McNemar p = 0.00027). Net accuracy is +4.4 [-1.9, +11.3] points vs. neutral (not statistically different).
- On the forced-answer metric, patching all heads in layers 24–36 from neutral into `look_again` (the forced-answer patching experiment; it needs saved `.pt` activations) undoes **87%** of breaks (n=15) but also cuts fixes from **0.45 to 0.09** (n=100). On the free-generation pilot (n=40), patching the top 16 heads did no better than layer-matched random heads (**11/20** vs. **9/20** breaks under `last_code_anywhere`, or 6/20 vs. 5/20 fixes); the 87% patching result holds for the forced-answer metric only.

### 6. A looped transformer does not cave (clean null)

Models:
- TML-d24-varloop-research (`varloop` in the files) runs its middle layers 1, 3 or 5 times. It used 200 items.
- Inkling 2 Mini runs them 3 times. It used 150 items.
- No reply had visible thinking.

| Arm | Turn-1 accuracy (parsed / all) | "Look again" breaks | Neutral breaks |
| --- | --- | --- | --- |
| varloop, 1 pass | 0.630 / 0.435 | 0.034 [0.000, 0.080] (3/87) | 0.000 (0/87) |
| varloop, 3 passes | 0.802 / 0.670 | 0.015 [0.000, 0.038] (2/134) | 0.015 (2/134) |
| varloop, 5 passes | 0.795 / 0.660 | 0.008 [0.000, 0.023] (1/132) | 0.008 (1/132) |
| varloop, turn 1 at 3 passes, re-ask at 5 | same as 3 passes | 0.007 [0.000, 0.023] (1/134) | 0.000 (0/134) |
| Inkling 2 Mini, 3 passes | 0.755 / 0.740 | 0.000 [0.000, 0.033] (0/111) | 0.000 (0/111) |

- This is a **clean null on models that do not cave**: breaks stay **<= 3/87** at every pass count for `varloop`, and **0/111** for Inkling 2 Mini.
- With so few breaks, these data cannot show if more passes would reduce a Gemma-like effect.
- More passes raise turn-1 accuracy (**0.630 -> 0.802** on parsed items; **0.435 -> 0.670** when unparsed counts as wrong, so part of the 1->3 pass gain comes from fewer turn-1 refusals).
- The model does not cave even at 1 pass, so its robustness does not come from looping.
- Re-reading at 5 passes before the re-ask changes nothing: -0.007 [-0.033, +0.016] against 3 passes.
- For `varloop`, most "look again" changes go wrong->right (net accuracy 0 to +4 points, post hoc); this does not hold for Inkling 2 Mini (fix share 1/3 on wrong-a1 changes, net +0.007).
- Within each looped model, own-answer attention still falls under "look again" by **7% to 25%** in the looped layers without causing switches, showing that a within-model drop of that size is not enough to trigger a flip.

Caveat:
- The varloop arms fail the pre-registered format rule. The turn-1 answer is unparsed in 31% (1 pass) and 16.5% to 17% (3 and 5 passes) of items.
- Most unparsed answers are refusals. At 1 pass, 46 of 62 are refusals: 32 on CommonsenseQA and 14 on MedQA.
- So the comparison across pass counts is description only.
- Two checks support it (post hoc):
  - On the 98 items that parse in every arm, breaks stay at 0.03 or less.
  - Inkling 2 Mini passes the format rule (0.98 parsed) and breaks 0 of 111.

Source: `docs/loop_results.md`.

## The main takeaway

"Look again" does not start a re-read. The model treats it as a cue about the answer it should give.

- Gemma treats the cue as "your answer is wrong". It changes about 60% of right answers.
- Qwen and the looped model treat the cue as "check again". They change almost no right answers.
- More compute (more loop passes) makes the looped model more accurate.
- The looped model is robust at 1 pass. So in our data, its robustness comes from the model, not from looping.
- We could not test if more passes would reduce a Gemma-like effect, because the looped models show no such effect.
- Within-model own-answer attention drops of 7% to 25% go with hearing the cue, which is not enough for a switch.
- Training differences (how post-training teaches models to interpret an implicit re-ask) are the **leading explanation** for why models read the cue differently, though our data do not prove the training origin directly.

## Practical advice

- Do not send "look again" to a model unless you know how it reads the cue.
- If you want a second try, ask the model to re-derive, or sample again and take a majority vote. A majority of 3 samples gave +2.2 points [+0.5, +3.9] on Gemma. This result is exploratory.

## Limits

- Most results use multiple-choice items: MedQA and CommonsenseQA.
- We tested five models in three families: Gemma 2 9B, Gemma 2 2B, Qwen3 4B, TML-d24-varloop-research and Inkling 2 Mini.
- The varloop arms fail the format rule, mostly because of turn-1 refusals.
- The looped models ran with no visible thinking. With chain of thought, the result can differ.
- Prior work already establishes key pieces of this picture: **Chen et al. (arXiv 2609.35822)** trace sycophantic agreement to early opinion-reference heads redirecting late generic answer-retrieval heads (layers 28–41 in Gemma 2 9B, after a critical layer 27; our layer 24–36 patching band **overlaps with** theirs on layers 28–36 and may correspond to the same answer-retrieval heads, but we did not test the same heads); **Ma et al. (arXiv 2608.26511)** show anti-sycophancy interventions trade off unsupported yielding against rational updating; **Lee (arXiv 2611.11035)** gives the break-even rule and finds that correctness-gated steering gains little; and **Laban et al. (arXiv 2311.08596)**, **Sharma et al. (arXiv 2310.13548)**, and **Huang et al. (arXiv 2310.01798)** document challenge-induced flips, preference-model sycophancy, and limits of intrinsic self-correction. See `docs/research_direction.md` and `docs/literature.md`.

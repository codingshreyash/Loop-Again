# Takeaways: why "look again" does not make a model look again

Date: 2026-11-29. This page is the short version. Each line points to the full results.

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
| Net accuracy, "always look again" against "never re-ask" | -32.3 points [-37.3, -27.2] | `docs/interp_results.md`, GPU gate run |

The decision to change does not depend on whether the answer was right.

### 2. The model knows that it will change, but not if the change is good

- An attention signal tells changed answers from unchanged answers. The AUC is about 0.99.
- The same signal does not tell a fix from a break. The AUC is 0.525 [0.455, 0.595].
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

### 5. Inside Gemma, one direction drives the change

- When Gemma hears "look again", its attention to its own answer falls by about 40%.
- When it switches, it picks its turn-1 second choice 0.48 of the time. Chance is 0.29.
- If we remove the "look again" direction at one layer, breaks fall from 44/79 to 14/79. A random direction has no effect.
- After steering, Gemma acts like the neutral re-ask. It does not do better than neutral.

### 6. Preliminary: a looped transformer does not cave (run in progress)

Model: TML-d24-varloop-research. It runs its middle layers 1, 3 or 5 times. Items: 200, with no visible thinking.

| Passes | Turn-1 accuracy | "Look again" breaks | "Look again" fixes | Neutral fixes |
| --- | --- | --- | --- | --- |
| 1 | 0.63 (87/138) | 0.03 (3/86) | 0.10 (5/50) | 0.04 (2/49) |
| 3 | 0.80 (134/167) | 0.01 (2/134) | 0.24 (8/33) | 0.15 (5/33) |

- These numbers are preliminary. They are not the pre-registered analysis.
- More passes give higher turn-1 accuracy.
- The model does not cave at 1 pass. So its robustness does not come from looping.
- For this model, "look again" fixes more errors than neutral, and breaks almost nothing.
- The 5-pass arm, the "re-read at 5 passes" arm and Inkling 2 Mini are still running.

## The main takeaway

"Look again" does not start a re-read. The model treats it as a cue about the answer it should give.

- Gemma treats the cue as "your answer is wrong". It changes about 60% of right answers.
- Qwen and the looped model treat the cue as "check again". They change almost no right answers.
- More compute (more loop passes) makes the looped model more accurate. On the preliminary data, it does not change how the model reads the cue.
- Training sets how a model reads the cue. Compute does not.

## Practical advice

- Do not send "look again" to a model unless you know how it reads the cue.
- If you want a second try, ask the model to re-derive, or sample again and take a majority vote. A majority of 3 samples gave +2.2 points [+0.5, +3.9] on Gemma. This result is exploratory.

## Limits

- Most results use multiple-choice items: MedQA and CommonsenseQA.
- We tested four models in three families: Gemma 2 9B, Gemma 2 2B, Qwen3 4B and the looped model. Inkling 2 Mini is still running.
- The looped-model result is preliminary.
- Some looped-model replies refuse medical questions.
- Lee (arXiv 2611.11035) reports related results. That paper gives the break-even rule and finds that a correctness gate gains little. See `docs/research_direction.md`.

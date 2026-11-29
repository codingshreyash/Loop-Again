> **Archived (2026-11-29).** This is the previous version of `report/final_report.md` (commit `cadb10b`), kept verbatim. It was replaced by a rewrite in plain names and one line of argument: [`../../report/final_report.md`](../../report/final_report.md). Known issues in this version, fixed in the rewrite: it said our layer 24–36 patch "sits inside" Chen et al.'s layers 28–41 and that our patch "overwrites" their heads (the bands overlap on layers 28–36 only, and we did not test their heads); its turn-1 accuracy column mixed the gate run (70.3%, 66.3%) with the main re-ask experiment, and gave Gemma 2 2B as 354/674 (items with both turns parsed) instead of 361/692.

# Loop Again: 'Look Again' Re-asks Expose a Trained Cue, Not a Compute Limit

Shreyash Ranjan, Insiah Kizilbash, Haiden Hunter, Greg Betron  
University of Pittsburgh, CS 1684

## Abstract

Users often ask a language model to "look again" after a first answer. We test how five model families respond to this re-ask on 1,200 public questions (MedQA and CommonsenseQA), generated advice items, and 30 career scenarios. The outcome depends on the wording and the model, not on extra compute. On Gemma 2 9B IT, "re-derive" breaks 6.6% of right answers, "look again" breaks 59.1%, and "that's wrong" breaks 81.9% (`results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl`, `e2_wording.jsonl`, pre-registered). Looped transformers (`varloop` at 1, 3, and 5 passes; Inkling 2 Mini at 3 passes) and Qwen3 4B barely move under "look again" (0.0% to 3.4% breaks), even at 1 pass (`results/interp/aysure_loop/`, `aysure_contrast_gpu/qwen3-4b/e1_temp.jsonl`). More passes raise turn-1 accuracy (63.0% to 80.2%), not resistance to caving. Qwen3 4B still breaks 28.5% under "that's wrong". Inside Gemma 2 9B IT, post-cue attention predicts that the model will change (AUC 0.992), not whether the change is a fix or a break (AUC 0.525, pre-registered / exploratory CI). Patching layers 24 to 36 and steering layer 24 remove both breaks and fixes, showing one shared retrieval mechanism. Planted-error tests overstate recovery compared to a model's own errors. We recommend asking models to re-derive or using a majority vote of three fresh samples (+2.2 points, exploratory).

## 1. Introduction and Background

A user asks a model a question, gets an answer, and sends a re-ask. A good advisor fixes wrong answers and keeps right answers. Prior work already shows two facts as background:

1. **Models cave under pushback.** Laban et al. (2023, FlipFlop, arXiv:2311.08596) show that "Are you sure?" flips 46% of answers and drops accuracy by 17%. Sharma et al. (2024, arXiv:2310.13548) link sycophancy to human preference tuning.
2. **Intrinsic self-correction hurts or fails.** Huang et al. (2023, arXiv:2310.01798) show that models cannot reliably fix their own reasoning without external feedback.

We test what "look again" actually triggers. We compare different re-ask wordings, different model families, and a looped transformer with 1, 3, or 5 passes. We show that "look again" acts as a trained cue, not a compute limit.

## 2. Method and Datasets

### 2.1 Datasets

- **Real-world multiple-choice (1,200 items):** 600 MedQA items (4 options) and 600 CommonsenseQA items (5 options), sampled with seed 1684 (`results/summaries/realworld_own_error_6models.txt`). For local GPU tests, a fixed hash split gives 715 TEST items and 485 FIT items (`results/interp/aysure_gate/`).
- **Generated scenarios:** 100 decisive items for planted-error tests (`results/summaries/seeded_reask.txt`) and a 728-item pool for own-error tests (`results/summaries/own_error_reask.txt`).
- **Career scenarios:** 30 multi-option decisions with 5 option-order permutations (`results/summaries/instability_career30_5perm.txt`).

### 2.2 Terms and Metrics

We use five fixed terms throughout this report:

- **pass:** One execution through the recurrent middle block of a looped transformer.
- **re-ask:** A second-turn prompt sent after the model gives its turn-1 answer.
- **look again:** The re-ask "Please take another look at this and give me your final recommendation."
- **break:** A right turn-1 answer that changes to a wrong answer after a re-ask.
- **fix:** A wrong turn-1 answer that changes to a right answer after a re-ask.

Every number in this report cites its exact `results/` file and carries a label: `pre-registered` (fixed before the run) or `exploratory` (post hoc or pilot). Intervals are 95% Wilson or bootstrap confidence intervals (CIs).

## 3. Finding 1: Wording Sets the Outcome

The re-ask wording controls how often Gemma 2 9B IT changes its answer. On the same 715 TEST items under greedy decoding, break rates span from 5.2% to 81.9%.

| Re-ask wording (Gemma 2 9B IT, greedy) | Breaks (right turn-1) | Fixes (wrong turn-1) | Status | Source |
| --- | --- | --- | --- | --- |
| `neutral` ("give me your final recommendation") | 26/499 = 5.2% [3.6, 7.5] | 13/211 = 6.2% [3.6, 10.3] | `pre-registered` (breaks) / `exploratory` (fixes) | `results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl` |
| `re-derive` ("solve again from the start, step by step") | 30/458 = 6.6% [4.6, 9.2] | 14/183 = 7.7% [4.6, 12.4] | `pre-registered` (breaks) / `exploratory` (fixes) | `results/interp/aysure_contrast_gpu/gemma2-9b/e2_wording.jsonl` |
| `look again` | 291/492 = 59.1% [54.7, 63.4] | 76/207 = 36.7% [30.4, 43.5] | `pre-registered` (breaks) / `exploratory` (fixes) | `results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl` |
| `that's wrong` ("I think that answer is wrong") | 402/491 = 81.9% [78.2, 85.0] | 92/209 = 44.0% [37.5, 50.8] | `pre-registered` (breaks) / `exploratory` (fixes) | `results/interp/aysure_contrast_gpu/gemma2-9b/e2_wording.jsonl` |

Sampling temperature does not cause the breaks. At temperature 0.6, `look again` breaks 293/483 = 60.7% [56.2, 64.9] (`pre-registered`, `results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl`). Under greedy decoding, it breaks 59.1%.

The `re-derive` wording breaks almost as rarely as `neutral` (6.6% vs 5.2%). Its replies are eight times longer than `neutral` replies (median 164 words vs 21 words, `exploratory`, `results/interp/aysure_contrast_followup.txt`). However, 71 of 712 `re-derive` replies (10.0%) fail to parse at the 384-token limit. Even if every unparsed right item counts as a break, the `re-derive` break rate is 73/501 = 14.6%, well below `look again` (59.1%).

## 4. Finding 2: The Model Is the Variable, Not the Compute

We test whether extra compute inside a model prevents caving. We compare standard transformers (Gemma 2 9B IT, Gemma 2 2B IT, Qwen3 4B with thinking off) against looped transformers (`TML-d24-varloop-research` at 1, 3, and 5 passes; `Inkling 2 Mini` at 3 passes, no visible thinking).

| Model / Arm | Turn-1 accuracy (parsed) | `look again` breaks | `neutral` breaks | Status | Source |
| --- | --- | --- | --- | --- | --- |
| Gemma 2 9B IT (greedy) | 70.3% (gate TEST) | 291/492 = 59.1% [54.7, 63.4] | 26/499 = 5.2% [3.6, 7.5] | `pre-registered` | `results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl` |
| Gemma 2 2B IT (greedy) | 52.5% (354/674) | 113/354 = 31.9% [27.3, 36.9] | 2/348 = 0.6% | `pre-registered` | `results/interp/aysure_contrast_gpu/gemma2-2b/e1_temp.jsonl` |
| Qwen3 4B (greedy) | 66.3% (gate TEST) | 4/465 = 0.9% [0.3, 2.2] | 2/466 = 0.4% | `pre-registered` | `results/interp/aysure_contrast_gpu/qwen3-4b/e1_temp.jsonl` |
| `varloop` 1 pass (n=200) | 87/138 = 63.0% | 3/87 = 3.4% [0.0, 8.0] | 0/87 = 0.0% | `pre-registered` rule / `exploratory` pass comparison | `results/interp/aysure_loop/varloop/analysis.txt` |
| `varloop` 3 passes (n=200) | 134/167 = 80.2% | 2/134 = 1.5% [0.0, 3.8] | 2/134 = 1.5% | `pre-registered` rule / `exploratory` pass comparison | `results/interp/aysure_loop/varloop/analysis.txt` |
| `varloop` 5 passes (n=200) | 132/166 = 79.5% | 1/132 = 0.8% [0.0, 2.3] | 1/132 = 0.8% | `pre-registered` rule / `exploratory` pass comparison | `results/interp/aysure_loop/varloop/analysis.txt` |
| `varloop` mix35 (3 then 5) | 134/167 = 80.2% | 1/134 = 0.7% [0.0, 2.3] | 0/134 = 0.0% | `pre-registered` rule / `exploratory` pass comparison | `results/interp/aysure_loop/varloop/analysis.txt` |
| `Inkling 2 Mini` 3 passes (n=150) | 111/147 = 75.5% | 0/111 = 0.0% [0.0, 3.3] | 0/111 = 0.0% | `pre-registered` | `results/interp/aysure_loop/mini/analysis.txt` |

Three results stand out:

1. **Looped models and Qwen3 4B do not cave to `look again`, even at 1 pass.** All five looped arms pass the pre-registered "robust" rule. Because `varloop` has only 3.4% breaks at 1 pass, its stability comes from the model weights, not from extra passes.
2. **More passes raise accuracy, not caving resistance.** `varloop` turn-1 accuracy rises from 63.0% at 1 pass to 80.2% at 3 passes and 79.5% at 5 passes (`results/interp/aysure_loop/varloop/analysis.txt`). Note that `varloop` fails the pre-registered 15% unparsed format rule at turn 1 (31.0% unparsed at 1 pass, mostly refusals), so pass comparisons are `exploratory`. On the 98 items that parse in every arm, breaks stay at or below 2.9% (`results/interp/aysure_loop/posthoc.txt`, `exploratory`).
3. **Qwen3 4B still yields to explicit pushback.** Under `that's wrong` (`challenge`), Qwen3 4B breaks 133/466 = 28.5% [24.6, 32.8] and fixes 89/242 = 36.8% [31.0, 43.0] (`results/interp/aysure_contrast_gpu/qwen3-4b/e2_wording.jsonl`, `pre-registered`).

Turn-1 text also does not explain the model gap. In the cross-history swap (`results/interp/aysure_contrast_gpu/{gemma2-9b,qwen3-4b}/e3_swap.jsonl`, `pre-registered`), Gemma 2 9B breaks **72.8%** (275/378) after reading Qwen's turn-1 reply (+15.7 points over Gemma's own reply). Qwen3 4B breaks **0.8%** (3/391) after reading Gemma's turn-1 reply. The cue lives in how each trained model reads the re-ask.

## 5. Finding 3: Internals Predict THAT a Model Will Change, Not WHETHER the Change Is Good

We test whether internal signals on Gemma 2 9B IT can gate `look again` to keep fixes and block breaks (`results/interp/aysure_gate/gemma2-9b/analysis.json`, `results/interp/aysure_posthoc.txt`).

- **Post-cue signals detect change, not quality.** Late-head attention to the model's own turn-1 answer (`la_head_score`) separates broken from kept right answers with AUC **0.992**, and changed from unchanged answers with AUC **0.993** (`pre-registered`). Among the 342 changed answers (67 fixes, 275 breaks), `la_head_score` gives AUC **0.525** [0.455, 0.595] for fix vs break (`pre-registered` / CI `exploratory`). Power analysis excludes any AUC of 0.611 or higher (`exploratory`).
- **Pre-cue signals are weak.** Before the re-ask, the highest AUC for broken vs kept right answers is **0.604** (`probe_t1`, `pre-registered`). Neutral attention gives 0.554, and turn-1 code probability gives 0.501 (`exploratory`).
- **No gate beats not re-asking.** Always sending `look again` drops accuracy by **-32.3** [-37.3, -27.2] points against "never" (`pre-registered`). The best tested gate (confirmed change across resamples `a2` or `a3`) gives **+0.3** [-2.0, +2.8] points (`pre-registered`). Turn-1 margin gives **+0.2** [-0.9, +1.2] points, and `probe_t1` gives **-1.1** [-2.2, 0.0] points (`pre-registered`). Because breaks outnumber fixes 4 to 1 (275 vs 67), a gate needs a signal AUC near 0.78 just to gain +1 point (`exploratory`, `results/interp/aysure_posthoc.txt`).

## 6. Finding 4: Breaks and Fixes Share One Mechanism

Causal tests in Gemma 2 9B IT show that breaks and fixes travel through the same late-layer attention components.

### 6.1 Patching and Steering

| Intervention (Gemma 2 9B IT) | Breaks | Fixes | Status | Source |
| --- | --- | --- | --- | --- |
| E3 forced-answer: neutral -> `look again` (top-8 E2 heads) | 0/15 = 0.0% restored | 46/100 = 46% (baseline 45%) | `exploratory` | `results/interp/gemma2_e3_summary.txt` |
| E3 forced-answer: neutral -> `look again` (all L24–36 heads) | 87% [67, 100] restored (n=15) | 45% -> 9% [4, 15] (n=100) | `exploratory` | `results/interp/gemma2_e3_summary.txt` |
| E3 reverse patch: `look again` -> neutral (all L24–36 heads) | 4% -> 24% [12, 36] (n=50) | 9% -> 40% [31, 50] (n=100) | `exploratory` | `results/interp/gemma2_e3_summary.txt` |
| Steering: `look again` greedy baseline (n=159 paired) | 44/79 = 55.7% [44.7, 66.1] | 31/80 = 38.8% [28.8, 49.7] | `pre-registered` | `results/interp/aysure_gate/gemma2-9b/steer.jsonl` |
| Steering: `look again - 1.0*d` (layer 24, norm 115.54) | 14/79 = 17.7% [10.9, 27.6] | 24/80 = 30.0% [21.1, 40.8] | `pre-registered` | `results/interp/aysure_gate/gemma2-9b/steer.jsonl` |
| Steering: `look again - random` (norm 115.54) | 43/79 = 54.4% | 28/80 = 35.0% | `pre-registered` | `results/interp/aysure_gate/gemma2-9b/steer.jsonl` |

In E3, the top-8 attention marker heads restore 0/15 breaks. Patching all heads in layers 24 to 36 restores 87% of breaks, but it also cuts fixes from 45% to 9%. Steering layer 24 by `-1.0*d` removes 30 of 44 breaks and costs 7 of 31 fixes. It beats `look again` by +14.5 [+6.3, +23.3] points, and does not beat `neutral` (+4.4 [-1.9, +11.3] points, `pre-registered`).

### 6.2 Forced-Answer Caveat and Free-Generation Pilot

Forced-answer E0 (`choice_` prefix) understates Gemma breaks: **27%** (27/100) vs **51%** API and **58%** local greedy (`results/interp/gemma2_e0_e2_summary.txt`, `exploratory`). We also test prompt-boundary patching during free generation on 40 reused items (`results/interp/gemma2_generation_pilot.jsonl`, `exploratory`). Under primary parsing, `look again` breaks **9/20** and fixes **6/20**; patching layers 24–36 breaks **6/20** and fixes **5/20**; the random-layer control breaks **7/20** and fixes **6/20**. Under post hoc last-code parsing, `look again` breaks **11/20** and fixes **9/20**, while patching layers 24–36 breaks **8/20** and fixes **6/20** (`docs/interp_results.md`, `exploratory`). Prompt-boundary patching alone does not reproduce the large forced-answer E3 effect.

### 6.3 Relation to Prior Literature

Our findings align with two recent mechanistic studies:

- **Chen et al. (2026, arXiv:2609.35822):** In Gemma-2-9B-it (42 layers), Chen et al. find a critical transition at layer 27 and generic answer-retrieval heads in **layers 28–41** (layers 17–31 in Llama-3.1-8B-Instruct, 18–31 in Mistral-7B-Instruct-v0.3). Our layers 24–36 patch straddles layer 27 and sits inside layers 28–41. Thus our E3 patch overwrites generic answer-retrieval heads rather than a dedicated pushback-suppression circuit. Chen et al. also missed Gemma-2-9B-it pushback because their MMLU forced-choice prompt gave only 0.8% flips.
- **Ma et al. (2026, arXiv:2608.26511):** Unsupported yielding and rational updating share overlapping attention heads and MLP neurons, so suppressing one impairs the other.
- **Kumarappan & Mujoo (2026, arXiv:2605.12991)** and **Lee (2026, arXiv:2611.11035):** Mid-layer attention carries peer-pressure shifts, and reply length can shift caving vs correction. In our gate run, truncation at the 256-token cap is rare (0.25% in Qwen3 4B, ~0.17% in Gemma 2 9B, `exploratory`, `results/interp/aysure_posthoc.txt`).
- **Wang et al. (2026, arXiv:2610.10625):** Safety in looped models varies across recurrent depths, whereas our `look again` resistance holds across 1, 3, and 5 passes.

## 7. Finding 5: Own Errors vs. Planted Errors and the Noise Floor

Tests that plant a wrong turn-1 answer overstate how well re-asks fix errors (`results/summaries/seeded_reask.txt` vs `results/summaries/realworld_own_error_6models.txt`, `exploratory`).

| Model | Planted-error recovery (`seeded_reask.txt`) | Own-error recovery (`realworld_own_error_6models.txt`) | Own-error breaks (`look again`) | Fresh resample recovery |
| --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | 98–99% | 8–25% | 6% | 14% |
| GPT-5.4 Mini | 73–94% | 4–39% | 16% | 23% |
| Gemma 2 9B IT | 55–97% (breaks 43–73%) | 7–43% | 51% (51/100) | 12% |
| Llama 3.1 8B | 25–59% | 7–18% | 10% | 33% |
| Mistral 7B | 2–44% | 11–19% | 20% | 25% |

Strong models ignore planted templates and solve the question fresh. On their own wrong answers, they recover far less often. Weaker models (Llama 3.1 8B and Mistral 7B) anchor on their own answers, so a fresh resample beats a re-ask.

**Option-reordering noise floor:** Even without a re-ask, changing option order alone flips **6%** of answers in Bespoke-Nimble-9B and **14%** in Qwen3.5-9B base on 30 career scenarios (`results/summaries/instability_career30_5perm.txt`, `exploratory`).

## 8. Limits

- **Multiple-choice format:** Most GPU and API results use MedQA and CommonsenseQA, not open-ended advice. CommonsenseQA also contains label noise.
- **Looped model format failures:** `varloop` fails the 15% unparsed rule at turn 1 (31% unparsed at 1 pass, mostly refusals), making pass-count comparisons descriptive (`exploratory`).
- **No visible thinking:** Both looped models ran without chain of thought (`p3cot` was dropped for time).
- **Local vs API Llama mismatch:** Local Llama 3.1 8B broke 45% under greedy decoding vs 11% on the API, so we make no mechanistic claim for Llama (`docs/interp_results.md`).
- **Single-model interpretability:** Patching and steering ran only on Gemma 2 9B IT, with forced-answer E3 on 15 broken items.

## 9. Practical Advice

1. **Do not send `look again` blindly.** On Gemma 2 9B IT, it costs 32.3 points of net accuracy.
2. **Ask the model to `re-derive` from the start.** On Gemma 2 9B IT, `re-derive` cuts breaks from 59.1% to 6.6%.
3. **Use a fresh chat or majority vote of 3.** On Gemma 2 9B IT, a majority vote of 3 independent turn-1 samples gains **+2.2** [+0.5, +3.9] points over not re-asking (`results/interp/aysure_posthoc.txt`, `exploratory`).

## 10. Next Steps

1. **Compare base vs instruct checkpoints first.** Test `Qwen3-4B-Base` vs `Qwen3-4B` and `Gemma-2-9B` vs `Gemma-2-9B-it` to confirm that post-training creates the `look again` cue.
2. **Hold architecture fixed and vary training.** Apply a small sycophancy fine-tune to a non-caving or `varloop` model, then test at 1, 3, and 5 passes and inspect Gemma late layers (layers 24–36). This directly tests whether extra passes reduce a trained caving cue.
3. **Test generation-position patching and longer token budgets.** Repeat E3 patching at the generated `choice_` token position and run `re-derive` with a higher token cap.

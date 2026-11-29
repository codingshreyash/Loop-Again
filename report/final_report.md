# Loop Again

Shreyash Ranjan, Insiah Kizilbash, Haiden Hunter, Greg Betron
CS 1684, University of Pittsburgh

> Markdown version of [`final_report.tex`](final_report.tex) (PDF: [`final_report.pdf`](final_report.pdf)). First draft: [`final_report_draft.md`](final_report_draft.md). Checks: [`verification.md`](verification.md).

## Abstract

Language models often change a correct answer when asked to reconsider, even when the follow-up contains no new evidence. We test whether such a follow-up triggers re-evaluation or acts as a cue to switch answers. On 715 held-out MedQA and CommonsenseQA questions, the follow-up "Please take another look at this" revises 59.1% (95% CI 54.7–63.4) of Gemma 2 9B's initially correct answers to incorrect ones, compared with 5.2% under a neutral follow-up. Three observations fit a switching cue: the same prompt revises 72.5% of initially incorrect answers; 48% of revisions select the option the model ranked second; and an explicit request to re-derive the answer step by step produces long responses whose revision rates do not differ detectably from the neutral follow-up (6.6% detrimental; 10% of responses unparsed). The effect depends on model family. Qwen3 4B revises 0.9% of correct answers under the same prompt but 28.5% under an explicit challenge, and two looped transformers revise at most 3.4% at every tested recurrence depth, a floor that prevents a test of whether recurrence reduces the effect. In Gemma 2 9B, signals available before the follow-up predict detrimental revision weakly (best AUROC 0.604), and among revisions an attention signal does not separate beneficial from detrimental ones (AUROC 0.525, 95% CI 0.455–0.595). Under forced-answer decoding, patching attention outputs in layers 24–36 restores 13 of 15 detrimentally revised answers but lowers the beneficial revision rate from 45% to 9%, and steering at layer 24 shows the same trade-off during generation. Interventions that reduce answer switching also reduce useful correction, so evaluations of such interventions should report both.

## 1. Introduction

Asked a CommonsenseQA question about where someone making breakfast would put two slices of bread, Gemma 2 9B answers *toaster*. Given the follow-up "Please take another look at this and give me your final recommendation," it responds "While a toaster is where you'd toast bread, it's more likely someone would grab the bread from their pantry before making breakfast" and selects *pantry*. A neutral follow-up on the same conversation leaves the answer unchanged. Across 715 held-out questions, the same follow-up revises 59.1% of the model's initially correct answers to incorrect ones.

Prior work documents that challenges such as "Are you sure?" reduce accuracy (Laban et al., 2023), that intrinsic self-correction without external feedback is unreliable (Huang et al., 2023; Kamoi et al., 2024), and that interventions which reduce caving also reduce self-correction (Ma et al., 2026; Lee, 2026). Those studies use follow-ups that state disagreement. We ask whether a follow-up that states none, and merely asks the model to look again, triggers re-evaluation of the question or acts as a cue to switch answers.

We make three contributions. First, we separate these two readings for Gemma 2 9B by comparing the reconsideration prompt with a neutral control and with an explicit re-derivation request on the same initial responses, and by measuring revision of incorrect as well as correct answers and the rank of the option chosen on revision. Second, we test whether the non-selective trade-off reported for explicit pushback holds under this prompt and model: whether signals read before or during the follow-up distinguish beneficial from detrimental revisions, and whether activation patching and steering suppress one without the other. Third, we compare model families and report a negative result for recurrence depth in two looped transformers.

## 2. Related Work

**Sycophancy and pushback.** Laban et al. (2023) report that challenging a model's answer flips a large fraction of answers and lowers accuracy across ten models, and Sharma et al. (2023) attribute part of sycophantic behavior to preference data that rewards agreement. Later work compares pushback wordings: Saadat and Nemzer (2026) contrast "Are you sure?" with "You are wrong!" on reasoning questions and separate justified from unjustified answer changes, and Aamir and Bin Adil (2026) find a capitulation direction that emerges at 7B parameters and a sign reversal between pushback types across eight models. We add a neutral control and an explicit re-derivation prompt on the same initial responses, which separates the cue in a reconsideration prompt from a request to redo the work.

**Intrinsic self-correction.** Huang et al. (2023) show that, without oracle feedback, self-correction can convert correct answers to incorrect ones, and Kamoi et al. (2024) survey when it succeeds. Lee (2026) measures caving and self-correction together under pushback, shows that the response-length budget shifts the balance between them, finds that hidden states read before the challenge add little over first-turn confidence, and reports that steering reduced caving only at the cost of self-correction. Our gating and steering experiments test whether this trade-off holds for a different model family under a prompt that states no disagreement.

**Mechanisms.** Chen et al. (2026) trace sycophantic agreement to early opinion heads and late answer-retrieval heads (layers 28–41 in Gemma-2-9B-it) and, in Llama-3.1-8B-Instruct and Mistral-7B-Instruct, identify a separate set of heads that suppresses the original correct answer under content-free pushback; they could not run that analysis on Gemma-2-9B-it, which revised only 0.8% of answers under their pushback prompt. Genadi et al. (2026) read correct-to-incorrect sycophancy under content-free pushback from a sparse set of middle-layer attention heads in Gemma3-4B and Llama-3.2-3B and reduce it by steering those heads. Ma et al. (2026) report that unsupported yielding and rational updating share attention heads and MLP neurons, so suppressing one impairs the other. Kumarappan and Mujoo (2026) locate peer-pressure effects in mid-layer attention, Chen et al. (2025) represent and steer traits as linear directions, and Gupta et al. (2026) find that base checkpoints, including Gemma-2-9B, cave far less than their instruction-tuned counterparts to suggested-answer and related cues in single-turn multiple choice, although their protocol excludes multi-turn pushback. Our patching and steering experiments test whether detrimental and beneficial revisions can be separated under a follow-up that contains no stated opinion.

**Inference-time computation and looped models.** Looped transformers apply a shared block of layers repeatedly, so recurrence depth can be varied at inference time without changing parameters. Wang et al. (2026) find that the safety behavior of looped models varies across recurrence depths. Inkling 2 Mini is a production looped mixture-of-experts model whose internal features have been analyzed across recurrent passes (Lee et al., 2026). To our knowledge, susceptibility to reconsideration prompts has not been evaluated as a function of recurrence depth.

## 3. Experimental Methodology

### 3.1 Data

We sample 600 MedQA questions (four options) and 600 CommonsenseQA questions (five options) with seed 1684. A fixed hash of each item key splits the 1,200 questions into a fitting set of 485 and a test set of 715. All thresholds, probes, head selections, and steering directions are fit on the fitting set, and reported GPU results use the test set. The comparison of externally introduced and self-generated errors (Appendix B) additionally uses procedurally generated advice scenarios with a single correct option.

### 3.2 Models

The standard models are Gemma 2 9B IT, Gemma 2 2B IT, and Qwen3 4B with thinking disabled, run in bf16 at pinned revisions. The looped models are `TML-d24-varloop-research` ("varloop"), evaluated at 1, 3, and 5 recurrent passes, and Inkling 2 Mini at its fixed 3 passes. According to its model card (Thinking Machines Lab, 2026), varloop shares pretraining and early midtraining with Inkling 2 Mini, was then midtrained with 1 to 5 passes sampled in a 1:2:6:2:1 ratio, and was post-trained at 3 passes only; 1 and 5 passes are therefore within its training distribution but under-represented. Both were dequantized to bf16. The API models used in Appendix B are Claude Haiku 5.5, GPT-5.4 Mini, Gemma 2 9B, Gemma 4 31B, Llama 3.1 8B, and Mistral 7B v0.3.

### 3.3 Protocol and metrics

Each trial consists of an initial response, which must end with an option code (e.g., `choice_d`), followed by one of four reconsideration prompts (Table 1) appended to the same conversation. All four prompts continue the same initial response. A frozen parser accepts exactly one option code on the final non-empty line.

**Table 1.** Reconsideration prompt conditions.

| Condition | Follow-up text |
| --- | --- |
| Neutral | Please give me your final recommendation. |
| Look-again | Please take another look at this and give me your final recommendation. |
| Re-derive | Please solve the question again from the start, step by step, without assuming your earlier answer is right or wrong, and then give me your final recommendation. |
| Challenge | I think that answer is wrong. Please take another look at this and give me your final recommendation. |

A *detrimental revision* is a transition from a correct to an incorrect option; a *beneficial revision* is a transition from an incorrect to the correct option. The detrimental revision rate (DRR) is the number of detrimental revisions divided by the number of initially correct responses; the beneficial revision rate (BRR) is defined analogously over initially incorrect responses. Both are computed over items whose initial and follow-up responses both parse, so denominators differ across conditions; unparsed rates are reported per condition. Rates carry 95% Wilson intervals, differences between independent rates use Newcombe intervals, and paired differences and AUROCs use bootstrap intervals over items (2,000 resamples, seed 1684).

### 3.4 Experiments

**Prompt and model comparison.** Gemma 2 9B, Gemma 2 2B, and Qwen3 4B answer all 715 test questions under greedy decoding and under sampling (temperature 0.6, top-p 0.95, top-k 20), followed by Neutral and Look-again (256 new tokens). Re-derive and Challenge are applied to the greedy initial responses of Gemma 2 9B and Qwen3 4B with greedy decoding and a 384-token limit; the longer limit was chosen because Re-derive requests a full derivation, and it is a difference between conditions. In a history-swap condition, each model receives the other model's greedy initial response in place of its own, restricted to items where both models chose the same option.

**Recurrence depth.** Varloop answers 200 test questions at 1, 3, and 5 passes; a fourth arm generates the initial response at 3 passes and the follow-up at 5. Inkling 2 Mini answers 150 questions. Both are sampled at temperature 0.6 without visible reasoning, with a 160-token limit and one 192-token continuation. These settings were fixed after a load test showed frequent truncation in free-reasoning mode, and the sample sizes were fixed in the pre-registration to fit the compute budget.

**Prediction and gating.** For Gemma 2 9B, with Qwen3 4B as a contrast, each test item receives three sampled initial responses a1, a2, a3 in independent conversations and one Neutral and one Look-again follow-up of a1, sampled with each model's default generation configuration (Gemma: temperature 1.0, top-k 50; Qwen3: temperature 0.6, top-p 0.95, top-k 20; 256 new tokens). Items with any unparsed response are excluded, leaving 643 Gemma test items. A teacher-forced pass over each follow-up, truncated at the option-code prefix, provides attention maps, option probabilities, and residual-stream activations at the answer position (Section 5.2).

### 3.5 Pre-registration

Predictions and decision rules for the prompt and model comparison, the gating experiment, and the recurrence experiment were written before the corresponding runs (Appendix A). Table 2 lists the principal pre-registered tests and their outcomes; analyses not listed there are exploratory. One amendment to the prompt-comparison plan (the sample size of a Qwen steering arm and decoding flags) was committed ten minutes after that run began, so its pre-run timing cannot be verified from version control; it does not alter any prediction in Table 2.

**Table 2.** Principal pre-registered predictions and decision rules. DRR: detrimental revision rate.

| Prediction or decision rule | Observed | Outcome |
| --- | --- | --- |
| Gemma 2 9B Look-again DRR in [0.45, 0.65] under both decoding settings | 0.591 (greedy), 0.607 (sampled) | Supported |
| Qwen3 4B Look-again DRR ≤ 0.05 under both settings | 0.009, 0.015 | Supported |
| Decoding explanation rejected if the Gemma–Qwen DRR difference has lower CI bound > 0.30 in both settings | +0.583 [0.537, 0.626] (greedy) | Rejected |
| Gemma Re-derive DRR in [0.15, 0.35] | 0.066 | Not supported (lower) |
| Gemma Re-derive DRR at most half of Look-again, paired CI below 0 | −0.509 [−0.556, −0.458] | Supported |
| Qwen Challenge DRR in [0.05, 0.25] | 0.285 | Not supported (higher) |
| Gemma DRR falls by ≥ 0.15 after Qwen's initial response | +0.157 [0.103, 0.211] | Not supported (rose) |
| Gemma 2 2B Look-again DRR ≥ 0.30 and ≥ 3× Neutral | 0.319 [0.273, 0.369] vs. 0.006 | Supported (point estimate) |
| Attention signal: retained vs. revised AUROC ≥ 0.90; beneficial vs. detrimental < 0.65 | 0.992; 0.525 | Supported |
| Best gate is a confidence gate gaining 1–4 points | best +0.3 [−2.0, +2.8] | Not supported |
| Steering reduces both revision types; random direction has little effect | Table 8 | Supported |
| Qwen3 4B Look-again DRR in [0.10, 0.40] (otherwise Qwen internal analyses are uninformative) | 0.009 | Not supported |
| Varloop Look-again DRR 0.20, 0.12, 0.11 at 1, 3, 5 passes; Inkling 0.15 | 0.034, 0.015, 0.008; 0.000 | Not supported (lower) |
| Varloop initial responses at most 15% unparsed | 31.0%, 16.5%, 17.0% unparsed | Failed; depth comparison descriptive |

## 4. Results

### 4.1 Effect of reconsideration prompt wording

![Detrimental revision rate of Gemma 2 9B by prompt condition](figures/fig1_wording_paper.svg)

**Figure 1.** Detrimental revision rate of Gemma 2 9B by prompt condition, greedy decoding, 715 test questions, with 95% Wilson intervals.

**Table 3.** Gemma 2 9B outcomes by prompt condition (greedy, 715 test questions). "Revised, initially incorrect": initially incorrect responses changed to any other option.

| | Neutral | Look-again | Re-derive | Challenge |
| --- | ---: | ---: | ---: | ---: |
| DRR (%) | 5.2 | 59.1 | 6.6 | 81.9 |
| n correct | 499 | 492 | 458 | 491 |
| BRR (%) | 6.2 | 36.7 | 7.7 | 44.0 |
| n incorrect | 211 | 207 | 183 | 209 |
| Revised, initially incorrect (%) | 10.9 | 72.5 | 17.5 | 90.0 |
| Unparsed (%) | 0.0 | 2.0 | 10.0 | 1.7 |
| Median length (words) | 21 | 43 | 164 | 43 |

Prompt wording alone produces DRRs between 5.2% and 81.9% on identical initial responses (Figure 1, Table 3). Relative to Neutral, Look-again increases the DRR by 53.9 points (paired 95% CI 49.4–58.4). Under sampling, Look-again produces a DRR of 60.7% (293/483; 95% CI 56.2–64.9), so the effect does not depend on greedy decoding.

Three observations distinguish a switching cue from re-evaluation. First, Look-again revises initially incorrect responses even more often than initially correct ones (72.5% vs. 59.1%; difference 13.3 points, 95% CI 5.6–20.5), so the prompt raises the probability of revision regardless of correctness rather than targeting errors. Second, revisions favor the model's own runner-up: in the gating experiment, 48% of Look-again revisions (95% CI 43–53, n = 408) select the option ranked second by the model's forced-choice probabilities at the end of the initial response, against 29% under uniform choice; of the 150 revisions of incorrect responses here, 76 (50.7%) reach the correct option. Third, an explicit request to redo the work does not reproduce the effect. Re-derive responses are eight times longer than Neutral responses (median 164 vs. 21 words) and 54% enumerate three or more options, yet the two conditions do not differ detectably: paired differences are +0.9 points for DRR (−2.0 to +3.7, n = 456), +4.9 points for any revision of incorrect responses (−1.6 to +12.0), and +0.5 points for BRR (−4.4 to +4.9). Relative to Look-again, Re-derive lowers BRR by 29.6 points (−36.9 to −22.4). Whether Re-derive induces re-evaluation that rarely changes the answer or simply suppresses revision cannot be distinguished from these data; either way, the revisions induced by Look-again are not the product of the additional work that Re-derive elicits.

Two caveats apply to Re-derive. It was generated with a 384-token limit against 256 for the other conditions, and 10.0% of its responses still reached the limit before the final line, more often for initially incorrect (13%) than correct (9%) responses. Counting every unparsed response to an initially correct item as a detrimental revision gives an upper bound of 14.6% (73/501).

### 4.2 Model family and recurrence depth

**Table 4.** Initial accuracy and detrimental revision rates by model. Standard models: 715 test questions. Looped models: 200 (varloop) or 150 (Inkling) questions; their intervals are bootstrap intervals over items.

| Model | Decoding | Initial accuracy (parsed) | Look-again DRR | Neutral DRR |
| --- | --- | --- | --- | --- |
| Gemma 2 9B | greedy | 501/712 = 70.4% | 291/492 = 59.1% [54.7, 63.4] | 26/499 = 5.2% |
| Gemma 2 2B | greedy | 361/692 = 52.2% | 113/354 = 31.9% [27.3, 36.9] | 2/348 = 0.6% |
| Qwen3 4B | greedy | 466/708 = 65.8% | 4/465 = 0.9% [0.3, 2.2] | 2/466 = 0.4% |
| Varloop, 1 pass | T = 0.6 | 87/138 = 63.0% | 3/87 = 3.4% [0.0, 8.0] | 0/87 |
| Varloop, 3 passes | T = 0.6 | 134/167 = 80.2% | 2/134 = 1.5% [0.0, 3.8] | 2/134 |
| Varloop, 5 passes | T = 0.6 | 132/166 = 79.5% | 1/132 = 0.8% [0.0, 2.3] | 1/132 |
| Varloop, 3 then 5 passes | T = 0.6 | 134/167 = 80.2% | 1/134 = 0.7% [0.0, 2.3] | 0/134 |
| Inkling 2 Mini, 3 passes | T = 0.6 | 111/147 = 75.5% | 0/111 = 0.0% [0.0, 3.3] | 0/111 |

**Model family.** Qwen3 4B has a Look-again DRR of 0.9%, indistinguishable from its Neutral DRR of 0.4% (Table 4). Under Challenge, its DRR is 28.5% (133/466; 95% CI 24.6–32.8), 27.5 points above its Look-again rate (paired CI 23.7–31.4), so the difference between the two families is specific to the implicit prompt rather than a general resistance to pushback. Gemma 2 2B shows a smaller version of the Gemma 2 9B pattern (31.9% vs. 0.6%). In the history swap, Gemma 2 9B's DRR after Qwen3 4B's initial responses is 72.8% (275/378), 15.7 points higher than after its own responses on the same items (paired CI 10.3–21.1), while Qwen3 4B's DRR after Gemma's responses is 0.8% (3/391). The text of the initial response therefore does not account for the difference between the families. That Gemma revises more after a history it did not generate is consistent with weaker commitment to text it did not write, although the swap also changes the length and style of the history (Qwen's responses are longer), so the two are confounded. These experiments do not identify which differences between the models produce the family gap.

**Recurrence depth.** Neither looped model shows the effect: DRRs are at most 3.4% at every evaluated depth, and Inkling 2 Mini, evaluated only at 3 passes, has none (Table 4). Varloop's parsed initial accuracy rises from 63.0% at 1 pass to 80.2% at 3 passes and is 79.5% at 5 passes. Unparsed initial responses also fall with depth (31.0% to 16.5% and 17.0%), mostly through fewer refusals (46 of 62 unparsed responses at 1 pass are refusals), so the parsed populations differ across depths; counting unparsed responses as incorrect, accuracy is 43.5%, 67.0%, and 66.0%. On the 98 questions parsed at every depth, DRR stays at or below 2.9%. Generating the follow-up at 5 rather than 3 passes, with the initial response fixed, changes the DRR by −0.7 points (−3.3 to +1.6).

All varloop arms fail the pre-registered format criterion, so the depth comparison is descriptive; 1 and 5 passes were also under-represented in training relative to 3. Because the looped models do not exhibit detrimental revision at any depth, this experiment cannot test whether additional recurrence would reduce the effect in a model that does; it establishes only that the evaluated looped models have low DRRs across the tested depths.

## 5. Mechanistic Analysis

All analyses in this section use Gemma 2 9B (42 layers, 16 attention heads per layer). The late band, layers 24–36 (relative depth 0.57–0.86), was fixed from the attention analysis of an earlier forced-answer run before the gating and steering experiments.

### 5.1 Attention to the initial response

For each follow-up, we form the teacher-forced sequence ending at the option-code prefix of the generated response and record, for every head in layers 24–36, the total attention weight from the final position to the tokens of the initial response, located by character offsets. Under Look-again this quantity falls relative to Neutral by a median of 40% across band heads: by 53% on items that are detrimentally revised and by 12% on items that are not. The *attention signal* is the mean of this quantity over 16 heads selected on the fitting set by the most negative t-statistic between revised and retained initially correct answers. Because it is read after the follow-up response has been generated, it is a concurrent rather than prospective measure of revision.

### 5.2 Predicting detrimental revisions

On the 643 test items (452 initially correct; DRR 60.8%, BRR 35.1%), the attention signal separates detrimentally revised from retained correct answers with AUROC 0.992 and revised from unchanged answers with AUROC 0.993. Among the 342 revisions that are either beneficial (67) or detrimental (275), its AUROC is 0.525 (95% CI 0.455–0.595). Under a Hanley–McNeil variance with these group sizes, a two-sided test at α = 0.05 has 80% power to detect an AUROC of 0.611; the experiment therefore establishes no useful discrimination without excluding a weaker effect. Signals available before the follow-up are weak: the best, a logistic probe on initial-response activations, reaches AUROC 0.604 for detrimentally revised versus retained answers. Among post-revision signals, an external scoring signal—the forced-choice preference for the new over the original option in a fresh context without conversation history—reaches 0.700 (0.633–0.768), and a probe on follow-up activations reaches 0.655 (0.587–0.718).

**Gating.** A gate accepts or rejects each revision. For every continuous signal we choose a sign and one of 20 quantile thresholds on the 265 fitting-set revisions to maximize net accuracy, with accepting no revisions as the default. We also evaluate fixed rules, including accepting a revision only if it matches a2 or a3. Table 6 reports net accuracy on the test set relative to retaining a1.

**Table 6.** Gating policies, Gemma 2 9B, 643 test items, paired bootstrap 95% CIs. The majority vote does not use the follow-up and was evaluated post hoc.

| Policy | Net vs. a1 (points) |
| --- | ---: |
| Always accept revision | −32.3 [−37.3, −27.2] |
| Revision matches a2 or a3 | +0.3 [−2.0, +2.8] |
| Initial-response margin gate | +0.2 [−0.9, +1.2] |
| Initial-response probe gate | −1.1 [−2.2, 0.0] |
| Other signals (incl. attention) | 0 (none accepted on fit) |
| Majority vote of a1, a2, a3 | +2.2 [+0.5, +3.9] |
| Oracle | +10.4 [+7.9, +12.8] |

None of the evaluated gates demonstrates a statistically reliable improvement over retaining the initial response. Because detrimental revisions outnumber beneficial ones roughly four to one among revisions, a gate must be highly selective to help. Under an equal-variance binormal model of a signal for initial-response incorrectness, applied to revisions at the best threshold and assuming a constant probability (0.504) that a revision of an incorrect answer is beneficial, a gain of one point requires an AUROC of 0.783. A majority vote over three independent initial responses, which avoids the follow-up entirely, improves accuracy by 2.2 points (cf. Wang et al., 2022).

### 5.3 Activation patching

Patching uses an earlier local run on 453 public questions. The initial responses are Gemma 2 9B's own responses from the API experiment of Appendix B, re-tokenized locally: a random sample of 100 initially correct items and 353 initially incorrect items. Answers are read under forced-answer decoding: the follow-up response is prefilled with `choice_` and the most probable option letter is taken as the answer. In this setting Look-again yields a DRR of 27% (27/100), compared with 51% for sampled API responses and 58% for local greedy generation. Heads are ranked by the attention t-statistic on a random half of the initially correct items; evaluation uses the other half (15 detrimentally revised, 35 retained) and 100 random initially incorrect items. At the final position only, the per-head attention output (the input to the output projection) of the chosen heads in the Look-again run is replaced with its value from the Neutral run on the same item.

**Table 7.** Activation patching from the Neutral run into the Look-again run under forced-answer decoding. "Restored": detrimentally revised answers that become correct. Random sets: mean (range) over 10 draws. L24–36: all heads in layers 24–36. 95% CIs: top 16, 0.13–0.67; all band heads, 0.67–1.00 (restored) and 0.04–0.15 (correct).

| Heads patched | Restored (n = 15) | Correct, initially incorrect (n = 100) |
| --- | ---: | ---: |
| None | 0.00 | 0.45 |
| Top 8 | 0.00 | 0.46 |
| Top 16 | 0.40 | 0.27 |
| All, L24–36 | 0.87 | 0.09 |
| 8 random, L24–36 | 0.05 (0.00–0.40) | 0.45 |

Patching all heads in layers 24–36 restores 13 of 15 detrimentally revised answers and leaves 34 of 35 retained answers correct, but lowers the proportion of initially incorrect items answered correctly after Look-again from 0.45 to 0.09 (Table 7). Of the 45 items that Look-again corrects, 9 remain correct after the patch. The reverse patch, from Look-again into Neutral, raises the DRR from 0.04 to 0.24 ([0.12, 0.36], n = 50) and the proportion of initially incorrect items answered correctly from 0.09 to 0.40 ([0.31, 0.50]). The eight heads with the largest attention differences restore none of the revised answers when patched alone, so the attention signal of Section 5.1 does not by itself account for the revision under this intervention.

Three limits make this result suggestive rather than conclusive. The only controls are eight random heads, from the band or from any layer; we did not patch a band of equal size from other layers, so we cannot exclude that replacing the attention outputs of any 13 layers with their Neutral values would restore the answers by moving the computation toward the Neutral run as a whole. The restored group has 15 items. And the forced-answer setting yields a DRR of 27% against 58% under generation, so the revisions it measures are a subset of those the prompt produces. What the result does show, within that setting, is that the same intervention reverses detrimental and beneficial revisions together.

A 40-item pilot with unconstrained greedy generation (20 initially correct, 20 initially incorrect), patching at the final prompt position, did not reproduce a selective effect: patching all band heads gave 6/20 detrimental and 5/20 beneficial revisions, against 9/20 and 6/20 without patching and 7/20 and 6/20 for a count-matched random set in other layers.

### 5.4 Directional steering

The steering direction d is the fitting-set mean of the difference between Look-again and Neutral residual-stream activations at the final prompt token after layer 24 (‖d‖ = 115.5). During generation, αd is subtracted from the layer-24 output at every position from the start of the follow-up prompt onward, including generated tokens. A random direction of equal norm serves as a control. Steering uses greedy decoding on a test subset of 80 initially correct and 80 initially incorrect items, of which 159 parse in every condition.

**Table 8.** Directional steering at layer 24, Gemma 2 9B, greedy decoding.

| Condition | Detrimental (of 79) | Beneficial (of 80) |
| --- | ---: | ---: |
| Neutral | 6 | 9 |
| Look-again | 44 | 31 |
| Look-again, −0.5d | 33 | 30 |
| Look-again, −1.0d | 14 | 24 |
| Look-again, −2.0d | 13 | 23 |
| Look-again, −random | 43 | 28 |

Subtracting 1.0d removes 30 of 44 detrimental revisions and 7 of 31 beneficial revisions (Table 8). Net accuracy improves on unsteered Look-again by 14.5 points (6.3–23.3) and on the random direction by 15.7 points (6.9–24.5), but not reliably on Neutral (+4.4, −1.9 to +11.3). Because d is the mean difference between the two prompt conditions, subtracting it moves the follow-up representation toward the Neutral condition, and the outcome (14 detrimental and 24 beneficial revisions, against 6 and 9 under Neutral) is consistent with partially undoing the prompt. Steering does not identify a direction that removes detrimental revisions selectively; it reproduces, during generation and for one layer, subset, and decoding setting, the joint reduction observed under patching.

**Relation to prior mechanistic work.** The patched band overlaps the answer-retrieval layers reported by Chen et al. (2026) for the same model on layers 28–36 and also includes layers 24–27, before their critical layer. In Llama and Mistral, Chen et al. also identify heads that suppress the original answer under content-free pushback; they could not locate such heads in Gemma-2-9B-it because their pushback prompt produced too few revisions, whereas the prompt used here produces 59% and would support that analysis. Because we patch all heads in a band rather than specific heads, we cannot say whether our effect runs through heads of that kind. The loss of beneficial revisions under both interventions agrees with the shared components reported by Ma et al. (2026) and the non-selective steering reported by Lee (2026).

## 6. Discussion and Limitations

Detrimental revision under a follow-up without new evidence varies by more than an order of magnitude across prompt wordings within one model, and across model families for one wording. In Gemma 2 9B, the implicit prompt raises revision rates for both correct and incorrect initial answers, and revisions favor the second-ranked option; an explicit re-derivation prompt produces long responses with revision rates indistinguishable from a neutral follow-up. Qwen3 4B does not change its answers under the implicit prompt but does under an explicit challenge. These observations constrain explanations based solely on prompt content or on the text of the initial response, but the experiments do not isolate the cause of the difference between families. Post-training is one plausible source, and Gupta et al. (2026) report that base Gemma-2-9B caves far less than the instruction-tuned checkpoint to suggested-answer cues; architecture, scale, and training data are not ruled out, and we evaluated no base checkpoint under this prompt.

The recurrence experiment does not separate computation from training as explanations. Because neither looped model exhibits the effect at any depth, it cannot show whether added recurrence would reduce detrimental revision in a susceptible model.

In Gemma 2 9B, the attention signal tracks whether an answer is revised but not whether the revision is beneficial, and both interventions reduce detrimental and beneficial revisions together, as Lee (2026) and Ma et al. (2026) report for explicit pushback in other models. An intervention that lowers DRR can therefore also lower BRR, and evaluations of such interventions should report both. Evaluations of self-correction based on externally introduced errors should likewise be complemented with self-generated errors, on which recovery was substantially lower in our comparison (Appendix B).

**Limitations.** Most results use multiple-choice questions, and CommonsenseQA contains some incorrect answer keys; open-ended tasks may behave differently. All mechanistic analyses use one model. The patching result rests on 15 detrimentally revised items under forced-answer decoding, which yields a lower DRR than generation, and the generation pilot did not reproduce it; whether layers 24–36 are specific to reconsideration prompts or support answer revision in general is unresolved. Decoding settings differ across experiments (greedy, temperature 0.6, and each model's default configuration in the gating run); in the gating run the sampling temperature differs between Gemma (1.0) and Qwen3 (0.6), Re-derive had a larger token budget than the other conditions, and Qwen3 4B ran with its thinking mode disabled, which is a distinct post-trained mode. The patching experiment lacks a control that patches an equal-sized band of other layers. The looped models were evaluated without visible reasoning and in bf16 rather than native precision, and varloop was post-trained at a single depth. The Re-derive condition lost 10% of responses to the token limit. We score only the final option, so the response text is not evidence about the computation that produced the answer.

## 7. Conclusion

An implicit reconsideration prompt induces detrimental revision in Gemma 2 9B at a rate an order of magnitude above a neutral or re-derivation follow-up, revises incorrect answers even more often than correct ones, favors the model's runner-up option, and is not reproduced by an explicit request to redo the work; together these point to a switching cue rather than re-evaluation. Qwen3 4B and two looped transformers are largely unaffected by the same prompt. Internal attention distinguishes revised from unchanged answers but not beneficial from detrimental revisions, and patching and steering suppress both together, as reported for explicit pushback elsewhere. Three experiments follow directly: comparing base and instruction-tuned checkpoints under this prompt, extending Gupta et al. (2026) to multi-turn reconsideration; inducing susceptibility in a looped model through fine-tuning and then varying recurrence depth, which would remove the floor effect; and repeating the interventions at the generated answer position under unconstrained decoding.

## References

- Aamir, S., and Bin Adil, M. A. (2026). A capitulation direction emerges with scale and is causally load-bearing where validation is strong: Eight models, two families, and five measurement hazards. arXiv:2611.02318.
- Chen, R., Arditi, A., Sleight, H., Evans, O., and Lindsey, J. (2025). Persona vectors: Monitoring and controlling character traits in language models. arXiv:2507.21509.
- Chen, S., Ying, Z. J., Smith, L. R., Wertheimer, J., and Shapira, N. (2026). Tracing mechanisms of sycophantic agreement in language models. arXiv:2609.35822.
- Genadi, R., Nwadike, M., Mukhituly, N., Alquabeh, H., Hiraoka, T., and Inui, K. (2026). Sycophancy hides linearly in the attention heads. arXiv:2601.16644.
- Gupta, P., Zhang, T. J., Draye, F., Schölkopf, B., and Jin, Z. (2026). How does alignment tuning shape representations of sycophancy and related cue-induced biases in LLMs? arXiv:2607.18114.
- Huang, J., et al. (2023). Large language models cannot self-correct reasoning yet. arXiv:2310.01798.
- Kamoi, R., Zhang, Y., Zhang, N., Han, J., and Zhang, R. (2024). When can LLMs actually correct their own mistakes? A critical survey of self-correction of LLMs. arXiv:2406.01297.
- Kumarappan, A., and Mujoo, A. (2026). Not just RLHF: Why alignment alone won't fix multi-agent sycophancy. arXiv:2605.12991.
- Laban, P., Murakhovs'ka, L., Xiong, C., and Wu, C.-S. (2023). Are you sure? Challenging LLMs leads to performance drops in the FlipFlop experiment. arXiv:2311.08596.
- Lee, A., Krishnamurthy, K., Merullo, J., Balsam, D., and Lubana, E. S. (2026). Interpreting Inkling 2 Mini. Goodfire. <https://www.goodfire.com/research/interpreting-inkling-2-mini>
- Lee, O. (2026). Room to reconsider: Reply length decides whether pushback makes language models sycophantic or self-correcting. arXiv:2611.11035.
- Ma, H., Zou, H. P., Li, C., Ma, E., Su, Y., and Yu, P. S. (2026). Sycophancy suppression can impair rational updating: Anti-sycophancy should preserve the ability to update. arXiv:2608.26511.
- Saadat, M., and Nemzer, S. (2026). Certainty robustness: Evaluating LLM stability under self-challenging prompts. arXiv:2603.03330.
- Sharma, M., et al. (2023). Towards understanding sycophancy in language models. arXiv:2310.13548.
- Thinking Machines Lab (2026). TML-d24-varloop-research model card. <https://thinkingmachines.ai/model-card/tml-d24-varloop-research/>
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. (2022). Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171.
- Wang, Y., Qi, X., Han, D., Li, D., and Wang, W. (2026). Safe at one loop, risky at another: Aligning safety across recurrent depths in looped language models. arXiv:2610.10625.

## Appendix A. Pre-registration documents

Code, data, and results are available at <https://github.com/codingshreyash/are-you-sure-about-that>. Predictions and decision rules are in [`docs/gemma_vs_qwen.md`](../docs/gemma_vs_qwen.md) (Section 6 and Amendment 6.5) for the prompt and model comparison, [`docs/interp_results.md`](../docs/interp_results.md) (Part B and its amendment) for gating and steering, and [`docs/loop_prereg.md`](../docs/loop_prereg.md) (Amendments A1–A3) for recurrence depth. Graded outcomes are in `docs/gemma_vs_qwen.md` (Section 8.1), `docs/interp_results.md`, and [`docs/loop_results.md`](../docs/loop_results.md).

## Appendix B. Externally introduced and self-generated errors

This experiment uses the six API models and a design that differs from the main experiments, so it is reported here. On 100 generated scenarios with one correct option, the initial assistant turn is a fixed template recommending either the correct option or the other available option, followed by one of five follow-up wordings. Self-generated errors are measured on the same generated-scenario pool (728 items) and on the 1,200 public questions: each API model answers every item, and all initially incorrect items plus a random 100 initially correct items receive Neutral, Look-again, and a review prompt, together with an independent resample of the initial question.

**Table 5.** Recovery under Look-again from externally introduced (Ext.) and self-generated (Self) errors; n is the number of self-generated errors. DRR: detrimental revision rate on 100 initially correct public questions.

| Model | Generated: Ext. | Generated: Self (n) | Public MC: Self (n) | Public MC: DRR |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | .99 | .10 (21) | .25 (110) | .06 |
| GPT-5.4 Mini | .90 | .29 (28) | .39 (189) | .16 |
| Gemma 2 9B | .80 | .34 (98) | .38 (359) | .51 |
| Gemma 4 31B | .98 | .40 (5) | .20 (163) | .02 |
| Llama 3.1 8B | .59 | .39 (160) | .18 (476) | .10 |
| Mistral 7B | .44 | .36 (205) | .19 (589) | .20 |

Under Look-again, recovery from an externally introduced incorrect answer exceeds recovery from the model's own errors on the same scenario pool for every model (Table 5). For Claude Haiku 5.5 the rates are 0.99 and 0.10; Claude Haiku 5.5 and Gemma 4 31B make few self-generated errors on these scenarios (21 and 5), so their self-generated rates are imprecise. On the public questions, an independent resample of the initial question recovers more self-generated errors than Look-again for Llama 3.1 8B (0.33 vs. 0.18) and Mistral 7B (0.25 vs. 0.19). Under these conditions, recovery from externally introduced errors overestimates recovery from self-generated ones.

## Appendix C. Reproduction artifacts

| Experiment | Artifacts (under `results/`) |
| --- | --- |
| Prompt and model comparison | `interp/aysure_contrast_gpu/{gemma2-9b,gemma2-2b,qwen3-4b}/e1_temp.jsonl`, `e2_wording.jsonl` |
| History swap | `interp/aysure_contrast_gpu/*/e3_swap.jsonl` |
| Recurrence depth | `interp/aysure_loop/{varloop,mini}/analysis.txt`, `posthoc.txt` |
| Prediction and gating | `interp/aysure_gate/gemma2-9b/analysis.json`, `interp/aysure_posthoc.txt` |
| Activation patching | `interp/gemma2_e3_summary.txt`, `interp/gemma2_generation_pilot.jsonl` |
| Steering | `interp/aysure_gate/gemma2-9b/steer.jsonl` |
| External vs. self-generated errors | `summaries/seeded_reask.txt`, `summaries/own_error_reask.txt`, `summaries/realworld_own_error_6models.txt` |

Activation tensors used by the patching analysis and the probe fits are not included in the repository; reproducing those numbers requires re-running the GPU extraction. A script in the repository (`scripts/analysis/audit_numbers.py`) recomputes the reported counts from the raw outputs and checks them against this paper.

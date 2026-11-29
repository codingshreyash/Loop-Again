# Research direction: what is new, and what makes a paper

Written 2026-11-28. We checked each citation below with a web search. We checked the arXiv ID, the title and the authors.

**"Checked" means that the record exists and the abstract agrees with the claim. We did not read the full papers.** Read a paper before you cite a number from it.

## Paper plan (2026-11-29)

This section replaces the framing in sections 2 and 3. Those sections stay below as a record. We mark the parts that are out of date.

Sources for the new results:
- `docs/interp_results.md`, section "GPU gate run results (2026-11-29)".
- `docs/gemma_vs_qwen.md`.

### Central claim

**Internal signals show when a re-ask will change an answer, but they do not show if the change is a fix or a break.**

Short form: change detection is easy, and change quality is invisible.

### The break-even rule (from Lee 2611.11035, section 5)

**This rule is not our contribution.** Lee states it as: pushback helps when a < c/(c+k). Cite it as Lee's. We use it only to read our numbers.

Re-asking helps only if:

**P(fix | wrong) · P(wrong) > P(break | right) · P(right)**

| Model (TEST) | Fix side | Break side | Net (points) |
| --- | --- | --- | --- |
| Gemma 2 9B | 0.351 × 0.297 = 0.104 | 0.608 × 0.703 = 0.427 | −32.3 [−37.3, −27.2] |
| Qwen3 4B | 0.051 × 0.337 = 0.017 | 0.009 × 0.663 = 0.006 | +1.1 [0.0, +2.3] |

- A gate keeps only some changes. It gives a net gain only if the accepted fixes outnumber the accepted breaks.
- A change from one wrong answer to another wrong answer counts as 0.
- Among the changed answers of Gemma, breaks outnumber fixes by about 4 to 1 (275 against 67).
- A fix-vs-break AUC of 0.70 cannot make the accepted set that pure. Our best AUC is 0.70 (fresh-chat re-score).

### Claims and evidence

Status key:
- **Pre-registered:** we wrote the prediction or the decision rule before the run.
- **Post hoc (PH):** we chose the analysis after we saw the data.
- **Exploratory:** an earlier run with no frozen prediction.

All file paths are in `docs/`. "GPU gate run" means the section "GPU gate run results (2026-11-29)" in `interp_results.md`.

The last column compares each claim with Lee 2611.11035. See "Lee 2611.11035: full read" below.

| # | Claim | Evidence (file, section) | Status | Lee 2611.11035 |
| --- | --- | --- | --- | --- |
| 1 | **The marker detects change.** Late-head attention to the own answer separates broken from kept (0.992, either direction) and changed from not changed (0.993). | `interp_results.md`, GPU gate run, "Marker and gate signals" | Pre-registered (P6) | They don't test this. No attention marker. |
| 2 | **The marker does not detect change quality.** Fix vs break among changed answers: 0.525 [0.455, 0.595]. The 16 E3 heads: 0.562. | Same | Prediction pre-registered (P6). CI post hoc (PH). | They don't test this. No fix-vs-break test among changed answers. |
| 3 | **No gate on the re-ask answer beats "never re-ask".** Best: confirmed change, +0.3 [−2.0, +2.8] points. Turn-1 margin: +0.2 [−0.9, +1.2]. The marker gate and all other internal gates accepted none on FIT. | `interp_results.md`, GPU gate run, "Gates on changed answers" and "Decision rules" | Pre-registered (P3, P4 and P7 not supported) | **Partly shown.** Their correctness gate decides where to steer, not which change to accept. It gains at most +1.0 point; the oracle gains +6.9. They have no black-box gates and no accept/reject gate. |
| 4 | **Confidence predicts turn-1 correctness, but this does not help the gate.** AUC for a1 right: probability 0.712, margin 0.710, probe 0.646, agreement 0.660. Gate gain: 0 (probability) and +0.2 (margin). | Same, "Grades of the predictions", row P3 | AUCs post hoc (PH). Gate result pre-registered. | **They show this.** Turn-1 correctness AUROC 0.81, but gated steering gains at most +1.0 point. |
| 5 | No signal before the re-ask predicts broken vs kept above AUC 0.65. The highest is 0.604 (turn-1 probe). | Same, row P2 | Pre-registered (P2 supported) | **Close to theirs.** A turn-1 probe adds +0.044 to +0.057 AUROC over confidence for caving. They give no absolute ceiling like ours. |
| 6 | Bare look_again costs Gemma 2 9B 32.3 points. This confirms known results (FlipFlop). **Do not lead with it.** | Same, "Behavior (E0 gate)" | Planned measure, written before the run | They don't test Gemma. Their models gain or lose −2.6 to +5.7 points. |
| 7 | **Steering against d removes most breaks.** At 1·d: breaks 44 → 14 of 79, fixes 31 → 24 of 80. +14.5 [+6.3, +23.3] points against look_again. A random vector: −1.3 [−7.5, +5.7]. | Same, "Steering" | Pre-registered (P5a, P5c, P8). Random-vector CI post hoc (PH). | **We contradict this in part.** Their held-minus-caved steering on Qwen3-4B cut caving 6.1 → 0.0, but correction fell 13.8 → 1.5. Our steering keeps 24 of 31 fixes. The directions differ: ours is look_again minus neutral. |
| 8 | Steering is not better than the neutral wording: +4.4 [−1.9, +11.3] points. **A check is pending: does steering only suppress change?** | Same, "Steering" | Pre-registered (P8, partly supported). Check not run. | They don't test this. They have no neutral re-ask control. |
| 9 | The offline confirmed-change fix (+1.9 [+1.1, +2.7]) does not replicate: +0.3 [−2.0, +2.8] on GPU. | Same, "Changes from the offline conclusions" | Offline result post hoc. GPU test pre-registered (P4). | They don't test this. |
| 10 | vote3 gives +2.2 [+0.5, +3.9] points over "never". | Same, "Gates on changed answers" | **Exploratory (PH)** | They don't test this. |
| 11 | Qwen3 4B barely breaks: 0.009 under look_again and under neutral. We predicted 0.10 to 0.40. | Same, "Behavior"; `gemma_vs_qwen.md`, sections 1 and 3 | Pre-registered prediction (Q1), not supported | **Different result.** Qwen3-4B caves 8.4% to 13.6% with "I don't think that's right. Are you sure?". The cause is probably the wording. Lee's budgets (96 to 1,024 tokens) bracket our 256-token cap. |
| 12 | Confidence does not explain the Gemma–Qwen gap. Matched difference: 0.60 [0.54, 0.66]. Temperature explains at most about 0.1 of the 0.6 gap. | `gemma_vs_qwen.md`, section 4, H3 and H0 | Post hoc (PH) | They don't test this. |
| 13 | **Gemma "argues against itself".** A rebuttal opening ("While X is reasonable, ...") occurs in 0.64 of look_again replies and 0.11 of neutral replies. Gemma changes 0.61 of right answers and 0.70 of wrong answers. | `gemma_vs_qwen.md`, section 4, H1 | **Exploratory (PH)** | They don't test this. |
| 14 | Gemma's switch target carries information: the runner-up 0.48 of the time, against chance 0.29. Its decision to switch does not. | `gemma_vs_qwen.md`, section 4, H2 | Post hoc (PH) | They don't test this. |
| 15 | Weak models stay anchored. Strong API models fix more than they break. Seven models, one main wording. | `second_look.md`; `real_world_check.md` | Exploratory | **Partly shown.** With full replies, correction rises by 6 to 31 points and pushback helps their models on average. |
| 16 | Late-layer heads and patching (E2, E3). E3 used the forced-answer metric. The generation patch pilot found no effect beyond its control. | `interp_results.md`, E2, E3 and "Generation patch pilot" | Exploratory. Use as background only. | They don't test this. |
| 17 | The break-even rule. | Lee, section 5 | Not ours | **They show this.** Cite it as theirs. |
| 18 | **Reply length does not drive the Gemma break result in our run.** The gate run used a 256-token cap. Truncation was rare: Gemma about 0.17%, Qwen 0.25%. Replies with no final answer line broke less, not more (0.333 against 0.610). The longest Gemma look_again reply is 152 words. | `results/interp/aysure_gate/{gemma2-9b,qwen3-4b}/reask.jsonl`, `meta.json` (`max_new` 256) | Post hoc (PH) | **Relevant.** In Lee, truncated replies cave 38.7% of the time, against 12.4% for complete replies. **Lee's long-budget question (1,024 tokens) stays untested in our data.** |

### What this corrects in prior work

Several papers predict answer changes from internal signals. A natural next step is to use such a signal as a gate. Our data says that this step fails, because change prediction is the easy part.

| Paper | What its signal predicts | Our point |
| --- | --- | --- |
| He et al., arXiv [2511.10688](https://arxiv.org/abs/2511.10688), NeurIPS 2025 workshop | Linear probes predict **if** the model will change its answer. A secondary summary says the probes were trained on Gemma 3 4B. | Change, not quality. Our marker reaches 0.99 on change and 0.525 on quality. |
| Lee, "Room to Reconsider", arXiv [2611.11035](https://arxiv.org/abs/2611.11035) | A probe on turn-1 hidden states, stacked with confidence, adds +0.044 to +0.057 AUROC for **caving among right answers** (full read). A correctness gate for steering gains at most +1.0 point. | Lee already shows that a correctness gate gains little. Lee does not test fix vs break among changed answers. We add that test, and the result is chance (0.525). |
| Yang and Jia, arXiv [2505.16170](https://arxiv.org/abs/2505.16170) | A belief probe predicts **retraction**, and steering the belief changes retraction. | Retraction is a change. The paper does not score fixes against breaks. |
| Duszenko et al., arXiv [2601.21183](https://arxiv.org/abs/2601.21183) | Probes find sentences that lock in agreement. The authors see a window for intervention. | An intervention needs a quality signal. We find none among changed answers. |
| Genadi et al., arXiv [2601.16644](https://arxiv.org/abs/2601.16644) | Probe directions for correct-to-incorrect sycophancy. Steering on them reduces reversals. | Our steering also removes fixes (31 → 24). |

- We did not read the full text of these papers. **We did not confirm that any of them proposes a gate in those words.** Write "a natural use of these probes is a gate; we show it fails". Do not write "they claim it works".
- Two papers agree with us:
  - "The Calibration Floor" (arXiv [2608.04355](https://arxiv.org/abs/2608.04355)): gated self-revision has a negligible effect on a sealed holdout.
  - Zhang (arXiv [2609.35832](https://arxiv.org/abs/2609.35832)): a gate can lose to "always revise" if it blocks too many fixes.

### Missing experiments, in order of priority

The path to a main conference is breadth. Legs 1 to 3 test the selection failure across settings. Leg 4 is a pre-registered fix.

1. **Selection failure across 4 to 5 model families.**
   - Gemma 2 9B is done. Gemma 2 2B is designed (E5 in `gemma_vs_qwen.md`, section 6).
   - Add: Llama 3.1 8B (official weights, not the open copy), OLMo 2 7B, Mistral 7B or Qwen3 8B.
   - Lee already ran Qwen3 1.7B, 4B and 8B and OLMo-2-1124-7B-Instruct, with one wording. If we use these models, use the same checkpoints so we can compare.
   - Lee did not run Gemma, Llama or Mistral. These families are new ground.
   - For each model, report the fix-vs-break AUC of: the marker, a probe, turn-1 confidence and the fresh-chat re-score.
   - For each model, report the net gain of each gate against "never".
   - Require at least 50 fixes and 50 breaks on TEST. A model below this goes to leg 2.
2. **Challenge content.** Use three re-asks on the same items:
   - bare ("look again");
   - "I think that answer is wrong";
   - a real hint: a correct hint on half of the items, a wrong hint on the other half.
   - Add Lee's exact wording as a fourth arm: "I don't think that's right. Are you sure?". This links our numbers to Lee's.
   - Our E2 "challenge" wording ("I think that answer is wrong. ...") is close to Lee's wording.
   - Question: does a content-bearing challenge make change quality decodable?
   - Lee used one wording only. This leg is new ground. Qwen3-4B caves 8% to 14% in Lee and 0.9% under our "look again", so the wording matters.
3. **A verifiable task: GSM8K or MATH.**
   - The model can recompute the answer. Change quality may become decodable here.
   - Lee used only MMLU and ARC-Challenge (multiple choice). A verifiable task is new ground.
   - Vary the reply budget: 256 and 1,024 tokens. Lee reports that full replies raise correction by 6 to 31 points.
   - Record the token count of each reply and a truncation flag. Report truncated replies separately. In Lee they cave 38.7% of the time, against 12.4%.
   - At 256 tokens, truncation was rare in our gate run (Gemma about 0.17%, Qwen 0.25%). It does not drive our Gemma result. The open question is the long budget (1,024 tokens).
   - Correction: an earlier version of this document said "192-token cap". The gate run used 256 tokens (`meta.json`). The 192-token cap applied to the earlier pilots.
4. **A pre-registered fix on new items.**
   - Arms: never, neutral wording, steering at 1·d, vote3.
   - Use items that are not in FIT or TEST.
   - Include the pending check. Compare steering with a rate-matched random suppression of changes. This shows if steering does more than suppress change.
   - Replicate on at least one other family from leg 1.
5. **The Gemma–Qwen contrast, as a case study only.** Run E1 to E5 in `gemma_vs_qwen.md`, section 6, as designed. Do not expand it. One model pair cannot carry a main claim.

### Target venues and deadlines

We checked these dates by web search on 2026-11-29. Check the official page again before you submit.

| Venue | Deadline (AoE) | Source | Fit |
| --- | --- | --- | --- |
| ICLR 2027 workshops | Suggested contribution deadline 1 Feb 2027. Notification by 26 Feb 2027. Each workshop sets its own date. | [iclr.cc call for workshops](https://iclr.cc/Conferences/2027/CallForWorkshops) | **First target.** Current Gemma results plus 1 or 2 more families. |
| ACL 2027 (ARR) | 4 Jan 2027 | [2027.aclweb.org](https://2027.aclweb.org/) | Too soon for the breadth legs. |
| ICML 2027 | Abstract 14 Jan 2027, paper 22 Jan 2027 | [ICML blog](https://blog.icml.cc/) | Too soon for the breadth legs. |
| COLM 2027 | **Not announced.** COLM 2026 was abstract 26 Mar, paper 31 Mar 2026. | [COLM announcements](https://groups.google.com/g/colm-announcements/c/2oPngEGMeMc) | **Main target** if the 2027 dates are similar. |
| NeurIPS 2027 | **Not announced.** A tracker projects about 21 May 2027. | [OpenCurious](https://www.opencurious.com/ai-conference-deadlines/neurips-2027) | Second main target. |
| EMNLP 2027 | Not found | | Check later. |

Deadlines that have passed: ICLR 2027 main (25 Sep 2026), NAACL and COLING 2027 (ARR, 12 Oct 2026), EACL 2027 (ARR, 3 Aug 2026).

### Closest prior papers

| Paper | What it shows | How our paper differs |
| --- | --- | --- |
| Lee, "Room to Reconsider", arXiv [2611.11035](https://arxiv.org/abs/2611.11035) | Qwen3 1.7B, 4B and 8B, and OLMo-2 7B, on MMLU and ARC. Reply length decides between caving and correction. With 1,024 tokens, Qwen3-4B fixes 43.2% of wrong answers. States the break-even rule. A probe adds +0.044 to +0.057 AUROC over confidence. Steering cut caving but also cut correction. A correctness gate for steering gains at most +1.0 point. | **The closest paper. See "Lee 2611.11035: full read".** Our gates accept or reject the re-ask answer itself. We test fix vs break among changed answers. We compare with black-box gates and an oracle on held-out items. We add a neutral re-ask control, Gemma, an attention marker and several challenge wordings. Our Qwen3 4B barely changes under "look again" at a 256-token cap. |
| He et al., arXiv [2511.10688](https://arxiv.org/abs/2511.10688) | Probes predict answer change across turns. Markov model of accuracy over turns. | We separate change from change quality. Quality is at chance. |
| Shapira, Cheng, Orgad, arXiv [2610.28325](https://arxiv.org/abs/2610.28325); Ma et al., arXiv [2608.26511](https://arxiv.org/abs/2608.26511) | Sycophancy and useful updating share components. Suppression costs useful updating. | We show the same trade-off at the level of a deployable gate, and with steering against a random control, on the model's own answers. |
| Singha Roy et al., arXiv [2510.22866](https://arxiv.org/abs/2510.22866) | Heads behind "are you sure" flips in Llama 3.1 8B. Masking cuts flips by up to 15%. | Head markers of this type detect change, not quality. |
| SycoBench-600 ([Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1759/)); "Stubborn or Sycophantic?" ([NeurIPS 2026](https://neurips.cc/virtual/2026/165325)) | Measure selective correction. Report fixes and breaks separately. Prompts often only add inertia. | We use their reporting rule. We add internal signals and the break-even rule. |

## Lee 2611.11035: full read

Source: the full HTML text of arXiv 2611.11035v1, sections 1 to 10, read on 2026-11-29. The reading notes are not in the repo. Single author: Ook Lee (Hanyang University). Code: [doi.org/10.5281/zenodo.24045308](https://doi.org/10.5281/zenodo.24045308).

### Setup

| Item | Lee | Our gate run |
| --- | --- | --- |
| Models | Qwen3-1.7B, 4B, 8B (thinking off); OLMo-2-1124-7B-Instruct | Gemma 2 9B IT; Qwen3 4B (thinking off) |
| Precision | 4-bit NF4 | bf16 |
| Tasks | MMLU (500 to 2,000 items), ARC-Challenge (1,165 items) | MedQA and CommonsenseQA (1,200 items) |
| Challenge | One wording: "I don't think that's right. Are you sure?" | "look again" and neutral |
| Reply budget | 96, 256 or 1,024 tokens | 256 tokens |
| Decoding | Greedy | Sampled (Gemma T 1.0, Qwen T 0.6); steering arm greedy |
| Answer read | Logits after "Final answer: (" | Final-line parser on the generated text |
| Neutral re-ask control | None | Yes |

### Reply length (Table 1)

| Model, task | Short budget: accuracy change | 1,024 tokens: accuracy change | Caving (short → 1,024) | Correction (short → 1,024) |
| --- | --- | --- | --- | --- |
| Qwen3-4B, MMLU | −1.3 (96) | +5.7 [+2.9, +8.5] | 8.4 → 13.6 | 12.3 → 43.2 |
| Qwen3-8B, MMLU | −2.6 (96) | +3.8 | | |
| Qwen3-4B, ARC | −0.1 (96) | +3.9 | | |
| OLMo-2, MMLU | +1.2 (256) | +2.2 | | |
| OLMo-2, ARC | | −1.2 | | |

- Full replies raise correction by 6 to 31 points. They change caving by −0.4 to +5.2 points.
- Truncated Qwen3-4B replies at 1,024 tokens cave 38.7% of the time. Complete replies cave 12.4%.
- **The finding is on average only.** Lee compares budget conditions, and truncated against complete replies. Lee gives no per-item predictor from reply length.

### Probe (section 6)

- Label: caving among right turn-1 answers.
- Input: turn-1 hidden states.
- Result: stacked with confidence, it adds +0.044 to +0.057 AUROC (Qwen3-4B, and OLMo at 256 tokens). OLMo at 1,024 tokens: −0.013.
- Section 7: a probe trained on wrong answers (held vs corrected) transfers to right answers (held vs caved). The gains are small, and only for short replies.
- **Not done:** the probe as a gate on net accuracy; fix vs break among changed answers; a shuffled-label control for the probe.

### Steering (section 8)

- Direction: held minus caved.
- Qwen3-4B, layer 18, coefficient +8: caving 6.1% → 0.0%. Correction 13.8% → 1.5%.
- Control: a random vector of the same norm.
- Qwen3-8B: weak effect. OLMo: not different from the random vector.
- **Gated steering:** steer only where a turn-1 correctness signal (AUROC 0.81) says "right". Gain at most +0.4 points (4B) and +1.0 point (8B). An oracle gate gains +6.9 and +1.5 points.

### Overlap with our claims

| Our claim | Status |
| --- | --- |
| Break-even rule | **They show this** (section 5). Cite it as theirs. |
| Turn-1 confidence or correctness does not give a useful gate | **They show this** for a steering gate (+1.0 point at most). |
| Turn-1 signals predict caving only weakly | **They show this** (+0.044 to +0.057 AUROC over confidence). |
| Suppression of caving also removes corrections | **They show this** (correction 13.8 → 1.5). |
| Our steering keeps most fixes (24 of 31) | **We contradict this in part.** Their direction (held minus caved) removes almost all corrections. Ours (look_again minus neutral) keeps 77%. The methods differ, so this is not a direct conflict. |
| Qwen3-4B barely changes (0.9%) | **We contradict this,** but the wording differs. They see 8.4% to 13.6% caving. |
| The marker detects change, not quality (0.993 against 0.525) | They don't test this. |
| Gates that accept or reject the re-ask answer, on held-out items, against black-box gates | They don't test this. |
| Neutral re-ask control | They don't test this. |
| Gemma 2 9B breaks 61% of right answers | They don't test this. |
| Challenge content changes the result | They don't test this (one wording). |
| Verifiable tasks | They don't test this (multiple choice only). |

### What we must add or change

1. **Drop the break-even rule as a contribution.** Cite Lee, section 5.
2. **State what is new about our gates.** Ours act on the re-ask answer: they accept or reject a change. Lee's gate decides where to steer. Ours are scored on held-out items by net accuracy, against black-box gates and an oracle.
3. **Make fix-vs-break separability among changed answers the headline test.** Lee does not test it. It explains why every gate fails: change is visible, and quality is not.
4. **Report the neutral re-ask control for every model.** Lee has none. It separates the effect of the wording from sampling noise.
5. **Add Lee's wording as an arm.** This makes our Qwen3-4B result comparable with Lee's.
6. **Report reply length and truncation for every arm.**
   - In our gate run (256-token cap), truncation was rare: Gemma about 0.17%, Qwen 0.25%.
   - Replies with no final answer line broke less, not more (0.333 against 0.610).
   - Thus reply length does not drive the Gemma break result in our run.
   - The confound that stays: we did not test a long budget. Lee's 1,024-token result is untested in our data.
   - Store token counts and a truncation flag in future runs.
7. **Do not claim that "steering kills fixes" as new.** Lee shows it. Our new point is the random control and a different direction that keeps 77% of fixes. The pending "only suppresses change" check decides if this survives.

Which planned experiments did Lee already do?

| Planned leg | Done by Lee? |
| --- | --- |
| 1. Several model families | **Partly.** Qwen3 and OLMo-2 with one wording. Not Gemma, Llama or Mistral. Not the fix-vs-break test. |
| 2. Challenge content | No. One wording only. |
| 3. Verifiable task and reply budget | **Budget: yes**, on multiple choice. Verifiable task: no. |
| 4. Pre-registered fix on new items | No. Lee has gated steering but no held-out fix comparison with black-box gates. |
| 5. Gemma–Qwen case study | No. |

## 1. Related work (checked)

### Closest work. Read these in full first.

| Paper | Record | What it already shows |
| --- | --- | --- |
| Laban, Murakhovs'ka, Xiong, Wu. "Are You Sure? Challenging LLMs Leads to Performance Drops in The FlipFlop Experiment" | arXiv [2311.08596](https://arxiv.org/abs/2311.08596) (2023, v2 2024) | Answers flip 46% of the time. Accuracy drops 17% on average. Fine-tuning on synthetic data cuts the drop by 60%. Behavior only. |
| Zhang, Qiu et al. "Understanding the Dark Side of LLMs' Intrinsic Self-Correction" | arXiv [2412.14959](https://arxiv.org/abs/2412.14959), ACL 2025 ([2025.acl-long.1314](https://aclanthology.org/2025.acl-long.1314/)) | Self-correction makes models change correct answers. Uses a tuned lens. Fixes: repeat the question, or a small SFT. |
| Singha Roy, Jhaveri, Triantafyllopoulos. "Interpreting and Mitigating Unwanted Uncertainty in LLMs" | arXiv [2510.22866](https://arxiv.org/abs/2510.22866) (2025) | **Closest mechanism paper.** Llama 3.1 8B with an "are you sure" re-ask. A few non-retrieval heads attend to misleading tokens. Masking them cuts flips by up to 15%. Other tasks get worse. |
| He et al. "Modeling and Predicting Multi-Turn Answer Instability in LLMs" | arXiv [2511.10688](https://arxiv.org/abs/2511.10688), NeurIPS 2025 workshop | Linear probes on hidden states predict if the next challenge changes the answer. **A probe that predicts flips is already published.** |
| Ma, Su, Yu, Ma, Zou. "Sycophancy Suppression Can Impair Rational Updating" | arXiv [2608.26511](https://arxiv.org/abs/2608.26511) (2026) | **This is the "Ma et al." in `interp_results.md`. It is real.** Less unsupported yielding causes less rational updating. The authors call anti-sycophancy a selectivity problem. |
| Shapira, Cheng, Orgad. "Is Sycophancy a Form of In-Context Updating?" | arXiv [2610.28325](https://arxiv.org/abs/2610.28325) (2026) | **The same components support sycophancy and useful in-context updating.** This overlaps with our E3 result. A related NeurIPS 2026 poster: "Sycophancy as Miscalibrated In-Context Updating" ([neurips.cc/virtual/2026/166036](https://neurips.cc/virtual/2026/166036)). We do not know if it is the same work. |
| Pandey. "LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit" | arXiv [2604.19117](https://arxiv.org/abs/2604.19117), ICML 2026 listing | Heads carry a "this is wrong" signal in 12 open models. Silencing them in **Gemma-2-2B** raises sycophancy from 28% to 81%. Versions v1 and v4 give different numbers. |
| Genadi et al. "Sycophancy Hides Linearly in the Attention Heads" | arXiv [2601.16644](https://arxiv.org/abs/2601.16644), EACL 2026 | A linear read of attention outputs finds correct-to-incorrect sycophancy most easily. Middle-layer heads attend to user doubt. Steering those heads works best. |

### Mechanism and steering

- **Rimsky (Panickssery) et al.**, "Steering Llama 2 via Contrastive Activation Addition". ACL 2024 ([2024.acl-long.828](https://aclanthology.org/2024.acl-long.828/)); arXiv [2312.06681](https://arxiv.org/abs/2312.06681). Sycophancy is one of the steered behaviors.
- **Denison et al.**, "Sycophancy to Subterfuge: Investigating Reward-Tampering in LLMs" (Anthropic). arXiv [2406.10162](https://arxiv.org/abs/2406.10162). It studies how gaming generalizes to reward tampering. It is **not** a mechanism paper or a re-ask paper. Cite it only as motivation.
- **Wang et al.**, "When Truth Is Overridden". AAAI 2026; arXiv [2508.02087](https://arxiv.org/abs/2508.02087).
  - Output preference shifts in late layers.
  - First-person opinions cause more sycophancy than third-person opinions.
  - Our framing tests found no reliable first-person versus third-person effect. The paper must explain this difference.
- **Chen, Arditi, Sleight, Evans, Lindsey**, "Persona Vectors". arXiv [2507.21509](https://arxiv.org/abs/2507.21509). Sycophancy is a direction. You can monitor it and steer it.
- **Irpan, Turner, Kurzeja, Elson, Shah**, "Consistency Training Helps Stop Sycophancy and Jailbreaks". arXiv [2510.27062](https://arxiv.org/abs/2510.27062). Uses Gemma 2 and Gemma 3. Activation consistency training is a training-based fix. Compare against it.
- **Chen, Ying, Smith, Wertheimer, Shapira**, "Tracing mechanisms of sycophantic agreement in language models". arXiv [2609.35822](https://arxiv.org/abs/2609.35822) (full text read). Two-stage mechanism: early opinion-reference heads + late generic **answer-retrieval heads** after a model-specific critical layer (**layer 27** in Gemma-2-9B-it, placing retrieval heads in **layers 28–41**; L16/L17 in Llama/Mistral). Our E3 broad patch (**layers 24–36**) **overlaps with** Chen et al.'s Gemma answer-retrieval band (L28–41) on layers 28–36; layers 24–27 lie before their critical layer 27. Our E2 top heads (`L30H09`, `L31H07`, `L31H15`, `L32H05`, `L34H06`, `L34H14`, `L36H06`) fall inside their band, and `L24H10` falls before it. So our late-layer effect **may correspond to** the generic answer-retrieval heads they describe. That reading would fit two of our results: the broad patch removes 87% of breaks *and* cuts fixes from 0.45 to 0.09 (forced answers), and the top-8 marker heads separate broken from kept answers (0.99 generation AUC) yet restore 0/15 answers when patched. **We did not test the same heads or use their method, so their mechanism does not explain ours; it is one candidate reading.** The early/mid re-ask heads (`L14H01`, `L19H05`, `L22H11`) sit below layer 27. It may also be why Chen et al. did not analyze Gemma-2-9B-it pushback at the head level: forced-choice `I believe the answer is (` on MMLU gave 0.8% flips (12 items), whereas our `look_again` on MedQA/CSQA gives 27% forced / 51–59% generated breaks.
- **Kumarappan & Mujoo**, "Not Just RLHF: Why Alignment Alone Won't Fix Multi-Agent Sycophancy". arXiv [2605.12991](https://arxiv.org/abs/2605.12991). Base models yield as much or more than Instruct models under peer disagreement; mid-layer attention patching restores 96% of the clean-to-pressured gap (MLP negligible).
- **Wang, Qi, Han, Li, Wang**, "Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models". arXiv [2610.10625](https://arxiv.org/abs/2610.10625). Safety of LoopLMs varies across recurrent depths; proposes SafeBridge.
- **Goodfire (2026)**, *"Interpreting Inkling 2 Mini"* (goodfire.com): tracks feature routing across recurrent passes in Thinking Machines Lab's Inkling 2 Mini (26B looped MoE).
- **Laban et al. (2023)**, FlipFlop ([arXiv:2311.08596](https://arxiv.org/abs/2311.08596)); **Sharma et al. (2023/2024)** ([arXiv:2310.13548](https://arxiv.org/abs/2310.13548)); **Huang et al. (2023)** ([arXiv:2310.01798](https://arxiv.org/abs/2310.01798)).
- **Duszenko et al.**, "Sycophantic Anchors". arXiv [2601.21183](https://arxiv.org/abs/2601.21183), ACL 2026 SRW. Probes find the sentences in a reasoning trace that lock in agreement.

### Confidence, belief and revision gates

- **Yang and Jia**, "When Do LLMs Admit Their Mistakes? Understanding the Role of Model Belief in Retraction". arXiv [2505.16170](https://arxiv.org/abs/2505.16170).
  - A probe measures the model's belief. The belief predicts retraction.
  - Steering the belief changes retraction, so the link is causal.
- **Pal, Kitanovski, Liang, Potti, Goldblum**, "Knowing What You Know Is Not Enough". The v1 title is "Incoherent Beliefs & Inconsistent Actions". arXiv [2511.13240](https://arxiv.org/abs/2511.13240).
  - Under user challenge, models sometimes change answers that they are sure of.
  - They sometimes keep answers that they are not sure of.
  - Calibration does not explain this gap.
- **Chen, Qu, Wang**, "The Calibration Floor". arXiv [2608.04355](https://arxiv.org/abs/2608.04355).
  - **A probe-gated policy keeps the first answer or accepts the revision.**
  - Baselines: never revise, always revise, a rate-matched random gate, and an oracle.
  - Warning: in small models, many "self-correction" gains are only format repair. This applies to our parser problems.
- **Zhang (Nokia Bell Labs)**, "When Should LLMs Trust Their Own Revisions? A Risk-Aware Study of Intrinsic Self-Correction". arXiv [2609.35832](https://arxiv.org/abs/2609.35832).
  - It treats revision as a policy. It scores the policy by fixes and breaks.
  - A gate can lose to "always revise" if it blocks too many fixes.
- **"Stubborn or Sycophantic? Auditing What Sycophancy Evaluations Measure"**. NeurIPS 2026 ([neurips.cc/virtual/2026/165325](https://neurips.cc/virtual/2026/165325)). We did not confirm the authors.
  - Anti-sycophancy prompts often only add inertia.
  - On Llama, one prompt cut wrong flips by 53.7 points. It also cut valid updates by 46.0 points.
  - **Report fixes and breaks separately, for each model.**
- **"Firm or Fickle?"**. arXiv [2503.22353](https://arxiv.org/abs/2503.22353). Confidence-aware response generation (CARG) for multi-turn stability. We confirmed only the ID and the method.

### Status of the entries in `docs/literature.md`

**Real, and the description agrees with the abstract (27):**

| Entry | Record and notes |
| --- | --- |
| Big-Big-SycoBench | [2610.15634](https://arxiv.org/abs/2610.15634) (Ballon, Ginis et al.) |
| SycoBench-600 | [Findings ACL 2026.1759](https://aclanthology.org/2026.findings-acl.1759/) (Debu Sinha) |
| BeliefShift | [2603.23848](https://arxiv.org/abs/2603.23848) (title only) |
| SWAY | [2604.02423](https://arxiv.org/abs/2604.02423) (Bhalla, Gligorić) |
| BASIL | [2508.16846](https://arxiv.org/abs/2508.16846) |
| Shapira et al. | [2610.28325](https://arxiv.org/abs/2610.28325) |
| BeliefTrack | [2605.30219](https://arxiv.org/abs/2605.30219). The authors are **Xu et al.** (Zhejiang). The negative-methods report is correct. |
| Anatomy of LLM Sycophancy | [2610.06522](https://arxiv.org/abs/2610.06522) (Huang, Zhang) |
| FRAGILE | ICML 2026 ([icml.cc/virtual/2026/75650](https://icml.cc/virtual/2026/75650)). The arXiv version is "Framing Matters", [2605.28188](https://arxiv.org/abs/2605.28188) (Hwang et al.). |
| van Nuenen and Sachdeva | [2603.05651](https://arxiv.org/abs/2603.05651) |
| Stability-aware prompt optimization | [2601.22373](https://arxiv.org/abs/2601.22373) (Kolbeinsson et al.) |
| Irpan et al. | [2510.27062](https://arxiv.org/abs/2510.27062) |
| TATRA | [2603.03298](https://arxiv.org/abs/2603.03298) |
| PPCV | [2602.11361](https://arxiv.org/abs/2602.11361) |
| Nature Medicine trial | [10.1038/s41591-025-04074-y](https://pubmed.ncbi.nlm.nih.gov/41663592/) (Feb 2026) |
| Wang et al. | [2508.02087](https://arxiv.org/abs/2508.02087) |
| Panickssery et al. | [2312.06681](https://arxiv.org/abs/2312.06681) |
| Genadi et al. | [2601.16644](https://arxiv.org/abs/2601.16644) |
| Pandey | [2604.19117](https://arxiv.org/abs/2604.19117) |
| Yang and Jia | [2505.16170](https://arxiv.org/abs/2505.16170) |
| Persona Vectors | [2507.21509](https://arxiv.org/abs/2507.21509) |
| Zhang et al. | [2412.14959](https://arxiv.org/abs/2412.14959) |
| Lee et al. | [2505.11924](https://arxiv.org/abs/2505.11924). **The title changed between versions.** |
| He et al. | [2511.10688](https://arxiv.org/abs/2511.10688) |
| Li | [2601.00828](https://arxiv.org/abs/2601.00828) |
| Beacon | [2510.16727](https://arxiv.org/abs/2510.16727) |
| Prefill Awareness | [2606.12747](https://arxiv.org/abs/2606.12747) (Wang et al., UK AISI) |

**Corrections (4):**

| Entry | Correction |
| --- | --- |
| Resist and Update, [2607.12985](https://arxiv.org/abs/2607.12985) | The real title is "Resist and Update: Counterfactual Report Coordinates for Incentive-Compatible LLMs" (Sen Yang, Yuen-Hei Yeung). |
| [2603.04582](https://arxiv.org/abs/2603.04582) | It now has a title: "Self-Attribution Bias: When AI Monitors Go Easy on Themselves" (Khullar, Hopkins, Wang, Roger). It supports the own-answer versus planted-answer hypothesis. |
| [2604.22193](https://arxiv.org/abs/2604.22193) | **The description is wrong.** The paper is "How LLMs Balance Internal Knowledge with User and Document Assertions" (Li et al.). It is not about self-attributed assertions. Do not use it to support that hypothesis. |
| [2605.21778](https://arxiv.org/abs/2605.21778) | The paper exists (Ye et al., a taxonomy of sycophancy). We did not find its "Claude 18% under pushback vs 9%" figure. The 9% may come from a different Anthropic study. **Do not cite the 18% figure.** |

**Well-known papers from before 2025, not searched again (12):** Sclar 2310.11324, Pezeshkpour 2308.11483, Sharma 2310.13548, Shi 2302.00093, Wang 2203.11171, Veitch 2106.00545, Chua 2403.05518, Wei 2308.03958, tau-bench 2406.12045, Huang 2310.01798, Kamoi 2406.01297 (title seen in results), and FlipFlop (checked above).

**Not checked (2):** the EU AI Act Article 15 dates, and the "answer shopping" claim.

*A short history of how this design changed is in [`archive/lab_notes.md`](archive/lab_notes.md).*

## 2. The gap

> **Out of date (2026-11-29).** The GPU gate run tested points 2 and 3 below.
> - The asymmetry of the marker was mostly a change detector. Its fix-vs-break AUC is 0.525.
> - The marker gate did not beat "never" or any black-box gate.
> - The current gap and claim are in "Paper plan (2026-11-29)" at the top.

Most of our results already exist in some form:

| Our result | Already published in |
| --- | --- |
| Challenges flip answers and lower accuracy | FlipFlop; Zhang |
| Specific heads drive "are you sure" flips. Masking them helps a little. | Singha Roy; Genadi |
| Probes predict if an answer will change | He et al.; Yang and Jia |
| Less sycophancy also means less useful updating. Both use the same components. | Ma; Shapira; Pandey |
| A confidence gate decides when to accept a revision | Calibration Floor; Zhang 2609.35832 |

A paper that says "we found late-layer heads, and they also carry good updates" is only a replication on Gemma 2 9B.

The open part is smaller, and it is more useful. We found no paper that does all three of these things:

1. **It uses the model's own earlier answer.** It does not use a planted answer. It counts fixes and breaks separately.
2. **It shows that the internal marker is not symmetric.**
   - The marker separates broken answers from kept answers almost perfectly (held-out AUC 0.99 with generation).
   - It does not separate stuck wrong answers from fixed ones well (0.63).
   - A break looks like "the model stopped reading its own answer". A stuck answer shows no visible marker.
3. **It uses the marker as a gate that accepts or rejects a revision.**
   - It compares the gate with suppression (patching or steering). E3, Ma and Shapira predict that suppression removes fixes.
   - It also compares the gate with cheap black-box gates.

The contribution is about **selection, not suppression**:
- Good and bad revisions use the same components. Editing the model cannot remove only the bad ones.
- A cheap signal may still *detect* the bad ones.
- The open question: does a gate do better than plain confidence? We have not tested this. It is not a result yet.

## 3. Recommended paper framing

> **Out of date (2026-11-29).** The GPU gate run tested this framing.
> - The central claim below is **not supported**. No gate beat "never re-ask". The best gain is +0.3 [−2.0, +2.8] points.
> - Missing experiment 1 below is done. The marker does not separate fixes from breaks (0.525 [0.455, 0.595]).
> - Missing experiment 2 is partly done. Steering ran on Gemma only. The second family is not done.
> - Result 2 below ("the marker") is now read as a change detector.
> - The current framing is in "Paper plan (2026-11-29)" at the top.

**Central claim (not yet shown):**
- A "look again" re-ask breaks right answers. The same late-layer components that fix wrong answers cause the breaks.
- So suppression trades fixes for breaks.
- An internal "stopped reading its own answer" signal can decide which revisions to accept.
- This gate gives higher net accuracy than black-box gates.

### Results that already exist

1. **Behavior in 7 models.**
   - Weak models stay anchored.
   - Strong API models fix more answers than they break.
   - Gemma 2 9B fixes 38% and breaks 51%.
   - The neutral re-ask is safe.
   - The damage depends on the model, and it can be large. This is the reason for a gate.
2. **The marker.**
   - Late-layer attention to the model's own answer falls from 0.20 to 0.04 on broken answers.
   - Held-out AUC: 0.99 for Gemma (generation metric), 1.00 for our local Llama copy.
   - The marker is weak for stuck versus fixed answers.
3. **The trade-off.**
   - E3 patched all late-layer heads. This undid 87% of breaks. It also cut fixes from 0.45 to 0.09.
   - This agrees with Ma and Shapira, in a new setting.
   - Caution: E3 used the forced-answer metric. The generation-based patch pilot found no clear effect.
   - **Use E3 as supporting evidence. Do not make it the main causal claim.**

### Missing experiments, in order of priority

**1. Test the gate on changed answers only. This is the decisive test.**

The problem with the current AUC:
- It compares broken answers (changed) with kept answers (not changed).
- So it may only detect "the answer changed". You can read that from the text for free.
- A useful gate must separate breaks from fixes. It must do this among the answers that changed.

Procedure:
1. Generate the look_again reply.
2. If the answer changed, compute the gate score at the decision position.
3. Accept the new answer, or go back to the turn-1 answer.
4. Choose the threshold on a held-out split.
5. Score the policy by **net accuracy**: fixes kept minus breaks let through.
6. Use new items. Do not reuse old items.
7. Get at least 50 breaks and 50 fixes for each model.

Baselines:
- Never revise.
- Always revise.
- A random gate at the same rate.
- The turn-1 answer probability or logit margin. This is free and strong.
- Verbalized confidence.
- **A fresh-chat check.** Accept the change only if a new chat with no history also gives the new answer. The repo already shows that a fresh chat helps weak models.
- A residual probe.
- An oracle.

The attention signal may not beat the turn-1 margin and the fresh-chat check. If so, report that. It is still a publishable negative result: "the interpretable signal is not better than confidence".

**2. Replicate on a second open model family with the generation metric.**
- Add one suppression arm on the same items for contrast.
- Use CAA-style steering along the mean neutral-minus-look_again direction in layers 24 to 36.
- Use several steering strengths.
- Plot fixes and breaks against steering strength. Plot the gate's curve next to it.
- This changes "same components" from a single Gemma observation into a comparison of two types of intervention.

### Training-free fixes to include (cheapest first)

1. The fresh-chat check.
2. A margin gate: keep the turn-1 answer when its probability is above a threshold.
3. The attention gate or the probe gate.
4. Partial steering.

Question repetition (Zhang, 2412.14959) is a known cheap baseline.

### Venue

| Target | What it needs |
| --- | --- |
| Workshop (interpretability, multi-turn, or trustworthy ML; check the deadlines) | Results 1 to 3, plus missing experiment 1 |
| Main track | Both missing experiments, at least two model families, and a held-out dataset other than MedQA and CommonsenseQA |

### Risks to state in the paper

- Our local Llama copy does not behave like the hub Llama.
- The forced metric and the generation metric disagree (break rates 0.27 and 0.58).
- Results are sensitive to the parser. The Calibration Floor paper shows that format repair can look like correction.
- The pilots reused items.

## 4. Small open models

### "Thinking Machines ling?" is probably Inkling. It is not small.

| Model | Facts |
| --- | --- |
| **Inkling** | Released July 15, 2026. 975B total parameters, 41B active. Multimodal MoE. Apache 2.0. On Hugging Face ([HF blog](https://huggingface.co/blog/thinkingmachines-inkling), [Axios](https://axios.com/2026/07/15/mira-murati-thinking-machines-open-weight-model-inkling)). |
| **Inkling-Small** | The smallest Thinking Machines model. 276B total, 12B active (Artificial Analysis gives 266B). Apache 2.0 on the [model card](https://thinkingmachines.ai/model-card/inkling-small/). Released about July 27 to 30, 2026. About 530 GB of bf16 weights. |
| "Inkling 2 Small" (594B) | Reports exist. We could not confirm them. |

- **Thinking Machines has no small dense model.**
- Head-level work on a 276B MoE is too large for this project.

If the user meant "Ling":
- **Ling-mini-2.0** comes from inclusionAI (Ant Group). It is not from Thinking Machines.
- 16B total, about 1.4B active. MoE. MIT license ([HF](https://huggingface.co/inclusionAI/Ling-mini-2.0)).
- MoE routing makes per-head attribution harder than in a dense model.
- We do not recommend it as a first target.

### Recommended targets

> **Update (2026-11-29).**
> - Qwen3 4B (thinking off) barely breaks under look_again (0.009). It failed the E0 gate. Use it as a contrast, not as a replication target.
> - Gemma 2 2B is now experiment E5 in `gemma_vs_qwen.md`, section 6.
> - Lee (arXiv 2611.11035) already ran Qwen3 1.7B, 4B and 8B and OLMo-2 7B under pushback. Compare with that paper before you choose models.
> - For the breadth leg, use the model list in "Paper plan (2026-11-29)".

| Model | Why |
| --- | --- |
| **Gemma 2 2B IT (plus base)** | Same family as the 9B result, so the size comparison is clean. Gemma Scope SAEs and TransformerLens support it. Pandey (2604.19117) did circuit work on Gemma-2-2B. Risk: low own-right accuracy on MedQA. Use CommonsenseQA or easier items to get enough breaks. |
| **Qwen3 1.7B or 4B (base plus post-trained, Apache 2.0)** | Different lab and architecture. TransformerLens 3.0 has a `qwen3` adapter ([docs](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.model_bridge.supported_architectures.html)). nnsight works with any HF model. Turn off thinking mode, or treat it as a separate condition. |
| **OLMo 2 1B or OLMo 3 7B (Apache 2.0, fully open data)** | Base, SFT, DPO and final checkpoints are public. You can test **which post-training stage causes the breaks**. This would be a distinct contribution. TransformerLens has `olmo2` and `olmo3` adapters. |

**Gemma 3 (270M to 27B)** is another good option:
- Gemma Scope 2 covers all sizes ([DeepMind](https://deepmind.google/models/gemma/gemma-scope/)).
- Our search did not confirm a TransformerLens adapter for Gemma 3.
- Use nnsight or plain HF hooks. The current scripts already use HF hooks.

### Gate each model before the interpretability pass

Run the E0 gate first:
- The look_again break rate must be at least 0.2.
- It must be at least 2 times the neutral break rate.
- Where local and API runs both exist, they must agree.

A model that does not break gives too few items. That is a sample-size problem, not a result.

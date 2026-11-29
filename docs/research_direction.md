# Research direction: what is new, and what makes a paper

Written 2026-11-28. We checked each citation below with a web search. We checked the arXiv ID, the title and the authors.

**"Checked" means that the record exists and the abstract agrees with the claim. We did not read the full papers.** Read a paper before you cite a number from it.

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
- **Chen, Ying, Smith, Wertheimer, Shapira**, "Tracing mechanisms of sycophantic agreement in language models". arXiv [2609.35822](https://arxiv.org/abs/2609.35822). Causal mediation. Abstract only.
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

## 2. The gap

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

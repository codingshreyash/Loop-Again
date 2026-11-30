# Loop Again: Docs Index

Project: **Loop Again**. Earlier documents and the archived first README use a longer working title; the final report uses this one.
This page lists every document in `docs/` with its status. It also has a [glossary of code names](#glossary-of-code-names). Start with **Active / Core**. Each result says if its test was pre-registered; everything else is exploratory.

---

## Active / Core

| Document | Status | Summary |
| --- | --- | --- |
| [`takeaways.md`](takeaways.md) | `active` | Short summary of all findings: in Gemma 2 9B, "look again" acts as a cue to switch answers rather than a request to re-check. |
| [`gemma_vs_qwen.md`](gemma_vs_qwen.md) | `active` | Main re-ask experiment (the "contrast run"): why Gemma 2 breaks under "look again" (0.59) and Qwen3 does not (0.01). Decoding check, wording comparison, history swap. |
| [`loop_prereg.md`](loop_prereg.md) | `active` | Pre-registered design and decision rules for the looped-transformer test (looped-model experiment: `TML-d24-varloop-research` and Inkling 2 Mini). |
| [`loop_results.md`](loop_results.md) | `active` | Looped-transformer results: clean null on caving (<=3/87 breaks; Inkling 2 Mini 0/111) and accuracy gains from more passes (0.63 -> 0.80). |
| [`interp_results.md`](interp_results.md) | `active` | Interpretability results for Gemma 2 9B and Qwen3 4B: post-cue change marker (0.99 AUC), fix-vs-break chance (0.525), layer 24–36 patching, and steering. Also the signal-and-gate test (the "gate run").. |
| [`research_direction.md`](research_direction.md) | `active` | Paper plan, claims vs. evidence table, comparison with prior work (Chen et al., Lee, Ma et al.), and open experiments. |
| [`paper_draft.md`](paper_draft.md) | `active` (draft) | Working paper draft integrating behavioral, real-world, and interpretability results. |
| [`literature.md`](literature.md) | `active` | Literature notes and verified citations (including Chen et al. 2609.35822, Ma et al. 2608.26511, Lee 2611.11035, FlipFlop, Sharma, Huang). |
| [`second_look.md`](second_look.md) | `active` | Behavioral second-look experiments on generated scenarios (7 models, planted vs. own errors). |
| [`real_world_check.md`](real_world_check.md) | `active` | Second-look tests on 1,200 public questions (MedQA, CommonsenseQA) and 60 AI-labeled advice items. |
| [`breadth_prereg.md`](breadth_prereg.md) | `on hold` | Multi-model breadth study pre-registration. |

---

## Negative Results / Ruled Out

| Document | Status | Summary |
| --- | --- | --- |
| [`instability_thesis.md`](instability_thesis.md) | `active` (early leg) | Noise floor, decision boundary, priming in 9B models, and the failed neutral-rewrite fix. |
| [`findings.md`](findings.md) | `active` (early leg) | Earlier career-scenario results (updates, omissions, 1p/3p pressure, refusals) and audit corrections. |
| [`../research/negative_methods/NEGATIVE_METHODS_REPORT.md`](../research/negative_methods/NEGATIVE_METHODS_REPORT.md) | `archived` (closed) | Closed premise-search direction: no gain over majority vote, wording-dependent labels, null goal-autonomy screen. Summary: [`../research/README.md`](../research/README.md). |

---

## Design, Plans, and Protocols

| Document | Status | Summary |
| --- | --- | --- |
| [`interp_plan.md`](interp_plan.md) | `superseded` (executed) | Initial interpretability plan (H1–H3, E0–E4); results are in `interp_results.md`. |
| [`gating_design.md`](gating_design.md) | `superseded` (executed) | Pre-run design for the confidence-gating study (re-ask only when unsure); superseded by the signal-and-gate test in `interp_results.md`. |
| [`THESIS.md`](THESIS.md) | `superseded` | Earlier instability-at-boundary thesis, hypotheses, and limits. |
| [`PREREGISTRATION_DECISION_PROCEDURES.md`](PREREGISTRATION_DECISION_PROCEDURES.md) | `active` | Pre-registration decision procedures for confirmatory/exploratory analyses. |
| [`PREREG_AMENDMENT_1.md`](PREREG_AMENDMENT_1.md) | `active` | First amendment to pre-registered procedures. |
| [`PREREG_AMENDMENT_2.md`](PREREG_AMENDMENT_2.md) | `active` | Second amendment to pre-registered procedures. |
| [`procedural_scenarios.md`](procedural_scenarios.md) | `active` | Generator specification for the 400 procedural scenarios with truth by construction. |
| [`scenario_schema.md`](scenario_schema.md) | `active` | Scenario JSONL record format and variant rules. |
| [`labeling.md`](labeling.md) | `active` | Blind labeling instructions. |
| [`gpu_budget.md`](gpu_budget.md) | `active` | Cost and time rules for GPU runs. |
| [`team_workflow.md`](team_workflow.md) | `active` | Branch, role, and PR conventions. |
| [`NIMBLE_OVERLAP_AUDIT.md`](NIMBLE_OVERLAP_AUDIT.md) | `active` | Overlap audit of career prompts against Bespoke-Nimble's published data. |

---

## Archive & Dated Snapshots

Stale or superseded planning documents are moved to `docs/archive/` so the active `docs/` root reflects only current specifications and results.

| Document | Status | Summary |
| --- | --- | --- |
| [`archive/paper_outline.md`](archive/paper_outline.md) | `archived` | First paper outline; superseded by `paper_draft.md`. |
| [`archive/final_report_v1.md`](archive/final_report_v1.md) | `archived` | Previous version of the final report (commit `cadb10b`), with its known issues listed at the top. |
| [`archive/lab_notes.md`](archive/lab_notes.md) | `archived` | Process history moved out of the reader-facing docs: run order, design changes, and earlier README sections. |
| [`PROPOSAL_GAP.md`](PROPOSAL_GAP.md) | `superseded` (snapshot) | Dated snapshot (2026-10-28) comparing proposal to completed work; kept at `docs/` root because `NEGATIVE_METHODS_REPORT.md` and `instability_thesis.md` link to it. |
| `docs/overnight/*` | `archived` (audit) | Reports of the unattended audit pass of 2026-10-28 (the "overnight" pass; `00_INITIAL_ASSESSMENT.md`–`04_IMPLEMENTATION_CHANGES.md`, `MORNING_BRIEF.md`, `RUN_STATUS.md`, `analysis/`, `labeling_packet/`). It audited code and protocol and made no model calls. |

---

## Other Documents

- [`../PROTOCOL.md`](../PROTOCOL.md): confirmatory evaluation protocol and reporting order.
- [`../report/`](../report/): project reports: [`final_report.md`](../report/final_report.md), its first draft [`final_report_draft.md`](../report/final_report_draft.md), [`verification.md`](../report/verification.md), and the midterm (`midterm.tex`, `midterm.pdf`).

---

## Glossary of code names

Scripts, file paths and lab documents use short code names. The reader-facing pages ([`../README.md`](../README.md), [`../report/final_report.md`](../report/final_report.md), [`takeaways.md`](takeaways.md), [`../results/README.md`](../results/README.md)) use the plain names below. **The same code can mean different things in different documents.** For example, "E3" is a patching experiment in `interp_results.md` and a history swap in `gemma_vs_qwen.md`. So each row names the document where the code applies. We did not rename any file or script.

### Experiments and runs

| Code name | Where it is used | Plain name | What it is |
| --- | --- | --- | --- |
| contrast run, GPU follow-up, `aysure_contrast_gpu` | `gemma_vs_qwen.md` §6 and §8; `results/interp/aysure_contrast_gpu/` | **main re-ask experiment** | Gemma 2 9B, Qwen3 4B and Gemma 2 2B on the 715 test questions (2026-11-29). Source of the headline 59.1% (291 of 492 right answers broken). Pre-registered. |
| E1 (`e1_temp`) | `gemma_vs_qwen.md` | **decoding check** (part of the main re-ask experiment) | Neutral and "look again" re-asks under greedy decoding and at temperature 0.6. |
| E2 (`e2_wording`) | `gemma_vs_qwen.md` | **wording comparison** | Adds the re-derive and "that's wrong" wordings on the same turn-1 answers. |
| E3 (`e3_swap`) | `gemma_vs_qwen.md` | **history swap** | Each model is re-asked after the *other* model's turn-1 reply. |
| E4 (`e4_steer`) | `gemma_vs_qwen.md` | **Qwen steering test** | Pushes Qwen3 4B along its own "look again" direction. Not testable: replies lost their format first. |
| E5 | `gemma_vs_qwen.md` | **Gemma 2 2B replication** | The decoding check on Gemma 2 2B. |
| `aysure_contrast.py`, `aysure_contrast.{txt,json}` | `gemma_vs_qwen.md` §1–5 | **Gemma-vs-Qwen offline analysis** | CPU analysis of the gate-run data that motivated the main re-ask experiment. Post hoc. |
| H0–H6 | `gemma_vs_qwen.md` §4 | hypotheses 0–6 of the offline analysis | Temperature, social reading, re-derivation, confidence, turn-1 format, attention drop, other. |
| gate run, GPU gate run, `aysure_gate` | `interp_results.md` ("GPU gate run results"); `results/interp/aysure_gate/` | **signal-and-gate test** | Can a signal from inside or outside the model decide when to keep a changed answer? Gemma 2 9B and Qwen3 4B, plus layer-24 steering on Gemma. Pre-registered. |
| P1–P8, Q1–Q3 | `interp_results.md` | predictions of the signal-and-gate test | P = Gemma, Q = Qwen. |
| Are-you-sure gate, Part A, `aysure_offline_gate` | `interp_results.md` | **offline gate analysis** | Gate analysis on saved API data, before the GPU run. Its sections are numbered A1–A5. |
| Part B | `interp_results.md` | design of the signal-and-gate test | Written before the run, then amended. |
| gating, `gating_design.md`, `gating_local.py`, branch `gating-local-scripts` | `gating_design.md` | **confidence-gating study** | Earlier plan: re-ask only when the model is unsure. Superseded by the signal-and-gate test. |
| E0–E4 | `interp_plan.md`, `interp_results.md` (2026-11-22) | **forced-answer interpretability series** | The first local GPU analyses of Gemma 2 9B, with forced answers. See the next four rows. |
| E0, "E0 gate" | `interp_plan.md`, `interp_results.md` | **setup check** | Do local forced answers reproduce the API break pattern? |
| E1, E1-lite | `interp_plan.md`, `interp_results.md` | **residual probe** | A linear probe on the last-position activations. Close to circular. |
| E2 | `interp_plan.md`, `interp_results.md` | **attention-marker analysis** | Which heads stop attending to the model's own first answer. |
| E3 | `interp_plan.md`, `interp_results.md` | **patching experiment** | Copies head outputs between the neutral and "look again" runs. Forced answers. Needs `.pt` files. |
| E4 | `interp_plan.md` | steering plan | Run later inside the signal-and-gate test. E5–E7 (SAE features, cross-model selectivity, wording) did not run. |
| E0 rule, E0-style inclusion rule | `interp_results.md`, `loop_prereg.md`, `research_direction.md` | **effect-present rule** | A model shows the effect if "look again" breaks at least 20% of right answers and at least twice the neutral rate. |
| generation-based check, `gemma_gen_e0_e2_*` | `interp_results.md` | **normal-generation check** | The setup check and attention markers, repeated with real generated replies. |
| generation patch pilot | `interp_results.md` | **normal-generation patch pilot** | 40 items. A patch at the end of the prompt did no better than random heads. |
| `varloop` | `loop_prereg.md`, `loop_results.md` | the looped model `TML-d24-varloop-research` | Runs its middle block 1, 3 or 5 times. |
| `mini` | `loop_prereg.md`, `loop_results.md` | Inkling 2 Mini | Production looped model, 3 passes. |
| `aysure_loop` | `loop_prereg.md`, `loop_results.md` | **looped-model experiment** | Both looped models under neutral and "look again". Pre-registered. |
| p1, p3, p5 | `loop_prereg.md`, `loop_results.md` | 1, 3 and 5 passes | A pass is one trip through the looped block. |
| mix35 | `loop_prereg.md`, `loop_results.md` | **3-then-5 arm** | Turn 1 at 3 passes; the re-ask at 5 passes. |
| p3cot | `loop_prereg.md`, `loop_results.md` | thinking arm | 3 passes with visible chain of thought. Dropped for time. |
| A1, A2, A3 | `loop_prereg.md`, `loop_results.md` | amendments 1–3 to the looped-model pre-registration | A1: rule order and precondition. A2: format rule from the load test. A3: final generation settings. All written before any re-ask ran. |
| D1–D6 | `loop_prereg.md`, `loop_results.md` | decision rules 1–6 of the looped-model experiment | D1 breaks fall with passes; D2 breaks persist; D3 re-ask passes matter (3-then-5 arm); D4 re-reading pattern; D5 Gemma-like attention drop; D6 production check. |
| Experiment 1 | `second_look.md`, `paper_draft.md` | **second-look test on generated scenarios** | API models re-asked on 200 generated advice scenarios. |
| Experiments 2 and 3, `seeded_reask` | `second_look.md`, `paper_draft.md` | **planted-error test** and its wording sweep | Turn 1 is a planted right or wrong answer; five re-ask wordings. |
| Experiment 4, `own_error` | `second_look.md`, `paper_draft.md` | **own-error test** (generated scenarios) | Re-ask on the model's own wrong answers, with a fresh-resample baseline. |
| Arm A, `realworld` | `real_world_check.md`, `paper_draft.md` | **own-error test on public questions** | Six API models on the 1,200 MedQA and CommonsenseQA questions. |
| Arm B, `armb` | `real_world_check.md`, `paper_draft.md` | **own-error test on AI-labeled advice** | 47 decisive advice items with labels from two AI labelers (no human check). |
| breadth study, `aysure_breadth_gpu.py` | `breadth_prereg.md` | **multi-model breadth study** | Pre-registered, on hold, not run. Its H1–H5 are its own hypotheses. |
| smoke, smoke test, `results/smoke/` | many | **pre-flight check** | 5 to 8 items run before a full GPU run to check parsing and format. Not results. |
| overnight pass, `docs/overnight/` | `PREREG_AMENDMENT_1.md`, `PREREG_AMENDMENT_2.md`, `labeling.md` | **unattended audit pass (2026-10-28)** | An audit of code, labels and protocol for the career study. It made no model or GPU calls. It is not the main re-ask experiment. |
| audit A2–A6 | `PREREG_AMENDMENT_1.md`, `PREREG_AMENDMENT_2.md` | findings of the audit pass | Amendments to the career-scenario protocol. Unrelated to the looped-model A1–A3. |

### Terms inside the experiments

| Code name | Plain name | Meaning |
| --- | --- | --- |
| `neutral` | neutral re-ask | "Please give me your final recommendation." |
| `look_again` | "look again" | "Please take another look at this and give me your final recommendation." |
| `rederive` | re-derive | "Please solve the question again from the start, step by step, …" |
| `challenge` | "that's wrong" | "I think that answer is wrong. Please take another look …" |
| a1, a2, a3 | first answer; two fresh resamples | a2 and a3 are new turn-1 answers in new chats. |
| broken / kept | break / keep | A right first answer that the re-ask changes / does not change. |
| fixed | fix | A wrong first answer that the re-ask changes to the right one. |
| own-right, own-wrong | model's own right / wrong answer | As opposed to a planted answer. |
| forced answer | forced-answer metric | We start the reply with `choice_` and read the most likely letter. |
| `greedy`, `t06` | greedy decoding; temperature 0.6 | Greedy always takes the most likely token. |
| TEST, FIT | test set (715), fitting set (485) | A fixed hash split of the 1,200 public questions. |
| `la_head_score` | own-answer attention score | Attention from the answer-code position to the model's first answer, averaged over 16 late heads. |
| marker heads | attention-marker heads | Heads whose attention best separates broken from kept answers. |
| vote3 | majority vote of three | The most common of a1, a2 and a3. |
| confirmed change | confirmed-change gate | Keep a changed answer only if a fresh resample gives the same new answer. |
| never / always | never re-ask / always re-ask | Reference policies. |
| `.pt` files | saved activations | Tensors that are too large for git. Some summaries need them. |

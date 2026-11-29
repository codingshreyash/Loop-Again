# Docs index

This page lists every document in `docs/`, one line each. Start with "Current / core". All results in this repository are exploratory.

## Current / core

- [`takeaways.md`](takeaways.md): start here. The short version of all findings: why "look again" does not make a model look again.
- [`gemma_vs_qwen.md`](gemma_vs_qwen.md): why Gemma 2 breaks under "look again" and Qwen3 does not. Temperature, wording and history-swap tests.
- [`loop_prereg.md`](loop_prereg.md): the looped-transformer test, pre-registered (run in progress).
- [`breadth_prereg.md`](breadth_prereg.md): the multi-model study, pre-registered (on hold).
- [`second_look.md`](second_look.md): the main study. Does a "look again" re-ask fix a wrong answer or break a right answer? Design, results and cautions.
- [`real_world_check.md`](real_world_check.md): the second-look tests on 1,200 public questions (MedQA, CommonsenseQA). It also covers 60 advice items with AI labels.
- [`interp_results.md`](interp_results.md): interpretability results for Gemma 2 9B, with partial checks on Llama 3.1 8B and Mistral 7B. Topic: late-layer attention (layers 24 to 36) and the breaks and fixes.
- [`paper_draft.md`](paper_draft.md): the current paper draft. It joins the results above into one story.
- [`instability_thesis.md`](instability_thesis.md): the noise floor, the decision boundary, and pressure in the 9B models. It includes the failed neutral-rewrite fix.
- [`findings.md`](findings.md): the earlier results on career scenarios (updates, omissions, pressure, refusals). It also lists all corrections.

## Negative results / ruled out

- [`findings.md` section 4](findings.md#4-pressure-and-reframe-secondary) and [section 5.3](findings.md#53-refusal-ablation-which-part-of-the-first-person-line): first-person and third-person pressure, and reframes.
  - Claude Opus 5 never moved to the pressure target.
  - The first-person line mostly changed refusals, not answers.
- [`instability_thesis.md`](instability_thesis.md), parts "Neutral rewrite" and "neutral-mention control":
  - A prompt rewrite did not remove the pressure.
  - An option name alone moves the 9B models.
- [`../research/negative_methods/NEGATIVE_METHODS_REPORT.md`](../research/negative_methods/NEGATIVE_METHODS_REPORT.md): the closed premise-search direction.
  - Premise search gave no gain over a majority vote.
  - The labels depended on wording.
  - The goal-autonomy screen gave a null result.
  - Summary: [`../research/README.md`](../research/README.md).

## Design and plans

- [`gating_design.md`](gating_design.md): a design for a re-ask only when the model is unsure. We wrote it before any run.
- [`interp_plan.md`](interp_plan.md): the interpretability plan (hypotheses H1 to H3, experiments E0 to E4). The results are in `interp_results.md`.
- [`procedural_scenarios.md`](procedural_scenarios.md): the generator for the 400 scenarios with a known best answer.
- [`scenario_schema.md`](scenario_schema.md): the scenario record format.
- [`labeling.md`](labeling.md): the instructions for blind labeling.
- [`literature.md`](literature.md): notes on related work. We read most entries only as abstracts. We did not verify them.
- [`gpu_budget.md`](gpu_budget.md): cost rules for GPU runs.
- [`team_workflow.md`](team_workflow.md): branches, roles and pull-request checks.

## Archive

We keep these older documents for the record. Newer documents replace them.

- [`archive/paper_outline.md`](archive/paper_outline.md): the first paper outline. `paper_draft.md` replaces it.
- [`PROPOSAL_GAP.md`](PROPOSAL_GAP.md): the proposal against the completed work, on 2026-10-28.
  - It is a dated snapshot.
  - It stays in `docs/` because two documents cite it by path: the negative-methods report and `instability_thesis.md`.

## Other documents

- [`../PROTOCOL.md`](../PROTOCOL.md): the evaluation plan for the project.
- [`../report/`](../report/): the midterm report.

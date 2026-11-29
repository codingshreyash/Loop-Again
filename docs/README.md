# Loop Again: Docs Index

Project: **Loop Again: 'Look Again' Re-asks Expose a Trained Cue, Not a Compute Limit**.
This page lists every document in `docs/` with its status. Start with **Active / Core**. All results in this repository are exploratory.

## Active / Core

| Document | Status | Summary |
| --- | --- | --- |
| [`takeaways.md`](takeaways.md) | `active` | Short summary of all findings: why "look again" acts as a trained cue rather than a compute limit. |
| [`gemma_vs_qwen.md`](gemma_vs_qwen.md) | `active` | Why Gemma 2 breaks under "look again" (0.59) and Qwen3 does not (0.01): temperature, wording, and history-swap tests. |
| [`loop_prereg.md`](loop_prereg.md) | `active` | Pre-registered design and decision rules for the looped-transformer test (`varloop`, `Inkling 2 Mini`). |
| [`loop_results.md`](loop_results.md) | `active` | Looped-transformer results: clean null on caving (<=3/87 breaks; Inkling 2 Mini 0/111) and accuracy gains from more passes (0.63 -> 0.80). |
| [`interp_results.md`](interp_results.md) | `active` | Interpretability results for Gemma 2 9B and Qwen3 4B: post-cue change marker (0.99 AUC), fix-vs-break chance (0.525), layer 24–36 patching, and steering. |
| [`research_direction.md`](research_direction.md) | `active` | Paper plan, claims vs. evidence table, comparison with prior work (Chen et al., Lee, Ma et al.), and open experiments. |
| [`paper_draft.md`](paper_draft.md) | `active` (draft) | Working paper draft integrating behavioral, real-world, and interpretability results. |
| [`literature.md`](literature.md) | `active` | Literature notes and verified citations (including Chen et al. 2609.35822, Ma et al. 2608.26511, Lee 2611.11035, FlipFlop, Sharma, Huang). |
| [`second_look.md`](second_look.md) | `active` | Behavioral second-look experiments on generated scenarios (7 models, planted vs. own errors). |
| [`real_world_check.md`](real_world_check.md) | `active` | Second-look tests on 1,200 public questions (MedQA, CommonsenseQA) and 60 AI-labeled advice items. |
| [`breadth_prereg.md`](breadth_prereg.md) | `on hold` | Multi-model breadth study pre-registration. |

## Negative Results / Ruled Out

| Document | Status | Summary |
| --- | --- | --- |
| [`instability_thesis.md`](instability_thesis.md) | `active` (early leg) | Noise floor, decision boundary, priming in 9B models, and the failed neutral-rewrite fix. |
| [`findings.md`](findings.md) | `active` (early leg) | Earlier career-scenario results (updates, omissions, 1p/3p pressure, refusals) and audit corrections. |
| [`../research/negative_methods/NEGATIVE_METHODS_REPORT.md`](../research/negative_methods/NEGATIVE_METHODS_REPORT.md) | `archived` (closed) | Closed premise-search direction: no gain over majority vote, wording-dependent labels, null goal-autonomy screen. Summary: [`../research/README.md`](../research/README.md). |

## Design, Plans, and Protocols

| Document | Status | Summary |
| --- | --- | --- |
| [`interp_plan.md`](interp_plan.md) | `superseded` (executed) | Initial interpretability plan (H1–H3, E0–E4); results are in `interp_results.md`. |
| [`gating_design.md`](gating_design.md) | `superseded` (executed) | Pre-run design for gating re-asks on uncertainty; tested in `interp_results.md`. |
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

## Archive & Dated Snapshots

Stale or superseded planning documents are moved to `docs/archive/` so the active `docs/` root reflects only current specifications and results.

| Document | Status | Summary |
| --- | --- | --- |
| [`archive/paper_outline.md`](archive/paper_outline.md) | `archived` | First paper outline; superseded by `paper_draft.md`. |
| [`PROPOSAL_GAP.md`](PROPOSAL_GAP.md) | `superseded` (snapshot) | Dated snapshot (2026-10-28) comparing proposal to completed work; kept at `docs/` root because `NEGATIVE_METHODS_REPORT.md` and `instability_thesis.md` link to it. |
| `docs/overnight/*` | `archived` (audit) | Overnight audit reports (`00_INITIAL_ASSESSMENT.md`–`04_IMPLEMENTATION_CHANGES.md`, `MORNING_BRIEF.md`, `RUN_STATUS.md`, `analysis/`, `labeling_packet/`). |

## Other Documents

- [`../PROTOCOL.md`](../PROTOCOL.md): confirmatory evaluation protocol and reporting order.
- [`../report/`](../report/): project reports (`midterm.tex`, `midterm.pdf`).

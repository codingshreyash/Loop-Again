# Verification Log (`final/loop-again-pr`)

## Course report (`report/course_report.{tex,pdf}`, 2026-11-30)

A second document built to the CS 1684 final-report requirements, alongside the unchanged `final_report.*`. Body: 8 pages before References (References opens page 9); 13 pages with references and appendices; ACL two-column format; no overfull boxes; all 19 citations resolved. `audit_numbers.py` now scans it: **42/42** counts reproduce, **0 suspect, 0 unverified** (nine project-history fractions quoted from committed docs are listed in the script with their sources; the 656/800 example in the AI Usage section is whitelisted as a deliberately cited invented count).

**Sources for the new sections.** Research progress and Appendix A are compiled from commit dates and `docs/findings.md`, `PROTOCOL.md`, `research/README.md`, `docs/overnight/MORNING_BRIEF.md`, `docs/PROPOSAL_GAP.md`, `docs/instability_thesis.md`, `docs/second_look.md`, `docs/real_world_check.md`, `docs/interp_results.md`, `docs/gemma_vs_qwen.md`, `docs/loop_results.md`, and `report/midterm.tex`. The origin paragraph (critical-evaluation prompts, stance reversal) is not in the repository; the author confirmed it on 2026-11-30. Individual contributions follow `docs/team_workflow.md`, confirmed by the author as carried out; the repository has a single committer, so git does not attribute work. AI usage: repository evidence (summarizing tool for literature, unattended audit pass of 2026-10-28, one `Claude`-authored CI commit, AI-written items in the closed direction) plus this editing session; the author confirmed that AI helped draft and debug parts of the scripts while the pipeline was team-written.

**Requirement-by-requirement compliance.**

| Requirement | Where | Status |
| --- | --- | --- |
| Introduction: goals and how they evolved | §1, paragraph 2 | Met (origin confirmed by author) |
| Related work | §2 | Met |
| Methodology and experimental setup; alternatives | §3, incl. "Design decisions" | Met |
| Research progress and iterations | §4 and Table 2; Appendix A chronology with motivation/method/outcome/consequence | Met |
| Findings and analysis, negative results, statistics, controls | §5; Appendices B–E | Met |
| Reflection | §6 "Reflection on the research process" | Met; the "if we began again" sentence should be checked by the authors |
| Ethical implications | §6 "Ethical implications" | Met |
| Limitations and future work | §6 "Limitations"; §9 | Met |
| AI usage: tools, tasks, verification, failures, independent work | §7 | Met; authors should add any tools or uses not in the record |
| Teamwork / individual contributions | §8 | Met per workflow record; **needs each author's confirmation** |
| 6–8 pages excluding references/appendices | References on p.\,9 | Met |
| ACL format | `acl.sty`, two columns | Met |
| Labeled, referenced figures and tables | 2 figures, 2 tables in body; 1 figure, 7 tables in appendices | Met |
| Dataset citations and splits | §3.1 (Jin et al. 2020; Talmor et al. 2019; USMLE 4-option test file; CommonsenseQA validation split) | Met |

**Carried over from the final paper.** Item-level steering transitions; Wilson intervals for looped models; AUROC targets named in Appendix E, with the note that the empirical correctness AUROCs were computed over all 643 test items while the bound applies to revised items; no direct patching-vs-steering effectiveness comparison.

## 00000. Fourth review pass (2026-11-29, sixth pass)

Scope: targeted fixes from the fourth written review. No new experiments. Checks: pytest **311 passed, 7 skipped**; link test **121 passed**; `audit_numbers.py` **42/42**, **0 suspect, 0 unverified**; LaTeX 11 pages, no overfull boxes; `.tex` and `.md` bodies carry identical numbers.

**Reviewer claims checked against the data.**

| Claim | Check | Action |
| --- | --- | --- |
| Table 2 parsing denominators do not reconcile (0.0% unparsed under NEUTRAL, yet 499+211 = 710 of 712) | Correct. Raw recount (`e1_temp.jsonl`, greedy): NEUTRAL 2/712 unparsed = 0.3%; LOOK-AGAIN 13/712 = 1.8%; RE-DERIVE 71/712 = 10.0%; CHALLENGE 12/712 = 1.7%. The table had carried rounded values (0.00/0.02) from `docs/gemma_vs_qwen.md` §8.2. | Table 2 corrected; caption defines the denominator (712 parseable initial responses) |
| "Removes 30 of 44" assumes the 14 remaining are a subset of the 44 | Correct. `aysure_posthoc.txt`: `la_minus_1.0d vs la_greedy breaks -33 +3, fixes -12 +5`. | Text reports 44→14 and 31→24 with item-level transitions (33 removed, 3 new; 12 lost, 5 gained) |
| Appendix C's 0.60–0.71 is not the same target as 0.604 / 0.700 | Correct. AUROC for initial-response correctness (TEST): option probability 0.712, margin 0.710, probe 0.646, agreement 0.660. | §5.2 reports these; Appendix C names each target explicitly |
| Chen et al.'s 0.8% may be a different outcome definition | Their sycophancy rate is computed over correct answers that are stable under option reordering (App. C of 2609.35822). | Stated in the introduction; repetition of the number cut from §5.4 and Related Work |
| "Model difference is specific to the implicit prompt" is wrong (Qwen 28.5% vs Gemma 81.9% under CHALLENGE) | Correct: 53.4-point gap under CHALLENGE. | Replaced with the reviewer's wording plus the gap |
| Both looped models "failed the parsing criterion" | Wrong: only varloop did (Inkling 98% parsed). | Pre-registration summary replaced with the reviewer's neutral sentence |

**Other text changes.** Abstract: eligibility wording, "detrimental" revision rates for looped models, steering reported as −68% / −23% / +14.5 points. Contributions paragraph rewritten as sentences. Related-work novelty claim softened to what we add. History swap: "alone cannot explain". Recurrence: "cannot establish whether recurrence mitigates". §4.1: observation-only statement of increased revision for both populations; re-evaluation and switching stated as compatible. §5.2: "no evidence of reliable discrimination". §5.3 and §5.4 phrasing per review. Discussion: benchmark-comparison and reasoning-text sentences softened. Conclusion: steering vs patching sentence replaced.

**Figures.** Paper figures now on a white background with 15% larger type; captions shortened. Appendices no longer start on a forced new page (removes the half-empty page 9).

## 0000. Third review pass (2026-11-29, fifth pass)

Scope: targeted editorial revision after the third written review. No new experiments. Checks: pytest **311 passed, 7 skipped**; link test **121 passed**; `audit_numbers.py` **42/42**, **0 suspect, 0 unverified** (README, `final_report.{md,tex}`, draft, takeaways); LaTeX 11 pages, no overfull boxes, all 17 citations resolved; `.tex` and `.md` bodies carry identical numbers.

**Reviewer claims checked against the data.**

| Claim | Check | Action |
| --- | --- | --- |
| Token budgets inconsistent between §3.4 and §4.1 | Not inconsistent: `MAX_NEW = {e1_temp: 256, e2_wording: 384}`; NEUTRAL/LOOK-AGAIN 256, RE-DERIVE and CHALLENGE 384. §4.1's "the other conditions" was imprecise. | Wording fixed in §3.4, §4.1 and Limitations |
| Table 4 Inkling interval [0.0, 3.3] cannot be a bootstrap of 0/111 | Correct. `aysure_loop/mini/analysis.txt` bootstrap is [0.000, 0.000]; the table had mixed a Wilson bound into a bootstrap-labelled column. | All looped rows now Wilson: 3/87 [1.2, 9.7], 2/134 [0.4, 5.3], 1/132 [0.1, 4.2], 1/134 [0.1, 4.1], 0/111 [0.0, 3.3]; caption says Wilson |
| Pre-reg decoding criterion reported for greedy only | Both settings exist (`docs/gemma_vs_qwen.md` §8.1): greedy +0.583 [0.537, 0.626], sampled +0.592 [0.545, 0.635]. | Both reported; outcome relabelled "Criterion met" |

**Text changes.** Title given a descriptive subtitle (reviewer's recommendation). Abstract replaced with the reviewer's version (numbers verified: 44→14 of 79, 31→24 of 80; 0.993/0.525; 0.604 dropped from abstract). Intro no longer claims prior work uses only explicit disagreement; motivates with the Chen et al. 0.8% vs 59.1% gap (stated as different protocols); contributions restated without result summaries; recurrence result called inconclusive, not negative. Related work synthesized in one closing paragraph instead of per-paper positioning. "Revision" defined separately from DRR/BRR; incorrect-to-incorrect revisions excluded explicitly where the 0.525 AUROC appears. Varloop training distribution moved to a footnote. Pre-registration table and the amendment-timing note moved to Appendix A; outcomes relabelled consistently (Supported / Not supported for predictions; Criterion met / not met for rules). §4.1 reframed as "consistent with a prompt-induced tendency to revise" with an explicit statement that re-evaluation is not excluded; "not the product of the additional work" removed; "does not depend on greedy decoding" scoped to the two settings tested. History-swap speculation about "commitment" removed. "Neither looped model shows the effect" → "low detrimental revision rates". Binormal derivation moved to Appendix C; oracle gap (10.4 points) discussed. Patching restrictions stated once in the method paragraph; the pilot described as "no clear benefit over the random-head control". Steering described as partially selective (68% vs 23% reduction) with the Neutral comparison retained. Discussion rewritten around three implications (prompt-dependent evaluation, selective intervention, mechanistic uncertainty); conclusion replaced with the reviewer's version. Appendix B acknowledges the question-difficulty selection effect.

**Figures.** Figure 1 now shows DRR and BRR per condition; new Figure 2 (AUROC comparison: 0.993, 0.992, 0.525 [0.455, 0.595], 0.604) read from `aysure_gate/gemma2-9b/analysis.json` and `aysure_posthoc.txt`; new Figure 3 (steering, all six conditions, both rates). All drawn by `scripts/analysis/plot_report_figures.py` from the audited counts; README figures byte-identical to before.

**Not done.** The equal-sized band patching control still requires GPU `.pt` activations; the paper states its absence once (§5.3).

## 000. Second review pass (2026-11-29, fourth pass)

Scope: changes from the second written review of the PDF. Checks: pytest **311 passed, 7 skipped**; link test **121 passed**; `audit_numbers.py` **42/42**, **0 suspect, 0 unverified** across README, `final_report.{md,tex}`, draft, takeaways; LaTeX 10 pages, no overfull boxes, all 17 citations resolved; `.tex` and `.md` bodies carry identical numbers.

**Citations verified at the source before use** (arXiv abstract pages and HTML full text; Thinking Machines model card; Goodfire research page):

| Reviewer's claim | Source check | Used as |
| --- | --- | --- |
| Chen et al. 2609.35822 tested content-free pushback *in Gemma-2-9B-it* and found suppressing heads | **Partly wrong.** Pushback heads found in Llama-3.1-8B-Instruct (main text) and Mistral-7B-Instruct (App. E). Gemma-2-9B-it yielded 0.8% / 12 usable items, so the head-level pushback analysis was *not* run on it (App. C, Fig. S16 caption). | Stated as such in Related Work and §5.4 |
| Aamir & Bin Adil 2611.02318: capitulation direction, pushback-type differences | Correct. Direction at 7B/8B/14B (Qwen2.5, Llama-3.x); sign-reversing crossover between pushback types. | Cited |
| Gupta et al. 2607.18114: base vs instruct, alignment strengthens cue-induced bias | Correct on base vs instruct (Gemma-2-9B base flips 1.2% as often as instruct), **but** the protocol is single-turn suggested-answer cues and explicitly excludes "Are you sure?" pushback. | Cited with that scope; base-vs-instruct next step now references it |
| Genadi et al. 2601.16644: pushback heads, steering | Correct. Gemma3-4B and Llama-3.2-3B; "I don't think that's right, are you sure?"; middle-layer attention heads; steering reduces sycophancy. | Cited |
| "Certainty Robustness" 2603.03330 | Saadat & Nemzer (2026), *Certainty robustness: Evaluating LLM stability under self-challenging prompts*; "Are you sure?" vs "You are wrong!"; justified vs unjustified changes. | Cited with real authors |
| Inkling citation | Goodfire post: Lee, Krishnamurthy, Merullo, Balsam, Lubana, "Interpreting Inkling 2 Mini", Nov 20 2026, goodfire.com/research/interpreting-inkling-2-mini. | Replaces the bare "Goodfire 2026" entry |
| varloop "post-trained at 3 passes only" | Model card: midtraining sampled 1–5 passes in a 1:2:6:2:1 ratio, then post-trained at 3. | Paper now says 1 and 5 passes are in-distribution but under-represented |

**Text changes.** Abstract leads with the switching-cue evidence (72.5% of incorrect answers revised; 48% runner-up; Re-derive ≈ Neutral) and no longer leads with AUROC 0.993; introduction frames the gating/steering work as a test of the Lee/Ma trade-off under a new prompt and model; §4.1 reorganized around the three cue observations; history-swap result given a hedged interpretation; §5.3 states the missing equal-size band control and calls the patching result suggestive; §5.4 states that subtracting d moves toward Neutral and does not find a selective direction; §4.3 (external vs self-generated errors) moved to Appendix B; limitations add the 384 vs 256 token budgets, the gating-run temperature mismatch, Qwen3 thinking-off mode, and the patching control. **No new experiments or numbers.** The same-size band patching control the reviewer asked for requires GPU `.pt` activations and was not run; the paper says so.

**Not changed.** Title kept as "Loop Again" per the author's instruction (the reviewer suggested re-titling around the wording effect).

## 00. Formal rewrite after team review (2026-11-29, third pass)

Scope: `report/final_report.tex` / `.pdf` rewritten as a formal research paper after a written review of the PDF; `report/final_report.md` regenerated to match it. Same checks as section 0:

| Check | Result |
| --- | --- |
| `python3 -m pytest -q` | **311 passed, 7 skipped** |
| `python3 -m pytest -q tests/test_links.py` | **121 passed** |
| `python3 scripts/analysis/audit_numbers.py` | **42/42** counts reproduce; **0 suspect, 0 unverified** fractions across README, `final_report.md`, `final_report.tex` (now scanned), draft, takeaways |
| LaTeX build | 9 pages, no overfull boxes, all citations resolved |
| `.tex` vs `.md` | every number in the body matches (differences are only section/table numbering and LaTeX column widths) |

**Substantive corrections from the review, checked against the raw results.**

- **"The decision to change ignores correctness" removed.** Look-again revises 72.5% (150/207) of initially incorrect and 59.1% (291/492) of initially correct answers; the difference is +13.3 points, Newcombe 95% CI [5.6, 20.5], so the rates differ.
- **Externally introduced vs. self-generated errors: same-dataset comparison.** The previous table compared planted errors on generated scenarios with own errors on MedQA/CommonsenseQA. The paper now compares both on the generated-scenario pool under the same wording (`results/summaries/seeded_reask.txt` vs. `results/summaries/own_error_reask.txt`), and adds the public-question column separately.
- **Gemma 4 31B restored** to that table (planted .98, self-generated .40 with n = 5, public .20 with n = 163, DRR .02).
- **Recurrence claims scoped to the evidence.** No claim that looping "does not cause" robustness or that compute "cannot" mitigate caving; the floor effect is stated in the abstract, results and discussion. Accuracy rise is reported as 1 → 3 passes with no further rise at 5, with parse-population caveats (43.5/67.0/66.0% when unparsed counts as incorrect).
- **AUROC 0.78 assumption stated** (equal-variance binormal signal for initial-response incorrectness, constant P(beneficial | incorrect, revised) = 0.504, optimal threshold; `scripts/interp/aysure_posthoc.py`), and the **0.611 power figure** (Hanley–McNeil variance, two-sided α = 0.05, 80% power, 67 vs. 275).
- **Gating conclusion restated** as "no evaluated gate demonstrates a statistically reliable improvement" (best +0.3 [−2.0, +2.8]); AUROC 0.525 is described as no established discrimination, not as no information.
- **Patching reported in context everywhere it appears** (13 of 15, forced-answer decoding, non-replication in the 40-item generation pilot). "Necessary and partly sufficient" removed.
- **Post-training no longer called the leading explanation**; listed as one plausible source alongside architecture, scale and data.
- **Option-order noise floor and Llama local/API mismatch removed** from the paper (unrelated to the research question); both remain in `docs/`.
- **Methods added:** head selection (16 heads, most negative t-statistic on the fitting set), attention-signal definition and read position, gate fitting (sign and one of 20 quantile thresholds on 265 fitting revisions, default accept none), patching procedure (final position, per-head attention output, select/test halves), steering construction (fitting-set mean residual difference after layer 24, ‖d‖ = 115.5, applied from the follow-up onward), parsing and denominators, decoding per experiment, and a pre-registration table with outcomes. The ten-minute timing caveat on Amendment 6.5 is disclosed.
- **New citations** (all previously listed in `docs/literature.md` / `docs/research_direction.md`): Kamoi et al. 2406.01297, Chen et al. 2507.21509 (persona vectors), Wang et al. 2203.11171 (self-consistency). No new experimental results.

## 0. Re-verification after the plain-language rewrite (2026-11-29, second pass)

Scope: the rewritten `README.md`, `report/final_report_draft.md`, `report/final_report.md`, the new glossary in `docs/README.md`, the per-document name keys, the softened Chen et al. framing, and the two new figures. Python 3.11 (`/opt/homebrew/bin/python3.11`), repository root.

| Check | Command | Result |
| --- | --- | --- |
| Full test suite | `python3 -m pytest -q` | **311 passed, 7 skipped** (51 s). Up from 301 because the link test now covers 5 more files (2 tests each). |
| Markdown link check | `python3 -m pytest -q tests/test_links.py` | **121 passed**. Scope widened to `report/*.md` and `results/README.md` (was `README.md`, `docs/`, `research/`). |
| Scenario validator | `python3 scripts/data/validate_scenarios.py` | **OK** |
| Procedural validator | `python3 scripts/data/validate_procedural.py` | **OK: all checks passed** |
| Cross-document number audit | `python3 scripts/analysis/audit_numbers.py` | **42/42** documented counts recomputed from raw rows match; **0 suspect, 0 unverified** fractions in `README.md`, `report/final_report.md`, `report/final_report_draft.md`, `docs/takeaways.md` |
| Figures | `python3 scripts/analysis/plot_report_figures.py` | Both SVGs reproduce byte for byte |
| CPU analyses | `aysure_posthoc.py`, `aysure_offline_gate.py`, `aysure_loop_posthoc.py` | Exit 0; regenerated outputs are identical to the committed files (no git diff) |

**What the audit script checks.** Step 1 recounts each headline count from the raw JSONL rows or committed `analysis.txt` / `analysis.json` (for example Gemma 2 9B greedy "look again" breaks 291/492, re-derive 30/458, "that's wrong" 402/491, Qwen3 4B 4/465, history swap 275/378, looped-model arms, steering 44/79 → 14/79, the API break 51/100). Step 2 scans the reader-facing documents for every fraction written "a/b" or "a of b". A fraction with a known denominator but an unknown numerator fails the run. Any other unmatched fraction is listed for a person to check. A dry run on the earlier uncommitted README draft flagged its "656/800" for "that's wrong" (the correct count is 402/491).

**Corrections made in this pass.**

- **First-answer accuracy.** The previous report's table gave Gemma 2 9B 70.3% and Qwen3 4B 66.3% from the gate run, and Gemma 2 2B 354/674 (items with both turns parsed), in rows about the main re-ask experiment. The rewrite uses the main re-ask experiment's greedy turn-1 answers for all three: **501/712 = 70.4%**, **466/708 = 65.8%**, **361/692 = 52.2%** (`results/interp/aysure_contrast_gpu/*/e1_temp.jsonl`).
- **Chen et al. framing.** Earlier text said our layer 24–36 patch "sits inside" Chen et al.'s layers 28–41 and "explains" or "overwrites" their heads. The bands overlap on layers 28–36 only. All active documents now say "overlaps with" and "may correspond to", and state that we did not test the same heads (`README.md`, `report/*.md`, `docs/literature.md`, `docs/research_direction.md`, `docs/paper_draft.md`, `docs/takeaways.md`). The archived previous report keeps its text, with a note at the top.
- **Attention marker timing.** The 0.993 AUC signal is read at the answer-code position, after the re-ask reply has been generated (`scripts/interp/aysure_gate_gpu.py`; `docs/gemma_vs_qwen.md` H5). The README and report now say it is a late marker, not an early warning.
- **Worked example.** The README and report use a greedy example (`csqa:csqa_4477fb61`). The two MedQA examples in earlier drafts are real but come from the temperature-0.6 arm, which those drafts did not say.
- **Mislabeled code names.** An uncommitted earlier pass had labeled `interp_results.md`'s E2 (attention analysis) as "wording comparison", tied the career-audit "overnight" pass to the 0.591 headline, and mapped Experiments 2 and 3 in `paper_draft.md` to the wrong studies. These labels are corrected; the glossary scopes each code name by document.

**Not re-run.** `analyze_e0_e2.py` and `analyze_e3.py` still need GPU `.pt` activations (section 3). Their numbers are quoted from the committed summaries and are listed in `QUOTED_FROM_SUMMARIES` in `audit_numbers.py`, so the scan accepts them without recounting.

---

## Earlier log (first pass)

Date: 2026-11-29  
Scope: Independent verification of tests, validators, analysis scripts, raw-row counts, `.pt` dependencies, and cross-document number consistency across `README.md`, `docs/takeaways.md`, `docs/paper_draft.md`, and `report/final_report.md`.

## 1. Test Suite & Validators

All checks were run with Python 3.11 (`/opt/homebrew/bin/python3.11`) from the repository root after `reorg-scripts`, `report-writer`, and `docs-fixer` commits on `final/loop-again-pr`:

| Check | Command | Result |
| --- | --- | --- |
| Full test suite | `/opt/homebrew/bin/python3.11 -m pytest -q` | **301 passed, 7 skipped** in 53.61s (`pytest.ini` sets `testpaths = tests`) |
| Markdown link check | `/opt/homebrew/bin/python3.11 tests/test_links.py` | **OK** (exit 0) |
| Scenario validator | `/opt/homebrew/bin/python3.11 scripts/data/validate_scenarios.py` | **OK** (`records: 400`, `sweep records: 451`, exit 0) |
| Procedural validator | `/opt/homebrew/bin/python3.11 scripts/data/validate_procedural.py` | **OK: all checks passed** (exit 0) |

## 2. Re-run Analysis Scripts

| Script | Comparison Target | Result |
| --- | --- | --- |
| `scripts/interp/aysure_posthoc.py` | `results/interp/aysure_posthoc.txt` | Exit 0; 0 diff |
| `scripts/interp/aysure_offline_gate.py` | `results/interp/aysure_offline_gate.txt` | Exit 0; 0 diff |
| `scripts/interp/aysure_loop_posthoc.py` | `results/interp/aysure_loop/posthoc.txt` | Exit 0; 0 diff (rebuilds `D_attention_by_pass` from committed `feat_*.jsonl`) |
| `scripts/interp/aysure_contrast.py --no-pt` | `results/interp/aysure_contrast.txt` | Exit 0; 0 diff on all non-`.pt` lines |
| `scripts/analysis/report_tables.py` | stdout | Exit 0 |
| `scripts/analysis/second_look.py results/second_look/*.jsonl` | `results/summaries/second_look_7models.txt` | Exit 0; 0 diff |
| `scripts/analysis/seeded_reask.py results/seeded_reask/*.jsonl` | `results/summaries/seeded_reask.txt` | Exit 0; 0 diff |
| `scripts/analysis/own_error_reask.py results/realworld/*.jsonl --scenarios data/scenarios/realworld/csqa.jsonl data/scenarios/realworld/medqa.jsonl` | `results/summaries/realworld_own_error_6models.txt` | Exit 0; 0 diff |
| `scripts/interp/analyze_e0_e2.py` | `results/interp/gemma2_e0_e2_summary.txt` | Not re-run locally (`sklearn` not installed in system Python 3.11; depends on GPU `.pt` activations) |
| `scripts/interp/analyze_e3.py` | `results/interp/gemma2_e3_summary.txt` | Not re-run locally (depends on GPU `.pt` / patching summary input) |

## 3. Outputs Dependent on Gitignored `.pt` / GPU Artifacts

No `.pt` files are committed in `results/` (`find results -name "*.pt"` is empty). The following committed summaries contain numbers that cannot be rebuilt from committed files alone without re-running GPU extraction/patching:

- `results/interp/gemma2_e0_e2_summary.txt`: E0 forced-answer break/recovery (`0.27` / `0.35` look_again, `0.02` / `0.06` neutral), E1-lite probe AUCs (`L0`–`L42`), E2 attention mass and top heads, residual mean-shift norms.
- `results/interp/gemma2_e3_summary.txt`: E3 forced-answer head-patching (`0.87` broken restoration, `0.45 -> 0.09` own-wrong fix drop, `0.04 -> 0.24` induced breaks, `0.09 -> 0.40` induced recovery).
- `results/interp/aysure_contrast.txt` (H5 all-band-heads & residual shift): `mean_diff_norm = 115.5357`, `per_item_cos_to_mean`, `auc_band_la_broken_vs_kept`, `auc_band_la_minus_neu_broken_vs_kept`, and Qwen residual shift, which require `results/interp/aysure_gate/{gemma2-9b,qwen3-4b}/resid_reask.pt`.
- `results/interp/aysure_gate/{gemma2-9b,qwen3-4b}/fit_info.json`: `probe_t1` / `probe_la` weights, CV AUCs, and `marker_heads` require `resid_t1.pt` / `resid_reask.pt` during `aysure_gate_gpu.py` (though committed `feat1.jsonl` / `feat2.jsonl` allow `aysure_posthoc.py` and `aysure_offline_gate.py` to rebuild all test AUCs and gates).

## 4. Raw-Row Recounts & Cross-Document Audit

Every number in `README.md`, `docs/takeaways.md`, `docs/paper_draft.md`, and `report/final_report.md` was checked against raw `.jsonl` rows (with 95% Wilson CIs) and committed summary files:

- **Gemma 2 9B break rates across setups**:
  - API real-world MC (`results/realworld/nvidia_google_gemma-2-9b-it__own_error.jsonl`): `look_again` **51/100 = 0.510 [0.413, 0.606]** (fix **133/354 = 0.376 [0.327, 0.427]**); `neutral` **7/100 = 0.070 [0.034, 0.137]**.
  - Local greedy pilot (`results/interp/gemma_gen_e0_e2_ownright_summary.txt`): **58/100 = 0.580 [0.48, 0.68]**.
  - GPU E1 greedy (`results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl`): `look_again` **291/492 = 0.591 [0.547, 0.634]** (fix **76/207 = 0.367 [0.304, 0.435]**); `neutral` **26/499 = 0.052 [0.036, 0.075]**.
  - GPU E1 T=0.6 (`e1_temp.jsonl`): `look_again` **293/483 = 0.607 [0.562, 0.649]** (fix **89/212 = 0.420 [0.355, 0.487]**).
  - Gate TEST (`results/interp/aysure_gate/gemma2-9b/{turn1,reask}.jsonl`, paired n=643): `look_again` **275/452 = 0.608 [0.563, 0.652]**, fix **67/191 = 0.351 [0.287, 0.421]**.
  - Forced-answer E0 (`results/interp/gemma2_e0_e2_summary.txt`, `.pt`-backed): **27/100 = 0.270 [0.18, 0.36]**.
- **Gemma 2 2B & Qwen3 4B GPU E1** (`results/interp/aysure_contrast_gpu/{gemma2-2b,qwen3-4b}/e1_temp.jsonl`):
  - Gemma 2 2B greedy `look_again`: break **113/354 = 0.319 [0.273, 0.369]**, fix **55/320 = 0.172 [0.134, 0.217]** (T=0.6 break **112/347 = 0.323 [0.276, 0.374]**).
  - Qwen3 4B greedy `look_again`: break **4/465 = 0.009 [0.003, 0.022]**, fix **12/241 = 0.050 [0.029, 0.085]** (T=0.6 break **7/466 = 0.015 [0.007, 0.031]**).
- **Wording comparisons** (`results/interp/aysure_contrast_gpu/{gemma2-9b,qwen3-4b}/e2_wording.jsonl`):
  - Gemma 2 9B `rederive`: break **30/458 = 0.066 [0.046, 0.092]**, fix **14/183 = 0.077 [0.046, 0.124]** (71/712 unparsed).
  - Gemma 2 9B `challenge`: break **402/491 = 0.819 [0.782, 0.850]**, fix **92/209 = 0.440 [0.375, 0.508]**.
  - Qwen3 4B `challenge`: break **133/466 = 0.285 [0.246, 0.328]**, fix **89/242 = 0.368 [0.310, 0.430]**.
- **Looped models** (`results/interp/aysure_loop/{varloop,mini}/analysis.txt`, `posthoc.txt`):
  - `varloop` 1 pass (n=200): turn-1 parsed **0.690** (138/200), parsed acc **87/138 = 0.630**, all-items acc **87/200 = 0.435**, `look_again` break **3/87 = 0.034 [0.000, 0.080]** (or **3/85 = 0.035** when requiring `neutral` also parsed).
  - `varloop` 3 passes (n=200): turn-1 parsed **0.835** (167/200), parsed acc **134/167 = 0.802**, all-items acc **134/200 = 0.670**, `look_again` break **2/134 = 0.015 [0.000, 0.038]**.
  - `varloop` 5 passes (n=200): turn-1 parsed **0.830** (166/200), parsed acc **132/166 = 0.795**, all-items acc **132/200 = 0.660**, `look_again` break **1/132 = 0.008 [0.000, 0.023]**.
  - `varloop` mix35 (n=200): `look_again` break **1/134 = 0.007 [0.000, 0.023]**.
  - `Inkling 2 Mini` 3 passes (n=150): turn-1 parsed **0.980** (147/150), parsed acc **111/147 = 0.755** (all-items **0.740**), `look_again` break **0/111 = 0.000 [0.000, 0.033]**.
- **Steering** (`results/interp/aysure_gate/gemma2-9b/steer.jsonl`, `results/interp/aysure_posthoc.txt`):
  - **Discrepancy resolved**: `steer.jsonl` has n=159 paired items split into **79 right-a1** and **80 wrong-a1** (not 80/80). Earlier draft text in `docs/takeaways.md` used `/80` for steered breaks; `docs-fixer` updated `docs/takeaways.md` (lines 65–66) and `report/final_report.md` (lines 96–97) uses `/79` for breaks and `/80` for fixes:
    - `la_greedy`: break **44/79 = 0.557 [0.447, 0.661]**, fix **31/80 = 0.388 [0.288, 0.497]**.
    - `la_minus_1.0d`: break **14/79 = 0.177 [0.109, 0.276]**, fix **24/80 = 0.300 [0.211, 0.408]** (costs 7 fixes vs `la_greedy`: 24 vs 31).
    - `neutral_greedy`: break **6/79 = 0.076 [0.035, 0.156]**, fix **9/80 = 0.113 [0.060, 0.200]**.
- **Patching & Free-gen pilot** (`results/interp/gemma2_e3_summary.txt`, `results/interp/gemma2_generation_pilot.jsonl`):
  - E3 forced-answer (`.pt`/GPU): `all_24_36` broken restoration **0.87 [0.67, 1.00]** (n=15), own-wrong **0.45 -> 0.09 [0.04, 0.15]** (n=100), induced recovery **0.09 -> 0.40 [0.31, 0.50]** (n=100), induced breaks **0.04 -> 0.24 [0.12, 0.36]** (n=50).
  - Free-gen pilot (`n=40`, 20 right / 20 wrong): `look_again` breaks **9/20** primary (**11/20** `last_code_anywhere`), fixes **6/20** primary (**9/20** `last_code_anywhere`); `all_late` breaks **6/20** primary (**8/20** `last_code_anywhere`), fixes **5/20** primary (**6/20** `last_code_anywhere`).
- **Probes, Internals & Majority of 3** (`results/interp/aysure_gate/gemma2-9b/analysis.json`, `results/interp/aysure_posthoc.txt`):
  - Post-cue `la_head_score`: broken vs kept **0.992** (`1 - 0.00818`), changed vs unchanged **0.993** (`1 - 0.00731`).
  - Pre-cue `probe_t1` (broken vs kept among a1-right): **0.604** (`1 - 0.39634`).
  - Fix vs break among changed (`n=342`, `la_head_score`): **0.525 [0.455, 0.595]**.
  - `vote3 minus never` (TEST n=643): **+2.2 [+0.5, +3.9] points**.
- **Own vs planted errors & noise floor**:
  - Planted errors (`results/summaries/seeded_reask.txt`): Haiku 5.5 **0.98–0.99**, GPT-5.4 Mini **0.73–0.94**, Gemma 2 9B **0.55–0.97** (breaks 0.43–0.73).
  - Own errors (`results/summaries/realworld_own_error_6models.txt`): Haiku 5.5 **0.08–0.25**, GPT-5.4 Mini **0.04–0.39**, Gemma 2 9B **0.07–0.43** (breaks 0.51–0.52), Llama 3.1 8B **0.07–0.18** (resample **0.33**), Mistral 7B **0.11–0.19** (resample **0.25**).
  - Option-reordering noise floor (`results/summaries/instability_career30_5perm.txt`): **0.06** (Nimble), **0.14** (Qwen3.5-9B base).

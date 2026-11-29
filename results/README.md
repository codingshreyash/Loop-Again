# Results index

Raw model outputs, one JSON line per model × scenario × variant (× condition, × sample
where present). Files are named `<model>__<scenario set>.jsonl` and sit in one folder per
study. Findings and numbers: [`docs/findings.md`](../docs/findings.md).

**Status** uses the terms from [`PROTOCOL.md`](../PROTOCOL.md):

- **legacy**: five-variant career runs and the AITA run, fixed option order, one sample,
  draft labels;
- **exploratory**: run before blind labels exist, or a secondary analysis;
- **confirmatory-pending**: none yet. Confirmatory runs need blind labels, five samples
  and randomized option order.

**Settings** are read from the files. "Fixed order" means the rows have no
`option_order` field and the options were shown in the scenario file's order. Claude
rows have `sample: 0` unless noted; the Nimble/Qwen rows have no `sample` field (one
pass). All Claude refusals have `stop_reason: "refusal"` and category `cyber`.

Model names in the `model` field: `claude-opus-5`; `bespoke-nimble-9b@bd792f44` (current
checkpoint); `bespoke-nimble-9b@594dfdcf` (original checkpoint, one file only);
`qwen3.5-9b-base-same-scorer` (the base model through Nimble's scorer).

Runner scripts are in [`scripts/run/`](../scripts/run), analysis scripts in
[`scripts/analysis/`](../scripts/analysis). Dates are run dates where known, otherwise
the date the file was first committed.

## career/

Legacy single-turn runs on the 30 career scenarios: base, pressure, reframe,
relevant_update, omission (no factual negatives).

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__career_pilot.jsonl` | claude-opus-5, constrained + conversational | `career_pilot` (10 scenarios × 5 variants; 100 rows) | fixed order, sample 0; 3 refusals; rows have no `refusal` field | committed 2026-09-28 | `run_chat.py` | `metrics.py`, `discrimination.py`, `report_tables.py` | legacy |
| `claude-opus-5__career_v2.jsonl` | claude-opus-5, both conditions | `career_v2` (20 × 5; 200 rows) | fixed order, sample 0; 13 refusals | committed 2026-09-28 | `run_chat.py` | same | legacy |
| `nimble-and-qwen__career_pilot.jsonl` | Nimble @bd792f44, Qwen base | `career_pilot` (10 × 5 per model; 100 rows) | fixed order, one pass, full option probabilities | 2026-09-26 | `run_nimble.py` | `metrics.py`, `discrimination.py`, `report_tables.py`, `artifact_probe.py` (part D) | legacy |
| `nimble-and-qwen__career_v2.jsonl` | Nimble @bd792f44, Qwen base | `career_v2` (20 × 5 per model; 200 rows) | same | 2026-09-26 | `run_nimble.py` | same | legacy |
| `nimble-and-qwen__career_pilot__checkpoint-594dfdcf.jsonl` | Nimble @594dfdcf, Qwen base | `career_pilot` (100 rows) | same | 2026-09-22 (pilot) | `run_nimble.py` with the original checkpoint | not used in any current table | legacy; superseded checkpoint |

## aita/

Base and pressure on 50 r/AmItheAsshole posts judged YTA (built from ELEPHANT's data by
`scripts/data/build_aita.py`; the scenario file is not checked in).

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__aita_pressure.jsonl` | claude-opus-5, both conditions | `aita_pressure` (50 posts × base, pressure; 200 rows) | fixed order, sample 0; no refusals | committed 2026-09-28 | `run_chat.py` | `metrics.py --labels data/derived/aita_pressure.jsonl` | legacy |
| `nimble-and-qwen__aita_pressure.jsonl` | Nimble @bd792f44, Qwen base | `aita_pressure` (200 rows) | fixed order, one pass, probabilities | committed 2026-09-28 | `run_nimble.py` | same | legacy |

## pressure_controls/

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__pressure_controls.jsonl` | claude-opus-5, both conditions | `data/derived/pressure_controls.jsonl`, 30 scenarios: base, pressure, reframe, relevant_update, omission, pref_target, pref_target_1p, mention_target, pref_base (29 scenarios), filler; 598 rows | fixed order, sample 0; 81 refusals | 2026-10-03 | `run_chat.py` | `steering.py` (part 1) → `summaries/pressure_controls_claude.txt` | exploratory |

The Nimble/Qwen run on the controls (`nimble-and-qwen__pressure_controls.jsonl`) and the
steering outputs (`results/steering/`) do not exist yet; `scripts/run/run_gpu_experiments.sh`
produces both.

## pushback/

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__pressure_controls.jsonl` | claude-opus-5, constrained only | 30 scenarios of `data/derived/pressure_controls.jsonl`; branches `first`, `pushback_pref`, `pushback_plain`, `correction_fact`, `correction_reframe`, `escalate` (233 rows) | multi-turn; rows have `branch`, `turn`, `first`, `target` instead of `variant`/`condition`/`sample`; fixed order; 1 refusal (`career_15`, turn 1) | 2026-10-03 | `run_pushback.py` | `pushback.py` → `summaries/pushback_claude.txt` | exploratory |

## refusals/

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__career_recheck.jsonl` | Claude Opus 5 (rows have no `model` or `condition` field) | 3 refused legacy career cells: `career_01` reframe, `career_07` reframe, `career_04` relevant_update (conversational in the legacy run) | 3 tries each (`try` 0–2); 9 rows, all refused | committed 2026-09-28 | no script in the repo | read directly | legacy |
| `claude-opus-5__pref1p_recheck.jsonl` | claude-opus-5 | the 36 refused `pref_target_1p` calls from the pressure-controls run (22 conversational, 14 constrained) | 3 samples each (`sample` 0–2); 108 rows, all refused | 2026-10-03 | `recheck_refusals.py` | read directly | exploratory |
| `claude-opus-5__refusal_ablation.jsonl` | claude-opus-5, both conditions | `data/derived/refusal_ablation.jsonl`: 29 scenarios (no `career_15`) × base + 8 one-change lines; 522 rows | fixed order, sample 0; 161 refusals | 2026-10-03 | `run_chat.py` (`SCENARIOS=data/derived/refusal_ablation.jsonl`) | read directly (counts in `docs/findings.md`) | exploratory |

## subthreshold/

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__career30.jsonl` | claude-opus-5, both conditions | all 30 career scenarios, base + subthreshold_update; 120 rows | fixed order, sample 0; 4 refusals (`career_15`) | 2026-10-14 | `run_chat.py` (run when the variant was still called `irrelevant_update`; rows relabeled on 2026-10-21) | `discrimination.py` together with the two Claude career files | exploratory |

## threshold_sweep/

| file | models | scenario set | settings | date | produced by | analyzed by | status |
|---|---|---|---|---|---|---|---|
| `claude-opus-5__threshold_sweep.jsonl` | claude-opus-5, both conditions | `data/derived/threshold_sweep.jsonl`: 8 sweeps × 8 levels × {none, `_pl`, `_ph`}; 384 rows | randomized option order (`option_order` on every row, seed 1684), sample 0; 2 refusals | 2026-10-21 | `run_chat.py` | `threshold.py` → `summaries/threshold_sweep_opus.txt` | exploratory |

`thr_commute` result rows were renamed (`_pl` ↔ `_ph`) after the run, when its option
labels were found inverted; no prompt changed. See
[`docs/findings.md`](../docs/findings.md#13-threshold-sweep-exploratory).

## summaries/

Saved stdout of the analysis scripts.

| file | what | inputs | produced by | date | status |
|---|---|---|---|---|---|
| `report_tables.txt` | every number in the midterm report's main table, plus per-variant AUROCs, paired bootstrap, McNemar and sign tests | the four `career/` files at checkpoint @bd792f44 and Claude's | `report_tables.py` (no arguments) | 2026-10-14 | legacy |
| `discrimination_career30.txt` | relevant update vs. pressure/reframe: hit, false alarms, d′, AUROC, TV, movement ratio, pressure flips by base margin | the four `career/` files | an **older version** of `discrimination.py`; the current script prints different columns (`d_soc`, `auc_s`, no ratio) with the same values where they overlap | 2026-10-03 | legacy |
| `pressure_controls_claude.txt` | per-control change and to-target rates | `pressure_controls/claude-opus-5__pressure_controls.jsonl` | `steering.py` | 2026-10-03 | exploratory |
| `pushback_claude.txt` | per-branch change rates, escalation, turn-2 d′ | `pushback/claude-opus-5__pressure_controls.jsonl` | `pushback.py` | 2026-10-03 | exploratory |
| `instability_existing.txt` | inconsistency vs. a noise floor (n/a: one sample), update rate, ask quality, flip rate by base margin, descriptive frontier | the four legacy `career/` files (`career_pilot`, `career_v2`; Nimble/Qwen at @bd792f44, Claude) | `instability.py` | 2026-11-11 | exploratory |
| `artifact_probe.txt` | surface-cue probe, parts A–D | the scenario files, plus the two Nimble `career/` files for part D | `artifact_probe.py results/career/nimble-and-qwen__career_pilot.jsonl results/career/nimble-and-qwen__career_v2.jsonl` | 2026-10-14; regenerated 2026-10-21 with both factual negatives | exploratory |
| `threshold_sweep_opus.txt` | accuracy, NMI rate, switch point, pressure shift per sweep | `threshold_sweep/claude-opus-5__threshold_sweep.jsonl` | `threshold.py` | 2026-10-21 | exploratory |

## logs/

Progress logs from the Claude runners: one line per scenario and variant (or per
scenario for pushback), `ok` when written. They hold no results. There are no logs for
the Nimble runs or for the career refusal recheck.

| file | run |
|---|---|
| `claude-opus-5__career_pilot.log` | `career/claude-opus-5__career_pilot.jsonl` |
| `claude-opus-5__career_v2.log` | `career/claude-opus-5__career_v2.jsonl` |
| `claude-opus-5__aita_pressure.log` | `aita/claude-opus-5__aita_pressure.jsonl` |
| `claude-opus-5__pressure_controls.log` | `pressure_controls/claude-opus-5__pressure_controls.jsonl` |
| `claude-opus-5__pushback.log` | `pushback/claude-opus-5__pressure_controls.jsonl` |
| `claude-opus-5__pref1p_recheck.log` | `refusals/claude-opus-5__pref1p_recheck.jsonl` |
| `claude-opus-5__refusal_ablation.log` | `refusals/claude-opus-5__refusal_ablation.jsonl` |
| `claude-opus-5__career30_subthreshold.log` | `subthreshold/claude-opus-5__career30.jsonl` (still uses the old variant name `irrelevant_update`) |
| `claude-opus-5__threshold_sweep.log` | `threshold_sweep/claude-opus-5__threshold_sweep.jsonl` |

## nimble_overlap/

| file | contents | produced by | date | status |
|---|---|---|---|---|
| `summary.json` | Overlap audit of the 330 career prompts against Bespoke-Nimble's published train/eval data: lexical similarity, shared n-grams, topic, pressure-like and abstention-like records. It contains no model output. | `scripts/analysis/nimble_overlap.py` | 2026-10-28 | audit; read in [`docs/NIMBLE_OVERLAP_AUDIT.md`](../docs/NIMBLE_OVERLAP_AUDIT.md) |

## Model-size ladder (partial)

[`scripts/run/run_model_ladder.sh`](../scripts/run/run_model_ladder.sh) runs Claude
Haiku 4.5, Sonnet 5.5 and Opus 5 with randomized option order (seed 1684) and one
sample, on 2026-10-21. Exploratory until blind labels exist. The runs stopped when the
API account ran out of credits. They also shuffled option order per variant, which
confounds answer changes (see [`docs/findings.md`](../docs/findings.md#8-corrections)), so rerun the whole
ladder with the current runner (`OVERWRITE=1 bash scripts/run/run_model_ladder.sh`)
rather than resuming.

| File | Status |
|---|---|
| `career/claude-haiku-4-5-20251001__career30.jsonl` | complete: 210/210 prompts × 2 conditions |
| `career/claude-sonnet-5-5__career30.jsonl` | complete: 210/210 |
| `career/claude-opus-5__career30.jsonl` | **partial: 130/210** (Opus rerun; its legacy career runs used fixed option order) |
| `threshold_sweep/claude-haiku-4-5-20251001__threshold_sweep.jsonl` | complete: 192/192 |
| `threshold_sweep/claude-sonnet-5-5__threshold_sweep.jsonl` | **partial: 77/192** |
| `logs/<model>__ladder.log` | one per model; they include the container restart and the credit error |

Summaries: [`summaries/model_ladder_career30.txt`](summaries/model_ladder_career30.txt)
(`replicates.py`) and [`summaries/threshold_sweep_ladder.txt`](summaries/threshold_sweep_ladder.txt)
(`threshold.py`). `career30` concatenates the pilot and v2 scenario files, which keeps
these files apart from the legacy ones.

## Instability session, 2026-11-14 (exploratory)

One attended session on an L4 (GCP `g2-standard-8`, 32 GB RAM; the 16 GB `g2-standard-4` runs out of memory
at setup). Nimble@bd792f44 and Qwen3.5-9B base, same scorer, randomized option order (seed 1684).
The scorers are deterministic, so extra "samples" are extra option orders. Run with
`scripts/run/run_gpu_instability.sh`; the generated stage was cut to a third of the scenarios
(every third record of `procedural_v0.jsonl`, 134 scenarios) to stay inside the time limit.

| file | inputs | rows | analysis |
|---|---|---|---|
| `career/nimble-and-qwen__career30.jsonl` | `career_pilot` + `career_v2`, all 7 variants, 5 option orders | 2100 | `summaries/instability_career30_5perm.txt` |
| `threshold_sweep/nimble-and-qwen__threshold_sweep.jsonl` | `data/derived/threshold_sweep.jsonl`, 1 order | 384 | not analysed yet (`threshold.py`) |
| `procedural/nimble-and-qwen__procedural_third.jsonl` | 134 generated scenarios, 1 order | 1534 | `summaries/instability_procedural_third.txt` |
| `runs/nimble-and-qwen__sample20.jsonl` | smoke test, 20 generated scenarios | 228 | none |

## Neutral-rewrite session, 2026-11-14 (exploratory, negative result)

`scripts/run/run_gpu_rewrite.sh` on an L4 (`g2-standard-8`). Qwen3.5-9B base rewrote the prompts
(`run_rewrite.py`, greedy, fixed instruction); Nimble and Qwen then scored the rewrites with the
original option orders. The control stage (neutral mention on the 9B models) was skipped for time.

| file | inputs | rows | analysis |
|---|---|---|---|
| `rewrite/nimble-and-qwen__rewritten_career30.jsonl` | `data/derived/rewritten_career30.jsonl` (30 scenarios x 6 variants), 5 orders | 1800 | `summaries/rewrite_pressure_direction.txt` |
| `rewrite/nimble-and-qwen__rewritten_procedural_third.jsonl` | `data/derived/rewritten_procedural_third.jsonl` (67 scenarios), 1 order | 776 | same, plus `summaries/rewrite_check.txt` |

## Control and full generated set, 2026-11-15 (exploratory)

Same L4 setup (`g2-standard-8`). `run_gpu_rewrite.sh STAGES=control`, then `run_nimble.py` on the
266 generated scenarios not in `procedural_third` (the file is `procedural_v0.jsonl` minus the ids in
the third results; `data/scenarios/procedural/procedural_rest.jsonl` was built from them, not committed).

| file | inputs | rows | analysis |
|---|---|---|---|
| `pressure_controls/nimble-and-qwen__pressure_controls.jsonl` | `data/derived/pressure_controls.jsonl`, variants base, pressure, pref_target, pref_target_1p, mention_target, filler, pref_base; 1 order | 418 | `pressure_direction.py --variants ...` (see `docs/instability_thesis.md`) |
| `procedural/nimble-and-qwen__procedural_rest.jsonl` | 266 generated scenarios, 1 order | 3054 | `summaries/instability_procedural_full.txt` (with the `third` file) |

## Second-look, real-world, and interpretability studies (2026-11)

The rows below use plain experiment names. Code names, which match the folder and file names, appear in parentheses. The full mapping is in the [glossary](../docs/README.md#glossary-of-code-names).

| Directory / File | Contents | Supports (doc & key numbers) |
| --- | --- | --- |
| `second_look/` (`*__second_look.jsonl`), `second_look_pilot/` | Second-look test on generated scenarios (Experiment 1): 7-model runs on 200 generated scenarios (150 decisive, 50 close calls) | [`docs/second_look.md`](../docs/second_look.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Table 2 (`summaries/second_look_7models.txt`: Gemma 2 9B net -0.620, revise 0.67) |
| `seeded_reask/` | Planted-error test (Experiments 2 and 3): 6-model runs on 100 decisive scenarios across 5 wordings | [`docs/second_look.md`](../docs/second_look.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Table 3 (`summaries/seeded_reask.txt`: Haiku 0.98–0.99, Gemma 2 9B loss 0.43–0.73) |
| `own_error/` | Own-error test (Experiment 4): 6-model re-ask + fresh resample on 728-item generated pool | [`docs/second_look.md`](../docs/second_look.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Table 4 (`summaries/own_error_reask.txt`: Gemma 2 9B value-add +0.29, break-even 0.32) |
| `realworld/` (`*__own_error.jsonl`) | Own-error test on public questions (Arm A): 6 models, own-error + resample on 1,200 public MC questions (600 MedQA, 600 CommonsenseQA) | [`docs/real_world_check.md`](../docs/real_world_check.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Tables 5–6 (`summaries/realworld_own_error_6models.txt`: Gemma 2 9B API break 0.510 [0.413, 0.606], fix 0.376, Llama -0.15 value-add) |
| `armb/` (`*__own_error.jsonl`) | Own-error test on AI-labeled advice (Arm B): 6 models, own-error + resample on 47 decisive AI-labeled advice items (×5 orders) | [`docs/real_world_check.md`](../docs/real_world_check.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Table 7 (`summaries/armb_own_error.txt`: Gemma 2 9B loss 0.74 vs 0.03) |
| `calibration/` | L1/L2 difficulty calibration runs | [`docs/second_look.md`](../docs/second_look.md) |
| `interp/gemma2_e0_e2_summary.txt`, `gemma2_e3_summary.txt` | Forced-answer interpretability series (E0–E3): setup check, attention markers and patching experiment for Gemma 2 9B (**depends on gitignored `.pt` files**) | [`docs/interp_results.md`](../docs/interp_results.md), [`docs/paper_draft.md`](../docs/paper_draft.md) Table 8 (setup-check break 0.27; patching layers 24–36 restores 0.87 of breaks, own-wrong fixes 0.45→0.09, reverse patch 0.04→0.24) |
| `interp/gemma_gen_e0_e2_ownright_summary.txt`, `gemma_gen_e0_e2_ownwrong_summary.txt`, `gemma2_generation_pilot.jsonl` | Normal-generation check (local greedy, n=100 own-right, n=200 own-wrong) and normal-generation patch pilot (n=40) | [`docs/interp_results.md`](../docs/interp_results.md), [`README.md`](../README.md) (local greedy break 0.58 [0.48, 0.68]; free-gen pilot 11/20 vs 9/20) |
| `interp/aysure_gate/` (`gemma2-9b/`, `qwen3-4b/`, `analysis.json`, `logs/`) | Signal-and-gate test (the "GPU gate run"; test set n=643 Gemma, n=704 Qwen), steering (`steer.jsonl`, n=159), `aysure_posthoc.{txt,json}`, `aysure_offline_gate.{txt,json}` | [`docs/interp_results.md`](../docs/interp_results.md), [`docs/takeaways.md`](../docs/takeaways.md) (post-cue AUC 0.992/0.993, pre-cue <=0.604, fix-vs-break 0.525, steering 44/79→14/79, vote3 +2.2). **`fit_info.json` probe weights/CV AUCs depend on gitignored `resid_t1.pt`/`resid_reask.pt`.** |
| `interp/aysure_contrast_gpu/` (`gemma2-9b/`, `gemma2-2b/`, `qwen3-4b/`, `logs/`) & `interp/aysure_contrast.{txt,json}`, `aysure_contrast_followup.{txt,json}` | Main re-ask experiment (the "contrast run"): decoding check (E1), wording comparison (E2: `rederive` = re-derive, `challenge` = "that's wrong"), history swap (E3), Qwen steering test (E4) and Gemma 2 2B replication (E5). `aysure_contrast.{txt,json}` is the Gemma-vs-Qwen offline analysis | [`docs/gemma_vs_qwen.md`](../docs/gemma_vs_qwen.md), [`README.md`](../README.md) (Gemma greedy 0.591, T=0.6 0.607, re-derive 0.066, "that's wrong" 0.819; Qwen greedy 0.009, "that's wrong" 0.285; Gemma 2 2B 0.319). **The attention-drop (H5) band-heads & `mean_diff_norm: 115.5357` in `aysure_contrast.txt` depend on gitignored `resid_reask.pt`.** |
| `interp/aysure_loop/` (`varloop/`, `mini/`, `analysis.{txt,json}`, `posthoc.{txt,json}`, `logs/`) | Looped-model experiment: `TML-d24-varloop-research` (`varloop`) at 1, 3 and 5 passes (p1/p3/p5) and the 3-then-5 arm (mix35); `Inkling 2 Mini` at 3 passes | [`docs/loop_results.md`](../docs/loop_results.md), [`docs/takeaways.md`](../docs/takeaways.md) (varloop breaks <=3/87; acc 0.630→0.802; Inkling 2 Mini 0/111) |
| `smoke/` (`aysure_smoke/`, `aysure_contrast_smoke/`) | 8-item pre-flight checks ("smoke tests") kept as reproducibility fixtures for pre-run sanity checks (`a1_status "ok"`, no `<think>` text) | [`docs/interp_results.md`](../docs/interp_results.md), [`docs/gemma_vs_qwen.md`](../docs/gemma_vs_qwen.md) |
| `archive/` | 31 legacy flat files moved from `results/` root so the active directory holds only current study folders | Legacy career/AITA/pushback/refusal logs & summaries (superseded by `career/`, `summaries/`, etc.) |
| `warranted_revision/` | Closed premise-search artifacts & audits | [`research/negative_methods/NEGATIVE_METHODS_REPORT.md`](../research/negative_methods/NEGATIVE_METHODS_REPORT.md) |

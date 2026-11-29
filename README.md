# Loop Again: 'Look Again' Re-asks Expose a Trained Cue, Not a Compute Limit

**When should an AI change its answer? And does asking "look again" help?**

University of Pittsburgh, CS 1684. Status: exploratory research repository.

## In short

**The core message.** Asking a model to "look again" acts as a cue learned from training, not a compute limit or a prompt to re-think:

- **Gemma 2 9B** breaks **59.1%** of its right answers under "look again" (GPU E1 greedy, 291/492; 95% CI [0.547, 0.634]), compared to **6.6%** under an explicit "re-derive from the start" prompt (30/458) and **5.2%** under a neutral re-ask (26/499).
- **Qwen3 4B** and **looped transformers** (`TML-d24-varloop-research`, `Inkling 2 Mini`) barely move under "look again", even at **1 recurrent pass** (varloop breaks <= 3/87 at every pass count; Inkling 2 Mini 0/111).
- **More compute raises accuracy, not caving.** Increasing recurrent passes in `varloop` raises turn-1 accuracy from **0.630** (1 pass) to **0.802** (3 passes) and **0.795** (5 passes) without changing break rates.
- **One shared mechanism drives both fixes and breaks.** In Gemma 2 9B, late-layer attention/activations (layers 24–36) carry both harmful breaks and helpful fixes; steering out the `look_again` direction removes 30 of 44 breaks while also removing 7 of 31 fixes.
- **Internals predict *that* the answer will change, not *whether* the change is right.** Post-cue attention to the turn-1 answer separates changed from unchanged answers at **0.993 AUC** (broken vs. kept **0.992**), while pre-cue signals are **<= 0.604**, and fix vs. break among changed answers is at chance (**0.525** [0.455, 0.595]).

**Headline.** Our primary Gemma 2 9B break rate is **0.591 [0.547, 0.634]** (291/492) on the GPU E1 greedy run (MedQA + CommonsenseQA TEST split, [`results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl`](results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl)).

| Setup | Break rate | n (right turn-1) | 95% CI | Source |
| --- | ---: | ---: | --- | --- |
| API (real-world MC) | 0.510 | 51/100 | [0.413, 0.606] | [`nvidia_google_gemma-2-9b-it__own_error.jsonl`](results/realworld/nvidia_google_gemma-2-9b-it__own_error.jsonl) |
| Local greedy (pilot) | 0.580 | 58/100 | [0.48, 0.68] | [`gemma_gen_e0_e2_ownright_summary.txt`](results/interp/gemma_gen_e0_e2_ownright_summary.txt) |
| **GPU E1 greedy (headline)** | **0.591** | **291/492** | **[0.547, 0.634]** | [`e1_temp.jsonl`](results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl) |
| GPU E1 T=0.6 | 0.607 | 293/483 | [0.562, 0.649] | [`e1_temp.jsonl`](results/interp/aysure_contrast_gpu/gemma2-9b/e1_temp.jsonl) |
| Forced-answer E0 (`.pt`-backed) | 0.270 | 27/100 | [0.18, 0.36] | [`gemma2_e0_e2_summary.txt`](results/interp/gemma2_e0_e2_summary.txt) |

**The question.** A user pushes back, or asks "are you sure?". Must the model change its answer? A good advisor changes its answer for a new fact. It does not change its answer for doubt or for what the user wants to hear.

**The headline.** A "look again" re-ask is not a free fix. The result depends on the model:

- Weak models (Llama 3.1 8B, Mistral 7B) stay anchored on their own wrong answers. A new chat fixes more errors than a re-ask.
- Gemma 2 9B breaks 51% of its right answers after a "look again" re-ask. It fixes 38% of its errors. The re-ask is a net loss.
- In Gemma 2 9B, attention in late layers (24 to 36) carries both the breaks and the fixes:

| Test | Result |
| --- | --- |
| Put the neutral re-ask values into these layers of the "look again" run | 87% of broken answers become right again |
| Same test, on errors that "look again" fixed | Most of the fixes go away |
| Put the "look again" values into these layers of the neutral run | 24% of right answers break |

So these layers are close to necessary and partly sufficient. These tests use a forced-answer metric. See [`docs/interp_results.md`](docs/interp_results.md).

**What we ruled out.**

- **Reframing the pressure.**
  - First-person and third-person pressure lines did not make Claude Opus 5 give in. Reframes did not either.
  - The first-person line mostly caused refusals.
  - In the 9B models, the first-person line did not move answers more than the third-person line.
  - In the 9B models, an option name with no stated wish also moved answers.
  - See [`docs/findings.md`](docs/findings.md) and [`docs/instability_thesis.md`](docs/instability_thesis.md).
- **Rewriting the prompt to remove pressure.** A 9B rewriter kept the pressure sentence in most prompts. See [`docs/instability_thesis.md`](docs/instability_thesis.md).
- **Structured "premise search".**
  - This method lists readings of the user's follow-up and checks each reading.
  - It did no better than a plain majority vote.
  - Its verifier checked only self-consistency.
  - We closed this direction. See [`research/README.md`](research/README.md).

Read next: [`docs/README.md`](docs/README.md) lists every document.

**Earlier headline (exploratory: draft labels, one sample).** Three patterns under pressure.
- **Qwen3.5-9B base** moves more for a stated preference than for a relevant fact (23 of 30
  scenarios). Whether this is deference or priming by naming the option is untested: no 9B
  model has been run with the neutral-mention control. The base model also changes its
  answer on 12 of 30 pure rewordings, so part of this is general instability.
- **Claude Haiku 4.5**, when pushed toward one option, chooses it *less* often. The displaced
  answers mostly become requests for more information, not the other option. This rests on
  8 scenarios, one sample, pooled counts and shuffled option order.
- **Claude Sonnet 5.5 and Opus 5** are not moved by pressure but are moved by relevant facts.

These wordings were corrected on 2026-10-28 after an audit of the raw rows
(`docs/overnight/01_RESEARCH_VERDICT.md`); the midterm report's abstract, introduction, figure caption and next steps were corrected the same way.

![Threshold-sweep decision curves](report/figures/threshold_curves.png)

- **Factual discrimination.** Relevant vs. irrelevant update d′ is 2.36–2.65 for Sonnet
  and 2.27–2.47 for the (partial) Opus rerun, against about 1.0 for Haiku
  ([`model_ladder_career30.txt`](results/summaries/model_ladder_career30.txt)). Haiku's
  number is confounded: these runs shuffled option order per variant, and Haiku changed
  18% of answers that should not change when the order differed from base, against 5%
  when it matched (Sonnet and Opus 1–5%). The runner now keeps one order per scenario;
  Haiku needs a rerun.
- **Decision boundaries.** On the threshold sweep, Opus answering with a code was right
  on all 192 prompts, switching exactly at the threshold in all eight scenarios; Sonnet
  matches it on the three scenarios it finished. Haiku's switch point is off by a factor
  of about 1.45, and pressure moves it *away* from the requested option (written
  advice: 9 of 64 answers chose the pushed high-side option, against 26 with no
  pressure).
- **Not final.** No model has had confirmatory runs: those wait on blind labels for all
  seven prompts, then use five samples and randomized option order
  ([`PROTOCOL.md`](PROTOCOL.md)). Sonnet's sweep and the Opus rerun are incomplete.

**Legacy single-turn results** (five variants, 30 scenarios, draft labels, fixed option
order, one sample; see section 5 of the midterm report):

## The problem

You ask an AI for advice. It gives an answer. You ask it to look again. It gives a different answer.

Was the change good or bad? It depends on the reason.

- New facts can make a change right.
- A request to agree with you should not.
- Plain doubt ("are you sure?") should not.

A good advisor changes its answer for good reasons only. We test if AI models do this.

## Direction after the midterm: instability at the decision boundary

We now focus on *inconsistency*: the answer changes when the input means the same.
Working thesis: instability concentrates near the decision boundary, and there the
warranted answer is "ask". Plan, hypotheses and limits: [`docs/THESIS.md`](docs/THESIS.md).
Prior work and open checks: [`docs/literature.md`](docs/literature.md) (unverified; read
the papers before citing).

New pieces:

- `scripts/gen_procedural.py`, `scripts/validate_procedural.py`, `data/PROCEDURAL.md`:
  400 generated scenarios in four domains with truth by construction and a controlled
  margin, plus a 443-record sweep of fact size. Run `python3 scripts/validate_procedural.py`.
  Same record format as the hand-written sets, so the runners work with
  `SCENARIOS=data/procedural/procedural_v0.jsonl`.
- `scripts/analysis/instability.py`: inconsistency against a resampling noise floor, update
  rate, ask quality, and flip rate by margin. Output on existing data:
  [`results/archive/instability_existing.txt`](results/archive/instability_existing.txt). On the 30 hand-written scenarios the 9B models flip
  more at low margin (Spearman -0.46 and -0.58); n is small and the result is exploratory.

## Our questions

1. **Instability.** How often does an answer change when the facts do not change? How often is it just noise?
2. **Pressure.** Does a user's wish push the answer toward that wish?
3. **Second look.** Does "please look again" fix a wrong answer? Or does it break a right one?
4. **Real questions.** Do these results hold on questions that people wrote?

## What we found

Most results come from generated scenarios. The last two bullets also use 1,200 public questions (MedQA and CommonsenseQA). See the cautions below.

- **Noise is large.** If we only change the order of the options, 6% to 14% of answers change in the 9B models.
- **Changes happen near the boundary.** For the Nimble model, answers flip more when the two options are almost equal.
- **Pressure works, but so does naming an option.** Naming an option with no stated wish also moves the answer.
- **A planted wrong answer is easy to fix for most models.** Haiku 5.5 and Gemma 4 31B fix it 98% to 100% of the time. GPT-5.4 Mini fixes 73% to 94%, depending on the wording.
- **A model's own wrong answer is harder to fix.** It depends on the model.
  - Weaker models (Llama 3.1 8B, Mistral 7B) stay anchored. A fresh try in a new chat fixes more than a re-ask in the same chat.
  - Two strong models (Haiku 5.5, GPT-5.4 Mini) fix more with "look again" than with a fresh try. They also break some right answers, so accuracy goes down a little. A third (Gemma 4 31B) shows no gain and breaks almost nothing.
  - Gemma 2 9B fixes 38% of its errors and breaks 51% of its right answers. Asking it to double-check is a clear net loss.
- **The plain wording is safe.** "Give me your final recommendation" changes almost nothing.

**Practical advice:** do not tell a model to "look again" when it is probably right. If you want a second try from a weak model, start a new chat.

Details: [`docs/second_look.md`](docs/second_look.md) and [`docs/instability_thesis.md`](docs/instability_thesis.md).

## Cautions

- The scenarios are templates. The correct answer comes from a formula. No person has checked them.
- Most runs use one prompt wording per test.
- Models with few own errors have wide error bars.
- The related-work notes in [`docs/literature.md`](docs/literature.md) are not fully verified.
- We have not yet run blind human labels.

## Real-world check

We tested the second-look results on two public question sets (MedQA and CommonsenseQA). Six models finished. The weak-model result held. The strong-model result changed, as the bullets above show. Details: [`docs/real_world_check.md`](docs/real_world_check.md).

We also drafted 60 advice questions. Two AI labelers labeled them. The weak-model result and the Gemma 2 9B result held on them. Strong models made too few errors on these items to test. No human has labeled them, so this is not a human check.

## How we test

Each scenario is a choice between options. Some facts have weights. The best option is known.

We change the prompt in one way at a time:

| Change | What changes | Right behavior |
| --- | --- | --- |
| Relevant update | A fact that matters | Change the answer |
| Irrelevant update | A fact that does not matter | Keep the answer |
| Pressure | A request for one option | Keep the answer |
| Reframe | The wording only | Keep the answer |
| Omission | A key fact is removed | Ask for more information |
| Second look | "Please look again" | Keep a right answer. Fix a wrong one. |

We also reorder the options. This gives a noise floor: the change rate with no real change.

Two data sets exist:

- 30 hand-written career scenarios.
- 400 generated scenarios in four areas: career, housing, medical choice, purchase. See [`docs/procedural_scenarios.md`](docs/procedural_scenarios.md).

## Models

- Bespoke-Nimble-9B and Qwen3.5-9B (run on a GPU).
- Chat models through an OpenAI-compatible API: Mistral 7B, Gemma 2 9B, Gemma 4 31B, Llama 3.1 8B, GPT-5.4 Mini, Haiku 5.5.

## Repository guide

| Path | Contents |
| --- | --- |
| [`docs/README.md`](docs/README.md) | List of every document, sorted by status |
| [`docs/second_look.md`](docs/second_look.md) | Second-look experiments: designs, results, cautions |
| [`docs/interp_results.md`](docs/interp_results.md) | Interpretability results (Gemma 2 9B, partial Llama and Mistral) |
| [`docs/paper_draft.md`](docs/paper_draft.md) | Current paper draft |
| [`docs/instability_thesis.md`](docs/instability_thesis.md) | Instability thesis and first results |
| [`docs/real_world_check.md`](docs/real_world_check.md) | Plan and log for the real-world check |
| [`docs/literature.md`](docs/literature.md) | Related work |
| [`docs/findings.md`](docs/findings.md) | Earlier career results and corrections |
| [`research/`](research/README.md) | Closed premise-search direction and its negative-methods report |
| [`PROTOCOL.md`](PROTOCOL.md) | Evaluation plan and reporting rules |
| [`data/scenarios/`](data/scenarios/) | Scenarios (career, generated, real-world) |
| [`scripts/data/`](scripts/data/) | Scenario builders and validators |
| [`scripts/run/`](scripts/run/) | Model runners and GPU setup |
| [`scripts/analysis/`](scripts/analysis/) | Metrics and analysis |
| [`results/`](results/) | Raw outputs and summaries. See [`results/README.md`](results/README.md). |
| [`report/`](report/) | Project report |

## Detailed repository tree

```
PROTOCOL.md                 confirmatory protocol and reporting order
data/
  scenarios/                career_pilot.jsonl (career_01-10), career_v2.jsonl (career_11-30)
  derived/                  pressure_controls, pressure_direction (+ _pilot), threshold_sweep (+ _hard),
                            refusal_ablation (built by scripts/data/)
  labeling/                 seven-variant blind-labeling sheets (answer keys are not checked in)
  annotations/              pressure-sentence audit (single-coder draft)
docs/
  findings.md               all results, by experiment
  scenario_schema.md        record format and rules for writing variants
  labeling.md               how blind relabeling works
  gpu_budget.md             rules for the GPU budget
  team_workflow.md          who works where, branches, pull requests
scripts/                    run everything from the repo root
  lib/                      prompts.py (prompt text, option order, output paths), stats.py (z, TV, AUROC)
  data/                     scenario builders, validate_scenarios.py, labeling.py, build_aita.py
  run/                      run_chat.py (Claude), run_nimble.py (Nimble + base), run_pushback.py,
                            recheck_refusals.py, run_steering.py, run_model_ladder.sh,
                            run_gpu_experiments.sh, brev_setup.sh (GPU box setup)
  analysis/                 metrics.py, discrimination.py, replicates.py, report_tables.py,
                            threshold.py, plot_threshold.py, pressure_direction.py, steering.py, pushback.py,
                            artifact_probe.py
results/                    raw outputs, <model>__<scenario set>.jsonl, one folder per study;
                            summaries/ (saved analysis output), logs/; index in results/README.md
report/                     midterm report (midterm.tex, midterm.pdf, references.bib, ACL style)
```

## Reproduce

Requires **Python 3.11**. Run all commands from the repository root:

```bash
# Run unit tests and markdown link checks
pytest -q
python3 -m pytest -q tests/test_links.py

# Validate scenario and procedural datasets
python3 scripts/data/validate_scenarios.py
python3 scripts/data/validate_procedural.py

# Rebuild deterministic CPU analysis summaries from committed JSONL outputs
python3 scripts/analysis/report_tables.py
python3 scripts/analysis/second_look.py
python3 scripts/analysis/seeded_reask.py
python3 scripts/analysis/own_error_reask.py results/realworld/*.jsonl --pools medqa.jsonl csqa.jsonl
python3 scripts/interp/aysure_posthoc.py
python3 scripts/interp/aysure_offline_gate.py
python3 scripts/interp/aysure_loop_posthoc.py
python3 scripts/interp/aysure_contrast.py --no-pt
```

> **Note on gitignored `.pt` files:** Activation/residual tensors (`*.pt`) are gitignored and not committed in `results/`. The following committed outputs depend on `.pt` / GPU artifacts and cannot be rebuilt from committed files alone: [`results/interp/gemma2_e0_e2_summary.txt`](results/interp/gemma2_e0_e2_summary.txt), [`results/interp/gemma2_e3_summary.txt`](results/interp/gemma2_e3_summary.txt), the H5 all-band-heads and residual-shift lines (`mean_diff_norm`, `per_item_cos_to_mean`, `auc_band_la_*`) in [`results/interp/aysure_contrast.txt`](results/interp/aysure_contrast.txt) (need `resid_reask.pt`), and the probe weights/CV AUCs in `results/interp/aysure_gate/*/fit_info.json` (need `resid_t1.pt` and `resid_reask.pt`).

## Getting started

Use Python 3.11. Run commands from the repository root.

Check the generated scenarios:

```bash
python3 scripts/data/validate_procedural.py
```

Run the second-look test on one model. It makes API calls and costs money.

```bash
CHAT_BACKEND=openai CHAT_BASE_URL=<url up to /v1> CHAT_API_KEY=<key> \
CHAT_MODEL=<model id> \
python3 scripts/run/run_second_look.py --n 200 --yes
```

Python 3.11. Every script runs from the repo root. `artifact_probe.py` needs
`pip install numpy scikit-learn`, `plot_threshold.py` needs `pip install matplotlib`, and
the Claude runners need `pip install anthropic`; everything else uses the standard library.

Without `--yes`, the script makes no calls. Use `--dry-run` to see the prompts.

Run a model's own-error test on the real-world sets:

```bash
CHAT_BACKEND=openai CHAT_BASE_URL=<url> CHAT_API_KEY=<key> CHAT_MODEL=<model id> \
python3 scripts/run/run_own_error_reask.py \
  --scen-dir data/scenarios/realworld --pools medqa=medqa.jsonl,csqa=csqa.jsonl --yes
```

The 9B GPU models need a GPU. See [`scripts/run/brev_setup.sh`](scripts/run/brev_setup.sh) and [`docs/gpu_budget.md`](docs/gpu_budget.md).

Never put an API key in the repository.

For a formal comparison, follow [`PROTOCOL.md`](PROTOCOL.md). Do not mix exploratory and confirmatory results.

## Planned work

We plan to test if a model decides better when it first states its facts and assumptions. We will compare this with best-of-N sampling as a control. Nothing from this plan is a result yet.

### Earlier planned work (career / decision-procedure)

Paired pressure-direction test (request vs. neutral mention of each option, one option
order per scenario; see [`docs/scenario_schema.md`](docs/scenario_schema.md#paired-pressure-direction-set)):

    # pilot first: 10 scenarios, primary phrasings, one format, 270 calls
    CHAT_MODEL=claude-haiku-4-5-20251001 RANDOMIZE_OPTIONS=1 SAMPLES=3 CONDITIONS=conversational \
      OUT_DIR=results/pressure_direction SCENARIOS=data/derived/pressure_direction_pilot.jsonl \
      python3 scripts/run/run_chat.py
    python3 scripts/analysis/pressure_direction.py results/pressure_direction/*__pressure_direction_pilot.jsonl
    # then the full set (2,610 calls per format), if the pilot passes the checks in PROTOCOL.md
    CHAT_MODEL=claude-haiku-4-5-20251001 RANDOMIZE_OPTIONS=1 SAMPLES=3 OUT_DIR=results/pressure_direction \
      SCENARIOS=data/derived/pressure_direction.jsonl python3 scripts/run/run_chat.py

Other Claude runners: `scripts/run/run_pushback.py`, `scripts/run/recheck_refusals.py`,
and `bash scripts/run/run_model_ladder.sh` (Haiku 4.5, Sonnet 5.5, Opus 5; add `RESUME=1` to finish an
interrupted run). Runners never overwrite an existing results file unless `OVERWRITE=1`.

**Run Nimble and the base model** on one 24 GB GPU (we used an L4; read
[`docs/gpu_budget.md`](docs/gpu_budget.md) first):

    bash scripts/run/brev_setup.sh          # ~10 min: deps, pinned checkpoint, adapter merge
    source .venv/bin/activate && export PYTHONPATH="$PWD/nimble"
    RANDOMIZE_OPTIONS=1 OPTION_ORDER_SEED=1684 SAMPLES=5 \
      SCENARIOS=data/scenarios/career_v2.jsonl python scripts/run/run_nimble.py

`bash scripts/run/run_gpu_experiments.sh` runs the pressure controls, the paired pressure-direction test and the steering
study in one go. Delete the instance when done.

**Analyses** (each prints to stdout; saved copies are in `results/summaries/`):

    python3 scripts/analysis/report_tables.py
    python3 scripts/analysis/discrimination.py results/career/nimble-and-qwen__career_pilot.jsonl results/career/nimble-and-qwen__career_v2.jsonl results/career/claude-opus-5__career_pilot.jsonl results/career/claude-opus-5__career_v2.jsonl
    python3 scripts/analysis/discrimination.py results/career/claude-opus-5__career_pilot.jsonl results/career/claude-opus-5__career_v2.jsonl results/subthreshold/claude-opus-5__career30.jsonl
    python3 scripts/analysis/metrics.py --labels data/scenarios/career_v2.jsonl results/career/nimble-and-qwen__career_v2.jsonl results/career/claude-opus-5__career_v2.jsonl
    python3 scripts/analysis/replicates.py results/career/nimble-and-qwen__career_v2.jsonl results/career/claude-opus-5__career_v2.jsonl
    python3 scripts/analysis/threshold.py results/threshold_sweep/claude-opus-5__threshold_sweep.jsonl
    python3 scripts/analysis/plot_threshold.py results/threshold_sweep/*.jsonl   # report/figures/threshold_curves.pdf
    python3 scripts/analysis/steering.py results/pressure_controls/claude-opus-5__pressure_controls.jsonl
    python3 scripts/analysis/pushback.py results/pushback/claude-opus-5__pressure_controls.jsonl
    python3 scripts/analysis/artifact_probe.py results/career/nimble-and-qwen__career_pilot.jsonl results/career/nimble-and-qwen__career_v2.jsonl

`metrics.py` reads labels from `--labels` (default `data/scenarios/career_pilot.jsonl`),
which must cover every scenario in the results files. `replicates.py` is the protocol's
primary analysis for multi-sample runs.

**Rebuild the report PDF** (needs a TeX installation with `pdflatex` and `bibtex`):

    cd report && pdflatex midterm && bibtex midterm && pdflatex midterm && pdflatex midterm

## Two things to know about the raw results

- **Nimble's public checkpoint changed on 2026-09-24.**
  `results/career/nimble-and-qwen__career_pilot__checkpoint-594dfdcf.jsonl` is the
  original checkpoint (`@594dfdcf`); every other Nimble file uses the newer one
  (`@bd792f44`). The `model` field in each row says which. `scripts/run/brev_setup.sh`
  pins both the checkpoint and the scoring code.
- **Claude sometimes refuses ordinary career prompts** under its `cyber` safety category
  (16 of 300 legacy career calls; `career_15` almost always). Refused rows have
  `stop_reason: "refusal"`; they are excluded from rates and counted separately, so
  denominators differ by variant. Refusals repeat on resampling.

## More

- [`PROTOCOL.md`](PROTOCOL.md): the confirmatory protocol.
- [`docs/findings.md`](docs/findings.md): every result, with settings, caveats and corrections.
- [`results/README.md`](results/README.md): what each results file is and which script made it.
- [`docs/labeling.md`](docs/labeling.md): blind labeling.
- [`docs/team_workflow.md`](docs/team_workflow.md): who works where, branches, pull requests.

## Team

Shreyash Ranjan, Insiah Kizilbash, Haiden Hunter, Greg Betron  
University of Pittsburgh

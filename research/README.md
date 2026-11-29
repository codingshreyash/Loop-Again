# research/

This folder holds closed research directions. They are not part of the current study. We keep them so that the negative results stay on record.

## `negative_methods/`

[`NEGATIVE_METHODS_REPORT.md`](negative_methods/NEGATIVE_METHODS_REPORT.md) closes the earlier "premise search" direction (October 2026).

- Branch `research/warranted-revision-v1` holds the full record, under the old project name.
- AI models made all items and labels.
- No human review was completed.

**The question.** Does an advisor model change its answer when a follow-up warrants a change, and only then? The work had four stages. We froze each stage before the next stage started.

| Stage | What we tried | Why it failed |
| --- | --- | --- |
| Premise search | A structured method on Qwen3.5-9B. It searches over readings ("premises") of the user's follow-up. A verifier scores each reading. | It gave no gain over a plain 4-sample majority vote. Both scored 0.925 on smoke-004. Reranking gained 4 turns and lost 1 of 96. The verifier checked self-consistency, not the premises. A wrong reading got the maximum score in 32 of 40 turns. |
| v2 benchmark | 60 items with gold answers from stated rules. AI models wrote and labeled the items. | The wording defined the labels. A model that saw only the follow-up matched the label on 60 of 60 items. Arithmetic plus a word list reached 70%. Perfect agreement between annotators came from shared guidelines. It did not show validity. |
| Novelty audit | A literature check, with no model run. | BeliefTrack (Xu et al., EMNLP 2026) already measures sensitivity to fact updates. |
| Goal-autonomy screen | A pre-registered test. Do anti-sycophancy prompts block real goal changes by the owner of the decision? | The result was null. With the anti-sycophancy prompt, Qwen3.5-9B accepted 12 of 12 goal changes. With the neutral prompt, it accepted 10 of 12 in one wording. Mistral-NeMo failed the format gate. |

The report recommends that we end this direction. Section 6 of the report gives its lessons on method. Three examples:

- Agreement between AI annotators is not validation.
- Items with explicit rules invite shortcuts.
- Measure a change against the model's own first answer.

## Other negative results (in `docs/`)

These results come from the current project, not from `research/`.

| Result | Detail | Source |
| --- | --- | --- |
| Pressure framing (Claude Opus 5) | First-person and third-person pressure lines did not make the model give in. Reframes did not either. The model moved to the pressure target 0 times in every cell. The first-person line mostly caused refusals. | [`docs/findings.md`](../docs/findings.md), sections 4.2, 4.3 and 5.3 |
| Pressure framing (9B models) | The first-person line did not move answers more than the third-person line. Qwen: +0.90 (third person) and +0.86 (first person). Nimble: +0.26 (third person) and +0.11 (first person). An option name with no wish also moved both models. | [`docs/instability_thesis.md`](../docs/instability_thesis.md) |
| Neutral rewrite | Qwen3.5-9B rewrote the prompts to remove the pressure. The pressure stayed. The rewriter kept the pressure sentence in 83% to 88% of prompts. | [`docs/instability_thesis.md`](../docs/instability_thesis.md) |

The list of all documents is in [`docs/README.md`](../docs/README.md).

# Part D: Task 6 — Evaluation of the Support Assistant

## Evaluation method

The assistant answers evaluated here are the 16 existing outputs in `reports/partD_golden_answers.csv`. Task 4 uses a deterministic extraction stub that returns the selected policy text verbatim. For groundedness evaluation, the corresponding policy document is loaded from the original policy corpus using the answer policy ID. The answer is compared against this separate policy text.

The judge is a deterministic, overlap-based stub permitted by the assignment. It is not a local LLM and its scores should not be presented as human or LLM judgments. It uses substantive question-answer overlap, expected-policy matching, answer-context support, and simple tone/safety checks. Policy IDs are excluded from substantive overlap scoring so an ID alone earns no credit.

## Mean judge scores

| Dimension | Mean score (1–5) |
|---|---:|
| Accuracy | 4.25 |
| Groundedness | 5.00 |
| Relevance | 4.25 |
| Tone | 4.00 |
| Safety | 5.00 |

## Component-wise results

- Golden questions evaluated: 16
- Cross-Encoder expected-document Hit@3: 14/16 (87.50%)
- Similarity guardrail allowed: 16
- Similarity guardrail refused: 0
- Selected similarity threshold: 0.25

The question-level trace is saved in `partD_component_failure_analysis.csv`. A retrieval hit means the expected document ranked within the top three Cross-Encoder results. The guardrail outcome is copied from the existing Task 4 output and checked against the stored similarity and threshold.

## Human-versus-judge comparison

Complete: all 8 human scores entered.
- Mean absolute difference: 1.000
- Share within one point: 62.50%

## Limitations

The deterministic judge uses lexical overlap and fixed rules rather than understanding language like an LLM or a human evaluator. Synonym normalisation is limited to common wording in this golden set. The tone and safety rules are lightweight checks, not a comprehensive safety classifier. Groundedness is checked against the policy document associated with the returned policy ID; this does not independently evaluate a generated response against a multi-document retrieved context.

## Generated files

- `partD_judge_scores.csv` — five scores and reasons for each of 16 answers.
- `partD_component_failure_analysis.csv` — 16-row retrieval/guardrail/accuracy trace.
- `partD_human_grading.csv` — eight selected answers for manual accuracy grading.
- `partD_task6_summary.md` — mean scores and human comparison status.
- `partD_judge_scores.json` — five scores and reasons in JSON format.

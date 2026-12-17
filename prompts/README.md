# Prompt registries

## Baseline registry — locked

`baseline_prompts.json` contains the three fixed evaluation prompts for the
bfloat16 base model. They are frozen before any model output is generated and
must be reused verbatim in Part B3 (adapter comparison) and Part C1 (decoding
comparison).

| ID | Type | Source evidence |
|---|---|---|
| B01 | factual | NICE NG250, original PDF p27 |
| B02 | procedural | ICMR Type 1 Diabetes 2022, original PDF pp136–137 |
| B03 | comparative | NICE NG136, original PDF pp8–9 |

The registry has no system prompt. Each entry also stores source IDs, evidence
page numbers, short source quotes, grading key points, and a reference answer
for the later qualitative comparison. All quotes were checked against the
cleaned page text.

**Do not edit, paraphrase, or reorder the `prompt` strings after the first
baseline run.** If a correction is unavoidable, rerun every affected baseline
and comparison run and document the change. Exclude these exact prompts and
close paraphrases from SFT training rows so B3 measures adaptation rather than
memorization.

## Production registry — locked for Part C3

`production_prompts.json` (`registry_id: production_cost_10`) contains the ten
fixed domain prompts required by the Part C3 cost benchmark. It uses all ten
**held-out evaluation instructions** from `data/eval.jsonl`, with their
source IDs, evidence pages, and question types. The evaluation answers and
grading reference are excluded; only the instructions are sent to the model.
These rows were never used for training and cover all seven source documents.

This resolves the brief's inconsistent prompt count: C1/C2 specify the three
locked baseline prompts, while C3 explicitly requests "the same 10 domain
prompts". The three-prompt baseline registry remains unchanged; Phase 9 uses
these ten prompts for every configuration, including a fresh matched bfloat16
baseline. Do not edit, paraphrase, or reorder either registry after measured
runs.

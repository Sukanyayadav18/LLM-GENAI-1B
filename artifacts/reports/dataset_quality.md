# Instruction dataset quality report

Generated at `2026-12-17T20:40:46+00:00` by `scripts/build_instruction_dataset.py`.

## Status

- Final dataset: **50** instruction-response pairs in `instruction_dataset.jsonl`
- Train/evaluation: **40 / 10** (fixed seed 42)
- Quality errors: **0**
- Generation method: **manual authoring from the cleaned corpus only; no external generation API was used**.

The mandated authoring instruction used for this dataset was:

> Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.

The substantive answer precedes a fixed, separately appended disclaimer. Word and sentence counts below refer to that substantive answer, not to the boilerplate suffix.

## Filters and validation

| Check | Result |
|---|---|
| Total pairs (target 50) | 50 |
| Minimum substantive length ≥ 30 words | minimum observed 30 |
| Substantive answer length | min 30, mean 42.48, max 65 words |
| Substantive sentences in 1–3 | 2 sentence(s): 50 rows |
| Exact disclaimer in every response | True |
| Every evidence quotation matched on a cleaned source page | True |
| Exact duplicate instructions / responses | 0 / 0 |
| Exact baseline-prompt leakage | 0 |
| Longest word-for-word run shared with cited source | 7 words |
| Rows above verbatim-run audit threshold (8) | 0 |
| Templates above 20% share | 0 |

### Interpretation

- Every instruction-response pair was authored manually from the cited cleaned pages; the answers use original wording and do not introduce outside facts. The automated verbatim check is a longest shared word-run check after lowercasing and stripping punctuation; short unavoidable clinical terms and numbers may overlap.
- The response length filter is applied to the substantive answer itself, giving a minimum of 30 words before the 14-word disclaimer suffix. This is stricter than counting the boilerplate toward 30 words.
- The mandatory disclaimer is a fixed suffix, not a reusable answer template. Template frequencies are computed on the diverse substantive instruction phrasings using the explicit `template_id` taxonomy below.

## Question-type coverage

| Type | Count |
|---|---:|
| comparative | 11 |
| factual | 20 |
| procedural | 19 |

| Source | Factual | Procedural | Comparative | Total |
|---|---:|---:|---:|---:|
| cdc_sti_2021 | 3 | 2 | 1 | 6 |
| icmr_t1dm_2022 | 3 | 3 | 1 | 7 |
| icmr_t2dm_2018 | 3 | 2 | 1 | 6 |
| nice_ng136_hypertension | 2 | 3 | 1 | 6 |
| nice_ng250_pneumonia | 3 | 2 | 2 | 7 |
| nice_ng28_t2dm | 3 | 3 | 2 | 8 |
| who_aware_2022 | 3 | 4 | 3 | 10 |

Every source document contributes all three question types. These are genuine question forms: factual lookups ask for criteria, targets, drug choices or mechanisms; procedural items ask for steps, condition–action choices or follow-up actions; comparative items explicitly contrast groups, strategies or trade-offs.

## Template frequency

A template is the substantive question's phrasing family, not its clinical topic. The warning limit is strict: any template accounting for more than 20% of rows is flagged. Counts of the boilerplate disclaimer are excluded because it is mandatory in 100% of responses by specification.

| Template family | Count | Share |
|---|---:|---:|
| T01_direct_lookup | 5 | 10.0% |
| T02_scenario_application | 2 | 4.0% |
| T03_dose_threshold_value | 9 | 18.0% |
| T04_procedural_steps | 7 | 14.0% |
| T05_if_then_decision | 6 | 12.0% |
| T06_monitoring_followup | 5 | 10.0% |
| T07_patient_safety_counseling | 3 | 6.0% |
| T08_explicit_comparison | 9 | 18.0% |
| T09_relative_merit_tradeoff | 1 | 2.0% |
| T10_special_population_exception | 3 | 6.0% |

**Flagged templates over 20%:** none.

### Near-duplicate instruction check

The closest instruction pairs by 3-gram Jaccard and character sequence similarity are listed for transparency. The dataset targets distinct facts or scenarios, so the same source page can support more than one nonduplicate question.

| Pair | 3-gram Jaccard | Sequence similarity |
|---|---:|---:|
| V4-011 / V4-017 | 0.210 | 0.669 |
| V4-033 / V4-041 | 0.024 | 0.642 |
| V4-039 / V4-042 | 0.182 | 0.640 |
| V4-001 / V4-010 | 0.087 | 0.615 |
| V4-026 / V4-029 | 0.108 | 0.592 |

Pairs crossing the diagnostic near-duplicate thresholds (3-gram Jaccard >0.80 or sequence similarity >0.90): **0**.

### Strongest unavoidable word-for-word overlaps

The highest shared runs are shown so a reviewer can see whether any copied sentence escaped paraphrasing. They are short clinical/dosage phrases, not lifted sentences.

| ID | Shared words | Phrase |
|---|---:|---|
| V4-002 | 7 | and slow the spread of antibiotic resistance |
| V4-011 | 7 | amoxicillin 500 mg three times a day |
| V4-013 | 7 | to oral antibiotics to complete the course |
| V4-015 | 7 | for adults with moderate or high severity |
| V4-022 | 7 | judgement for people with frailty or multimorbidity |
| V4-027 | 7 | reinforce advice about diet healthy living and |
| V4-030 | 7 | 48 mmol mol 6 5 for adults |
| V4-035 | 7 | 5 g for a 15 kg child |
| V4-037 | 7 | insulin for subcutaneous injection in case of |
| V4-043 | 7 | an overnight fast of 8 10 hours |

## Split

The split uses fixed seed **42**, stratified by source document with largest-remainder allocation, and is random within each source stratum. The first qualifying seeded draw that puts all three question types in the evaluation set was draw 1; training and evaluation IDs are disjoint and the counts are exactly 40/10.

- Train: **40** rows — `data/train.jsonl`
- Evaluation: **10** rows — `data/eval.jsonl`
- Evaluation IDs: V4-001, V4-009, V4-011, V4-018, V4-025, V4-027, V4-035, V4-036, V4-039, V4-045

| Source | Train | Eval |
|---|---:|---:|
| cdc_sti_2021 | 5 | 1 |
| icmr_t1dm_2022 | 5 | 2 |
| icmr_t2dm_2018 | 5 | 1 |
| nice_ng136_hypertension | 5 | 1 |
| nice_ng250_pneumonia | 6 | 1 |
| nice_ng28_t2dm | 6 | 2 |
| who_aware_2022 | 8 | 2 |

## Target-tokenizer length check

Measured with the pinned `Qwen/Qwen2.5-1.5B-Instruct` tokenizer at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` using `tokenizers.Tokenizer.encode`. Counts cover plain instruction + response content and exclude chat-template control tokens, so they are a lower bound on final SFT sequence length.

| Measure | Min | Mean | Median | Max |
|---|---:|---:|---:|---:|
| Instruction tokens | 16 | 33.94 | 32.5 | 57 |
| Response tokens (including disclaimer) | 57 | 77.58 | 74.0 | 122 |
| Instruction + response content | 81 | 111.52 | 108.5 | 162 |

The average content length is about 112 target-tokenizer tokens per example (maximum 162). With 50 examples this is a compact SFT set that fits comfortably within the planned maximum sequence length of 1,024; the detailed audit is in `artifacts/reports/tokenizer_length_audit.json`.

The three locked baseline prompts (`B01`–`B03`) are excluded from this dataset as exact strings; the topic-level questions differ as well. No pair duplicates a baseline prompt.

## Provenance and spot-check

Every row includes `source_file`, `evidence_pages` (original 1-based PDF page numbers), source quotations, question type, template ID, and split. Each curated evidence-page list was validated so that every quotation actually occurs on one of the cited retained pages; broad generic phrase matches on unrelated pages were excluded by pinning the intended context pages.

A deterministic random sample of 15 rows (seed 20261218) is recorded in `artifacts/manifests/spot_check_sample.json` and reviewed pair-by-pair in `artifacts/reports/spot_check.md`. The broader authoring review also checked each body against its cited source passages; this is not a substitute for clinician sign-off before real-world use.

## Files

- `instruction_dataset.jsonl` — all 50 final rows with `instruction`, `response`, and `split` plus provenance metadata.
- `data/train.jsonl` — 40 train rows; `data/eval.jsonl` — 10 held-out rows.
- `artifacts/manifests/dataset_audit.json` — full machine-readable audit.
- `artifacts/manifests/dataset_rows.csv` — flat human-readable audit table.
- `data/authored_pairs.json` — manually authored bodies and evidence quotations before deterministic disclaimer append and splitting.

## Reproduce

```text
python scripts/build_instruction_dataset.py
```

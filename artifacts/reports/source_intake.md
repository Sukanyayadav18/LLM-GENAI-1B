# Phase 1 raw corpus intake record

Generated at `2026-12-17T20:10:41+00:00` by `scripts/acquire_sources.py`.

## Status

- Raw PDF intake complete: **True**
- PDFs: **7** (minimum required: 5)
- Raw pages: **1391** (minimum required: 300)
- Total size: **37.558 MiB**
- Organizations represented: **4**

These are **raw PDF page counts**, not cleaned-corpus page counts. Phase 2 must report how extraction filters change them.

## Validation checks

| Check | Result |
|---|---|
| at_least_five_pdfs | True |
| at_least_300_pages | True |
| all_pdf_magic_valid | True |
| all_sha256_pinned_and_verified | True |
| all_byte_counts_verified | True |
| all_page_counts_verified | True |
| all_language_codes_english | True |

## Included source documents

| ID | Organization | Document and version | Raw pages | Size (bytes) | Access route |
|---|---|---|---:|---:|---|
| who_aware_2022 | WHO | The WHO AWaRe (Access, Watch, Reserve) antibiotic book — 2022 edition; issued 9 December 2022 | 697 | 10323301 | official_repository |
| nice_ng250_pneumonia | NICE | Pneumonia: diagnosis and management (NICE guideline NG250) — Published 2 September 2025; © NICE 2026 PDF | 61 | 319786 | publisher_pdf |
| nice_ng136_hypertension | NICE | Hypertension in adults: diagnosis and management (NICE guideline NG136) — Published 28 August 2019; last updated 26 February 2026 | 55 | 292557 | publisher_pdf |
| nice_ng28_t2dm | NICE | Type 2 diabetes in adults: management (NICE guideline NG28) — Published 2 December 2015; last updated 18 February 2026 | 131 | 569374 | publisher_pdf |
| icmr_t1dm_2022 | ICMR | Guidelines for Management of Type 1 Diabetes — 2022 edition; copyright © 2022 ICMR | 173 | 12885283 | publisher_pdf |
| icmr_t2dm_2018 | ICMR | ICMR Guidelines for Management of Type 2 Diabetes 2018 — 2018 edition | 82 | 10196373 | publisher_pdf |
| cdc_sti_2021 | CDC | Sexually Transmitted Infections Treatment Guidelines, 2021 — MMWR Recommendations and Reports, Vol. 70, No. RR-4, 23 July 2021 | 192 | 4796005 | pmc_mirror |

## Coverage by organization

| Organization | PDFs | Raw pages | Bytes |
|---|---:|---:|---:|
| WHO | 1 | 697 | 10323301 |
| NICE | 3 | 247 | 1181717 |
| ICMR | 2 | 255 | 23081656 |
| CDC | 1 | 192 | 4796005 |

## Selection rationale

The set combines general antimicrobial prescribing with specific protocols for pneumonia, hypertension, type 1 and type 2 diabetes, and sexually transmitted infections. The range supports factual, procedural, and comparative questions while keeping each guideline's jurisdiction and context attributable.

- **who_aware_2022:** Antibiotic selection, dosing, route, duration, and stewardship for common bacterial syndromes in children and adults.
- **nice_ng250_pneumonia:** Diagnosis, severity assessment, antibiotic choice, route, duration, and follow-up for community-acquired and hospital-acquired pneumonia.
- **nice_ng136_hypertension:** Blood-pressure measurement, diagnostic thresholds, risk assessment, treatment selection, and monitoring in adults.
- **nice_ng28_t2dm:** Glycaemic targets, glucose monitoring, drug selection and intensification, insulin, and complication monitoring in type 2 diabetes.
- **icmr_t1dm_2022:** Diagnosis, insulin regimens, glycaemic monitoring, acute complications including diabetic ketoacidosis and hypoglycaemia, and chronic complication screening in type 1 diabetes.
- **icmr_t2dm_2018:** Screening, diagnostic criteria, glycaemic and metabolic targets, oral drugs, insulin, injectable therapies, complications, and diabetes in pregnancy or comorbid conditions.
- **cdc_sti_2021:** Diagnosis, antimicrobial treatment regimens, partner management, follow-up, and special-population considerations for sexually transmitted infections.

## Provenance notes

- **who_aware_2022:** English original downloaded from the official WHO IRIS bitstream resolved through IRIS handle 10665/365237.
- **nice_ng250_pneumonia:** Official PDF resource linked from the NICE guidance page; resource URL resolves directly to application/pdf.
- **nice_ng136_hypertension:** Official PDF resource linked from the NICE guidance page; resource URL resolves directly to application/pdf.
- **nice_ng28_t2dm:** Official PDF resource linked from the NICE guidance page; resource URL resolves directly to application/pdf.
- **icmr_t1dm_2022:** Direct PDF linked from the official ICMR Guidelines and Regulations listing (Type 1 Diabetes entry).
- **icmr_t2dm_2018:** Direct PDF linked from the official ICMR Guidelines and Regulations listing (Type 2 Diabetes entry).
- **cdc_sti_2021:** cdc.gov and stacks.cdc.gov returned HTTP 403 to this acquisition host. The same CDC MMWR report was downloaded from its PubMed Central mirror, PMC8344968; PDF metadata identifies CDC as author and names this guideline as title.

### Candidate screening note

The ICMR URL `treatment_amr_2022.pdf`, currently linked from the guidelines listing, was screened and rejected as a corpus document: it is a one-page QR-code poster rather than the substantive guideline. It is not present in the final raw corpus or totals.

## Rights and reuse

These are third-party publications retained locally for coursework. Their inclusion does not grant redistribution rights. See each row's `license_or_terms` and `license_url` fields in `source_manifest.json`.

## Next step

Proceed to Phase 2: extract text page by page into separate raw text files, then apply length, deduplication, and language filters with before/after corpus statistics. Raw PDF pages must not be reported as the final cleaned corpus size.

# Corpus extraction and cleaning report

Generated at `2026-12-17T20:10:52+00:00`.

## Status

- Corpus cleaning complete: **True**
- Final cleaned documents: **7** `.txt` files
- Final retained pages: **1358** (requirement: at least 300)
- Final word tokens: **534,266**

Only retained pages are written to `domain_corpus/`. Each cleaned file preserves the original PDF page numbers as `[[PAGE NNNN]]` markers, so Phase 3-4 instruction pairs can cite exact source pages.

## Corpus statistics before and after each cleaning step

| Stage | PDFs | TXT documents | Pages | Word tokens | Characters | Pages removed | Word tokens removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| after extraction before cleaning | 7 | 7 | 1391 | 535,141 | 3,566,290 | 0 | 0 |
| after length filter | 7 | 7 | 1360 | 534,945 | 3,564,935 | 31 | 196 |
| after deduplication | 7 | 7 | 1358 | 534,266 | 3,560,390 | 2 | 679 |
| after language filter final | 7 | 7 | 1358 | 534,266 | 3,560,390 | 0 | 0 |

The **after-extraction** row is the unfiltered corpus and is the baseline for all reductions. Totals are counts of retained pages; blank extracted pages are removed by the length filter.

**Largest reduction:** the length filter removed **31 pages** and **196 word tokens**. These are blank pages, covers/front matter, image-only divider pages, running headers, and heading-only fragments. Deduplication and language filtering removed 2 and 0 pages respectively.

## Method and justification

### Extraction and conservative glyph repair

- Extracted every PDF page with `pypdf.PdfReader.extract_text()` into one page-marked file per document. Original page numbers are retained as `[[PAGE NNNN]]`; 0 extraction errors occurred across 1,391 pages.
- Applied Unicode NFKC, mapped the two unresolved WHO glyph names (`/g246` → `fi`, `/g248` → `fl`, including spaced forms), removed private-use glyph markers, and collapsed horizontal whitespace. The repair counts are in `artifacts/reports/extraction_summary.json`.
- No spelling correction, synonym replacement, medical paraphrasing, or external facts were added. Residual typographic spacing from the PDFs was not aggressively rewritten, to avoid changing clinical meaning.

### Length filter

- **Document threshold:** at least **2,000 word tokens**. This removes documents too short to be a substantive protocol source for a 50-pair dataset. All seven documents passed.
- **Page threshold:** remove pages with fewer than **30 word tokens**. This is deliberately conservative because tables and short continuation pages can be important. Manual inspection of every page below the threshold found blank pages, covers/front matter, copyright or running header text, image-only labels, or one-word section headings; no substantive clinical paragraph was among them.
- Word tokens are matched by `[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*` after the glyph repair. Numeric dose values count as word tokens.

The length filter removed 31 pages:

| Source/page | Word tokens | Removed content preview |
|---|---:|---|
| who_aware_2022:p0001 | 11 | The WHO The WHO AAWaWaReRe ((AccessAccess, , WatchWatch, , ReserveReserve) ) antibiotic bookantibiotic book |
| who_aware_2022:p0002 | 0 | (blank) |
| who_aware_2022:p0003 | 8 | The WHO AWaRe (Access, Watch, Reserve) antibiotic book |
| who_aware_2022:p0016 | 8 | xivThe WHO AWaRe (Access, Watch, Reserve) antibiotic book |
| who_aware_2022:p0042 | 8 | 26The WHO AWaRe (Access, Watch, Reserve) antibiotic book |
| who_aware_2022:p0043 | 6 | PRIMARY HEALTH CARE © WHO / Yoshi Shimizu |
| who_aware_2022:p0044 | 0 | (blank) |
| who_aware_2022:p0308 | 8 | 292The WHO AWaRe (Access, Watch, Reserve) antibiotic book |
| who_aware_2022:p0309 | 5 | HOSPITAL FACILITY © WHO / Simon Lim |
| who_aware_2022:p0310 | 0 | (blank) |
| who_aware_2022:p0591 | 5 | RESERVE ANTIBIOTICS © WHO / Sarah Pabst |
| who_aware_2022:p0592 | 0 | (blank) |
| who_aware_2022:p0642 | 8 | 626The WHO AWaRe (Access, Watch, Reserve) antibiotic book |
| who_aware_2022:p0643 | 2 | DOSING GUIDANCE |
| who_aware_2022:p0644 | 0 | (blank) |
| who_aware_2022:p0696 | 0 | (blank) |
| who_aware_2022:p0697 | 27 | WORLD HEALTH ORGANIZATION Department of Health Products Policy and Standards Essential Medicines List Secretariat 20 avenue Appia 1211 Geneva 27 Switzerland Email: emlsecretariat@w |
| nice_ng250_pneumonia:p0007 | 28 | Recommendations Pneumonia: diagnosis and management (NG250) © NICE 2026. All rights reserved. Subject to Notice of rights (https://www.nice.org.uk/terms-and- conditions#notice-of-r |
| icmr_t1dm_2022:p0001 | 0 | (blank) |
| icmr_t1dm_2022:p0002 | 0 | (blank) |
| icmr_t1dm_2022:p0003 | 8 | Guidelines for Management of T ype 1 Diabetes |
| icmr_t1dm_2022:p0006 | 1 | iv |
| icmr_t1dm_2022:p0008 | 0 | (blank) |
| icmr_t1dm_2022:p0173 | 0 | (blank) |
| icmr_t2dm_2018:p0001 | 0 | (blank) |
| icmr_t2dm_2018:p0002 | 20 | ICMR GUIDELINES FOR MANAGEMENT OF TYPE 2 DIABETES 2018 Indian Council of Medical Research, Ansari Nagar, New Delhi – 110 029 |
| icmr_t2dm_2018:p0006 | 10 | ICMR Guidelines for Management of Type 2 Diabetes 2018 i |
| icmr_t2dm_2018:p0007 | 10 | ICMR Guidelines for Management of Type 2 Diabetes 2018 ii |
| icmr_t2dm_2018:p0008 | 23 | ICMR Guidelines for Management of Type 2 Diabetes 2018 iii Dr. Tanvir Kaur Scientist ‘F’ Non Communicable Disease Indian Council of Medical Research |
| cdc_sti_2021:p0190 | 0 | (blank) |
| cdc_sti_2021:p0191 | 0 | (blank) |

### Deduplication

- Normalized each retained page to lowercase alphanumeric tokens and built word 5-gram shingles hashed with BLAKE2b.
- Built bottom-64 MinHash sketches per page and checked all page pairs at an approximate-Jaccard screening floor of 0.45. Every candidate was confirmed with exact full-shingle Jaccard similarity. The near-duplicate threshold is **0.95**.
- Also checked normalized whole-document SHA-256 hashes and bottom-256 document sketches over all 5-word shingles. No duplicate documents were found; the highest approximate document similarity was 0.020, below the 0.45 candidate floor so no document pair required exact review.
- Kept the earliest page in source/page order within a duplicate cluster and removed later copies. Exact normalized page duplicates: none. Near-duplicate pages removed: 2.

Of 128 pairs at the screening floor, the strongest candidates by exact Jaccard are shown below. The full candidate audit is preserved in `artifacts/manifests/corpus_cleaning.json`.

| Page pair | Approx. Jaccard | Exact Jaccard | Decision |
|---|---:|---:|---|
| nice_ng28_t2dm:p0076 ↔ nice_ng28_t2dm:p0079 | 1.000 | 0.981 | remove later page. Same rationale text; only the footer page number differs. Later p79 removed. |
| nice_ng28_t2dm:p0075 ↔ nice_ng28_t2dm:p0078 | 0.939 | 0.952 | remove later page. Near-identical committee rationale; heading singular/plural, one minor wording change, and footer differ. Later p78 removed. |
| who_aware_2022:p0165 ↔ who_aware_2022:p0379 | 0.910 | 0.946 | retain both. Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95. |
| who_aware_2022:p0168 ↔ who_aware_2022:p0382 | 0.969 | 0.936 | retain both. Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95. |
| who_aware_2022:p0431 ↔ who_aware_2022:p0433 | 0.939 | 0.933 | retain both. Near-identical liver-abscess page with pagination/version differences (Page 1 of 2 vs 1 of 3); retained conservatively below cutoff. |
| who_aware_2022:p0166 ↔ who_aware_2022:p0380 | 0.969 | 0.931 | retain both. Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95. |
| who_aware_2022:p0167 ↔ who_aware_2022:p0381 | 0.939 | 0.928 | retain both. Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95. |
| nice_ng28_t2dm:p0042 ↔ nice_ng28_t2dm:p0047 | 0.882 | 0.926 | retain both. Repeated NICE rationale with small wording edits and different footer; below cutoff; retained conservatively. |
| nice_ng250_pneumonia:p0002 ↔ nice_ng136_hypertension:p0002 | 0.882 | 0.922 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| nice_ng250_pneumonia:p0002 ↔ nice_ng28_t2dm:p0002 | 0.939 | 0.922 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| nice_ng136_hypertension:p0002 ↔ nice_ng28_t2dm:p0002 | 0.882 | 0.915 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0233 ↔ who_aware_2022:p0235 | 0.882 | 0.910 | retain both. Same wound chapter; minor wording/page-number differences, below cutoff; retained conservatively. |
| who_aware_2022:p0398 ↔ who_aware_2022:p0400 | 0.855 | 0.895 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0092 ↔ who_aware_2022:p0095 | 0.829 | 0.879 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0413 ↔ who_aware_2022:p0415 | 0.855 | 0.877 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| nice_ng28_t2dm:p0082 ↔ nice_ng28_t2dm:p0097 | 0.875 | 0.875 | retain both. Shared NICE footer/boilerplate across different recommendation continuations; retained. |
| who_aware_2022:p0563 ↔ who_aware_2022:p0565 | 0.753 | 0.844 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0157 ↔ who_aware_2022:p0158 | 0.829 | 0.841 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0451 ↔ who_aware_2022:p0453 | 0.803 | 0.839 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0078 ↔ who_aware_2022:p0080 | 0.778 | 0.832 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0112 ↔ who_aware_2022:p0114 | 0.829 | 0.829 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| nice_ng28_t2dm:p0082 ↔ nice_ng28_t2dm:p0088 | 0.812 | 0.812 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| nice_ng28_t2dm:p0088 ↔ nice_ng28_t2dm:p0097 | 0.812 | 0.812 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |
| who_aware_2022:p0435 ↔ who_aware_2022:p0455 | 0.803 | 0.802 | retain both. Different conditions share a large antibiotic table; retained. |
| who_aware_2022:p0126 ↔ who_aware_2022:p0127 | 0.829 | 0.799 | retain both. Below the high-precision 0.95 cutoff; retained conservatively. |

The 0.95 cutoff is a high-precision choice: it removes the two repeated NICE rationale pages whose wording is effectively identical. Many WHO pages share the same clinical template across severity/setting contexts, and a few sub-threshold pairs reflect revised pagination or wording. Those were retained conservatively because a similarity score alone cannot decide which version or context is authoritative. Downstream question writers should avoid using both sides of a sub-threshold repeated passage as independent evidence.

### Language filter

- Tool: **langdetect 1.0.9**, deterministic detector seed 0.
- Examined 5 spread windows of 6,000 characters per retained document.
- Retained a document only when at least 3 of 5 windows had `en` as the top language and mean top-language probability was at least 0.80.
- Result: 7 of 7 documents retained; 0 pages removed by this step.

| Document | English windows | Mean top probability | Decision |
|---|---:|---:|---|
| who_aware_2022 | 5/5 | 1.000 | retain |
| nice_ng250_pneumonia | 5/5 | 1.000 | retain |
| nice_ng136_hypertension | 5/5 | 1.000 | retain |
| nice_ng28_t2dm | 5/5 | 1.000 | retain |
| icmr_t1dm_2022 | 5/5 | 1.000 | retain |
| icmr_t2dm_2018 | 5/5 | 1.000 | retain |
| cdc_sti_2021 | 5/5 | 1.000 | retain |

## Final cleaned corpus

| Organization | Cleaned TXT | Original PDF pages | Retained pages | Removed pages | Final word tokens |
|---|---|---:|---:|---:|---:|
| WHO | `who_aware_2022.txt` | 697 | 680 | 17 | 210,144 |
| NICE | `nice_ng250_pneumonia.txt` | 61 | 60 | 1 | 14,701 |
| NICE | `nice_ng136_hypertension.txt` | 55 | 55 | 0 | 14,291 |
| NICE | `nice_ng28_t2dm.txt` | 131 | 129 | 2 | 29,987 |
| ICMR | `icmr_t1dm_2022.txt` | 173 | 167 | 6 | 79,692 |
| ICMR | `icmr_t2dm_2018.txt` | 82 | 77 | 5 | 15,487 |
| CDC | `cdc_sti_2021.txt` | 192 | 190 | 2 | 169,964 |

## Checks

| Check | Result |
|---|---|
| all_seven_source_pdfs_represented_at_start | True |
| at_least_five_pdfs_final | True |
| at_least_300_pages_final | True |
| final_txt_count_matches_retained_documents | True |
| final_word_and_page_counts_match_files | True |
| every_final_file_is_nonempty | True |

## Outputs and limitations

- Final cleaned text: `domain_corpus/<source_id>.txt` (one file per retained source).
- Every-page audit: `artifacts/manifests/page_disposition.csv` (retained/removed and reason).
- Stage totals: `artifacts/manifests/cleaning_stages.csv`; full structured record: `artifacts/manifests/corpus_cleaning.json`.
- Per-document final hashes and counts: `artifacts/manifests/cleaned_corpus_manifest.csv`.
- PDF text extraction is not OCR-perfect for all tables and column layouts. The cleaning pipeline does not certify clinical correctness; each later instruction-response pair must still be checked against its cited source page.

## Reproduce

```text
python scripts/extract_pdf_text.py
python scripts/clean_corpus.py
```

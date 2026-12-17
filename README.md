# Assignment 1B — V4 Clinical Protocol Lookup

This directory is the implementation workspace for the 15-mark LLM adaptation
and production-optimization assignment. **Phases 0–2 and Phase 4 are executed
and verified. Phase 10 assembly is executed to produce the notebook, HTML export,
submission folder, manifest, and ZIP from the evidence that actually exists. The
Phase 3 baseline runner, Phase 5 QLoRA training pipeline, Phase 6
adapter-evaluation pipeline, Phase 7 decoding benchmark, Phase 8
speculative-decoding benchmark, and Phase 9 quantization/production-cost
benchmark are implemented and validated, but none of the GPU executions has run
because the local machine lacks the required ML runtime and sufficient GPU
memory. No baseline outputs, trained adapter, measured decoding outputs,
measured speculative outputs, or measured quantization/cost results exist yet.
The current submission package is therefore explicitly marked partial and must
not be presented as a fully executed graded assignment.**

## Run the local chat application

[chat_app.py](chat_app.py) is a local browser/CLI assistant over the pinned Qwen
target. The browser frontend is the dependency-free [chat_ui.html](chat_ui.html),
served by Python's standard library; no Gradio, Flask, or CDN is needed. The app
automatically uses **Adapter B** when both `artifacts/adapter_b/adapter_config.json`
and its weights exist, otherwise it starts from the base model. **Auto mode never
invents an adapter.** Responses are always wrapped with the exact required
disclaimer.

### Windows

From the project root after installing `requirements.txt`:

```bat
run_chat_windows.cmd             :: browser UI; opens the default browser
run_chat_windows.cmd cli         :: terminal chat
run_chat_windows.cmd check       :: dependencies/adapter check only
```

### Linux

```bash
chmod +x run_chat_linux.sh       # once, if your checkout did not preserve +x
./run_chat_linux.sh              # browser UI; opens the default browser
./run_chat_linux.sh cli          # terminal chat
./run_chat_linux.sh check        # dependencies/adapter check only
```

Both launchers prefer the workspace's `.venv` when present, locate system Python
otherwise (set `PYTHON=/path/to/python` to override), change to the project
directory, and pass any extra options to the app. Examples:

```bash
run_chat_windows.cmd cli --mode base --device cpu --precision fp32
./run_chat_linux.sh web --port 8080 --no-open
```

Equivalent direct commands:

```bash
python -m pip install -r requirements.txt
python chat_app.py --check
python chat_app.py --cli
python chat_app.py
```

### Runtime behaviour

- Default browser address: `http://127.0.0.1:7860/`. If 7860 is busy the app
  tries the next 20 ports; use `--port 8080` for a specific port or `--port 0`
  for any free port. `--no-open` is useful on a headless server: open the printed
  localhost URL through an SSH tunnel if needed. Binding `--host 0.0.0.0` exposes
  an unauthenticated local demo to the network, so loopback is the default.
- `--mode auto` is the default (Adapter B when present, otherwise base). Use
  `--mode base` to force the pre-adaptation model or `--mode adapter` to require
  the adapter. If adapter weights are absent, `adapter` mode exits with guidance.
- `--device auto` selects CUDA when available. `--precision auto` selects 4-bit
  NF4 on CUDA when `bitsandbytes` is installed, otherwise bfloat16 on CUDA or
  float32 on CPU. Explicit choices: `--precision 4bit|bf16|fp32`.
- Defaults are deterministic greedy decoding (`--temperature 0`), Top-p 0.9 when
  sampling is enabled, `max_new_tokens=150`, and a 2,048-token prompt+output
  history budget. The UI exposes temperature, Top-p, and max-new-token controls.
  The CLI supports `/help`, `/status`, `/clear`, and `/exit`; `/clear` resets
  conversation history. Old complete turns are trimmed only when the context
  budget is exceeded.
- First launch downloads the pinned tokenizer/model from Hugging Face unless it
  is already cached. Model loading can take minutes; CPU inference is much slower.
  The local machine's current missing `torch`/`transformers`/`accelerate` and
  absent trained adapter are reported by `--check`, which exits 2 without
  pretending the app is running.

The app is a local educational/reference demo, not a medical device. The served
HTML/CSS/JS is offline; the only network use during inference is the initial
Hugging Face model download. Chat history remains in the browser page (or CLI
process) and is sent to this local server only. The generated output retains the
same mandatory professional-judgment disclaimer as the evaluation runs.

## Phase 0 status

- Project scaffold and canonical artifact paths created.
- Final target, draft, tokenizer, adapter, dataset targets, disclaimer, and Part C
  decoding configurations frozen in [config.py](config.py).
- Dependency-tolerant seeding implemented in [reproducibility.py](reproducibility.py).
- A machine-readable environment record and readable report are generated under
  [artifacts/reports](artifacts/reports).
- At Phase 0 no clinical prompts, PDFs, corpus text, instruction pairs, model
  downloads, or training runs existed. Later phases added the raw PDFs, cleaned
  text, baseline prompts, and instruction dataset described below; no model
  weights have been downloaded and no training run exists yet.

### Hardware finding

The current machine has an **NVIDIA GeForce GTX 1650 with 4,096 MiB**, while the
planned production benchmark profile is an **NVIDIA T4 16 GB-class GPU**. The two
Qwen models' BF16 weights alone are estimated at **2.875 + 0.920 = 3.796 GiB**,
before KV cache, activations, logits, and CUDA context. A simultaneous target +
draft run therefore does not fit safely on the local GPU. The T4/A100 runtime is
required for model-dependent phases.

The local Python 3.12.14 interpreter currently has only lightweight/scaffold
dependencies. In particular, `torch`, `transformers`, `peft`, `bitsandbytes`,
and `accelerate` are not installed. The environment report records this honestly;
it is **not yet a model-execution environment**. Do not claim GPU benchmark
results until the check is rerun successfully in the T4/A100 runtime.

## Phase 1 status — raw clinical corpus

**Complete.** Seven authoritative English-language clinical PDFs from four
organizations were downloaded into [data/raw_pdfs](data/raw_pdfs):

| Source | PDFs | Raw pages |
|---|---:|---:|
| WHO — AWaRe antibiotic book, 2022 | 1 | 697 |
| NICE — pneumonia NG250, hypertension NG136, type 2 diabetes NG28 | 3 | 247 |
| ICMR — type 1 diabetes 2022 and type 2 diabetes 2018 | 2 | 255 |
| CDC — sexually transmitted infections treatment guidelines, 2021 | 1 | 192 |
| **Total** | **7** | **1,391** |

The raw collection is **37.558 MiB** and exceeds both Phase 1 minima: at least
five PDFs and at least 300 pages. Every byte size, SHA-256 digest, PDF signature,
and page count is verified against the pinned catalog
[source_catalog.json](source_catalog.json).

- [Source manifest — JSON](artifacts/manifests/source_manifest.json) and
  [CSV](artifacts/manifests/source_manifest.csv): exact titles, versions, URLs,
  hashes, page counts, licence/terms notes, and access routes.
- [Source intake report](artifacts/reports/source_intake.md):
  totals, validation checks, selection rationale, and provenance notes.
- [Acquisition script](scripts/acquire_sources.py): idempotent download/verify
  workflow, including the public PMC access route for the CDC report.

Provenance note: `cdc.gov` and `stacks.cdc.gov` returned HTTP 403 to this host.
The same CDC MMWR report was downloaded from its PubMed Central mirror
(`PMC8344968`), and its PDF metadata identifies CDC as author and the STI
treatment guideline as title. All other PDFs came from official WHO IRIS, NICE,
or ICMR endpoints.

## Phase 2 status — extraction and cleaning

**Complete.** All seven PDFs were extracted page by page with `pypdf`, normalized
conservatively, filtered, and written as seven final cleaned documents in
[domain_corpus](domain_corpus).

| Stage | PDFs | TXT docs | Pages | Word tokens | Removed pages |
|---|---:|---:|---:|---:|---:|
| After extraction, before cleaning | 7 | 7 | 1,391 | 535,141 | 0 |
| After length filter | 7 | 7 | 1,360 | 534,945 | 31 |
| After deduplication | 7 | 7 | 1,358 | 534,266 | 2 |
| After English-language filter | 7 | 7 | 1,358 | 534,266 | 0 |

- **Extraction:** Every raw PDF page is preserved in
  `data/raw_text/<source_id>.txt` with its original 1-based number as a
  `[[PAGE NNNN]]` marker. There were zero extraction errors across 1,391 pages.
- **Conservative normalization:** NFKC compatibility normalization; repair of two
  WHO font glyph placeholders (`/g246` → `fi`, `/g248` → `fl`); private-use glyph
  removal; horizontal whitespace collapse. No clinical rewording or added facts.
- **Length filter:** retain documents with at least **2,000 word tokens** and
  pages with at least **30 word tokens**. All seven documents passed the document
  threshold. The 31 removed pages were blank pages, covers/front matter, running
  headers, image-only labels, or heading-only fragments; every removal preview is
  in the cleaning report.
- **Deduplication:** exact normalized hashing plus bottom-64 MinHash candidates
  over word 5-grams, confirmed by exact full-shingle Jaccard similarity at
  threshold **0.95**. No duplicate documents. Two later copies in NICE NG28 were
  removed: original page 78 (near-identical to p75) and p79 (near-identical to
  p76). The 0.95 cutoff is precision-oriented; sub-threshold WHO template repeats
  were retained conservatively and flagged for careful downstream use.
- **Language filter:** `langdetect 1.0.9`, seed 0, five spread 6,000-character
  windows per document, requiring at least three `en` windows and mean top
  probability ≥ 0.80. All seven documents passed with 5/5 English windows and
  probability 1.0.
- **Largest reduction:** the length filter removed 31 pages (and 196 word tokens),
  far more than deduplication (2 pages) or language filtering (0 pages).

The cleaned corpus retains **1,358 pages**, **534,266 word tokens**, and
**3,560,390 characters** across seven `.txt` files.

### Phase 2 artifacts

- [Corpus cleaning report](artifacts/reports/corpus_cleaning.md): full statistics,
  methods, justifications, removed-page previews, similarity candidates, and
  language-detection results.
- [Structured cleaning record](artifacts/manifests/corpus_cleaning.json),
  [stage totals CSV](artifacts/manifests/cleaning_stages.csv),
  [page disposition CSV](artifacts/manifests/page_disposition.csv), and
  [cleaned corpus manifest](artifacts/manifests/cleaned_corpus_manifest.csv).
- [Extraction summary](artifacts/reports/extraction_summary.json) and
  [extracted-page index](artifacts/manifests/extracted_pages.csv).
- [Extraction script](scripts/extract_pdf_text.py) and
  [cleaning script](scripts/clean_corpus.py).
- Final cleaned texts in [domain_corpus](domain_corpus), one per source.

`langdetect==1.0.9` is vendored only in the hidden workspace `.vendor/langdetect`
for this local run because package installation into the base interpreter was
sandbox-blocked. On a normal runtime, `pip install -r requirements.txt` provides
it; `clean_corpus.py` simply appends `.vendor` when present.

## Phase 3 status — bfloat16 baseline

**Runner and prompts implemented; measured baseline execution is pending the
T4/A100 runtime.** No baseline text or architecture number has been fabricated.

The locked [baseline prompt registry](prompts/baseline_prompts.json) contains:

| ID | Question type | Topic | Evidence |
|---|---|---|---|
| B01 | factual | First-line oral antibiotic and duration for non-severe hospital-acquired pneumonia in adults | NICE NG250, original PDF p27 |
| B02 | procedural | Home sick-day management in type 1 diabetes | ICMR Type 1 Diabetes 2022, original PDF pp136–137 |
| B03 | comparative | Clinic versus ABPM/HBPM thresholds and methods for confirming hypertension | NICE NG136, original PDF pp8–9 |

Each registry entry stores the exact prompt, source IDs, evidence pages, checked
source quotations, grading key points, and a reference answer. The three prompt
strings are locked and must be reused unchanged in B3 and C1. They are evaluation
prompts, not SFT training rows.

The [baseline runner](scripts/run_baseline.py) will, on a suitable GPU runtime:

1. validate the prompt registry and its evidence against the cleaned corpus;
2. load the pinned target model in **bfloat16**, without quantization or adapter;
3. measure and save total parameters, decoder layers, hidden size, and vocabulary
   size to `artifacts/baseline/architecture.json`;
4. generate the three prompts with greedy decoding and `max_new_tokens=150`,
   supplying only a user message (no experiment system prompt);
5. save raw outputs and compliance-wrapped final outputs to
   `artifacts/baseline/outputs.json`, `outputs.csv`, and a Markdown baseline
   report for B3/C1 reuse.

The wrapper saves the raw generation unchanged and appends the exact disclaimer
after generation only if it is absent. The tokenizer’s native chat template is
used; for Qwen2.5 it adds its own fixed default system line when no system role
is passed, and this is recorded explicitly per run.

### Current execution status

The actual [preflight record](artifacts/baseline/preflight.json) reports
`blocked_before_model_load`: `torch`, `transformers`, `accelerate`, and
`safetensors` are absent from the local interpreter, and the GTX 1650 has only
4.0 GiB VRAM versus the conservative 6 GiB baseline floor. **No**
`architecture.json`, `outputs.json`, `outputs.csv`, or `baseline_report.md`
exists until a real model run succeeds.

Run the validation and, in the provisioned GPU runtime, the measurement:

```powershell
python scripts/run_baseline.py --check-prompts
python scripts/run_baseline.py --preflight-only
python scripts/run_baseline.py
```

## Phase 4 status — instruction dataset

**Complete and verified.** The final [instruction_dataset.jsonl](instruction_dataset.jsonl)
contains **50 manually authored instruction-response pairs** grounded only in the
cleaned corpus. The same rows are split deterministically into
[40 training rows](data/train.jsonl) and [10 held-out evaluation rows](data/eval.jsonl).

| Question type | Pairs |
|---|---:|
| Factual | 20 |
| Procedural | 19 |
| Comparative | 11 |
| **Total** | **50** |

All seven source documents contribute all three question types. For example, WHO
AWaRe contributes dosing/treatment-length and stewardship factual items,
condition–action procedural items, and explicit comparisons; each clinical
guideline similarly spans the three types.

### Dataset quality controls

- **Manual, source-grounded authoring:** every row was written from the cited
  cleaned pages using the mandated authoring instruction: “Each response must be
  a concise 1–3 sentence answer in your own words. Do not copy text verbatim.”
  No external generation API was used and no external facts were added.
- **Length filter:** every substantive answer contains **≥30 word tokens**;
  observed minimum 30, mean 42.48, maximum 65. Every answer has exactly **two**
  substantive sentences, followed by the exact required disclaimer.
- **Exact disclaimer:** present once at the end of every one of the 50 responses.
- **Own-words audit:** the longest word-for-word run shared with the cited source
  is **7 words**; no row crosses the audit threshold of 8 words. The top shared
  phrases are short clinical/dosage expressions.
- **Template diversity:** ten explicit instruction-phrasing families are tracked.
  The largest families are `T03_dose_threshold_value` and
  `T08_explicit_comparison`, each 9/50 = **18%**. No template exceeds 20%; the
  fixed disclaimer is excluded from template counts because it is mandatory.
- **Near-duplicate and leakage checks:** zero exact duplicate instructions or
  responses; no exact baseline-prompt leakage; the closest instruction pair has
  3-gram Jaccard 0.210 and sequence similarity 0.669, below the audit flags.
- **Provenance:** each row includes source file, pinned original PDF page(s),
  short source quotations, question type, template ID, and split. Every evidence
  quotation was matched to the cited cleaned page; generic phrase matches on
  unrelated pages were excluded by pinning the intended context pages.
- **Target-tokenizer length:** using the actual pinned Qwen2.5-1.5B-Instruct
  `tokenizer.json`, plain instruction + response content averages **111.52 tokens**
  (min 81, max 162), before chat-template control tokens. Response content
  including disclaimer averages 77.58 tokens.
- **Split:** fixed seed **42**; source-stratified random sampling with
  largest-remainder allocation and seeded rejection sampling so all three
  question types occur in the evaluation set. The first qualifying draw was used.
  Train/evaluation counts are exactly 40/10 and the splits are disjoint.
- **Spot-check:** 15 randomly sampled rows (seed 20261218) were reviewed against
  their original PDF pages; **15/15 passed** factual correctness, completeness,
  own-words phrasing, and exact-disclaimer checks.

### Phase 4 artifacts

- [Dataset quality report](artifacts/reports/dataset_quality.md) and
  [structured audit](artifacts/manifests/dataset_audit.json).
- [Random spot-check sample](artifacts/manifests/spot_check_sample.json) and
  [spot-check findings](artifacts/reports/spot_check.md).
- [Target-tokenizer length audit](artifacts/reports/tokenizer_length_audit.json).
- [Flat dataset review CSV](artifacts/manifests/dataset_rows.csv),
  [authored source pairs](data/authored_pairs.json), and
  [build/audit script](scripts/build_instruction_dataset.py).
- Final [JSONL](instruction_dataset.jsonl), [train split](data/train.jsonl), and
  [evaluation split](data/eval.jsonl).

## Phase 5 status — QLoRA Adapter B

**Training pipeline implemented and validated; GPU execution is pending.** The
[train_adapter.py](scripts/train_adapter.py) script is locked to **Adapter B**
and the single training split. It does not create an adapter when preflight
fails.

Implemented training path:

1. Validate `data/train.jsonl` (40 rows) and `data/eval.jsonl` (10 rows), verify
   disjoint splits and exact disclaimers. Only the 40 training rows are used.
2. Load the pinned target with 4-bit NF4 via `BitsAndBytesConfig(...,
   bnb_4bit_compute_dtype=torch.bfloat16)`, with bfloat16 weight loading and
   `prepare_model_for_kbit_training`.
3. Attach exactly one LoRA adapter: **B**, `r=16`, `lora_alpha=32`,
   `target_modules=["q_proj", "v_proj"]`, dropout 0.05, bias none,
   `CAUSAL_LM`.
4. Apply the target tokenizer's native chat template. Prompt tokens are masked
   with label `-100`; loss is computed only on assistant response tokens,
   including the mandatory disclaimer and assistant end token. The token-prefix
   boundary is handled robustly for BPE merges.
5. Train with the configured hyperparameters: effective batch size 4
   (1 × gradient accumulation 4), learning rate 2e-4, 3 epochs, cosine schedule,
   warmup ratio 0.05, max gradient norm 0.3, paged AdamW 8-bit, gradient
   checkpointing, maximum sequence length 1024, global seed 42. This is
   **10 optimizer steps per epoch / 30 expected optimizer steps**.
6. Save the LoRA adapter under `artifacts/adapter_b/`, plus training summary,
   per-step loss history JSON/CSV, per-example prompt/assistant/total token
   counts, adapter file hashes, and a QLoRA training report for the notebook.

### Current execution status

Local validation passes: 40 train rows, 10 disjoint evaluation rows, all with
exactly one exact disclaimer. The [QLoRA preflight record](artifacts/training/preflight.json)
reports `blocked_before_model_load` because:

- `torch`, `transformers`, `peft`, `bitsandbytes`, and `accelerate` are absent
  from the local interpreter;
- the GTX 1650 has 4.0 GiB VRAM, below the conservative 8 GiB QLoRA planning
  floor for the 1.5B target and training overhead.

**No trained adapter, `training_summary.json`, loss history, or
`qlora_training.md` exists until a real GPU run succeeds.** The local tokenizer
length audit estimates a mean of 110.22 content tokens per training example
(range 81–162), before chat-template control tokens, so the 1,024-token limit
has ample headroom.

Run:

```powershell
python scripts/train_adapter.py --check-data
python scripts/train_adapter.py --preflight-only
python scripts/train_adapter.py
```

## Phase 6 status — Adapter B versus baseline evaluation

**Evaluation pipeline implemented and validated; measured comparison is pending
the upstream Phase 3 baseline and Phase 5 trained adapter.** The
[evaluate_adapter.py](scripts/evaluate_adapter.py) script implements Part B3.

When prerequisites are present it will:

1. Verify the locked baseline prompt registry SHA-256 and confirm the saved
   baseline outputs were generated from those exact three prompts with the
   required greedy decoding and target revision.
2. Verify Adapter B's saved configuration/weights and completed training
   summary. It will not accept a different adapter or an untrained directory.
3. Load the same base target in **bfloat16**, attach **Adapter B in inference
   mode**, and generate the same three prompts with identical settings
   (`max_new_tokens=150`, greedy, no sampling, seed 42, only a user message).
   Evaluation uses bfloat16 base + LoRA rather than 4-bit inference to match the
   baseline precision and isolate the adaptation effect; this choice is recorded
   explicitly.
4. Save raw and compliance-wrapped adapter outputs in JSON and CSV using the same
   deterministic disclaimer wrapper as the baseline.
5. Produce an objective side-by-side table: generated-token counts and delta,
   latency, whether raw output contained the disclaimer, disclaimer-wrapper
   application, output-limit hits, and a raw-token overlap diagnostic. These are
   not treated as accuracy measures.
6. Produce a prompt-by-prompt review report containing the reference answer,
   expected key points, both raw/final responses, and a structured
   `qualitative_review_template.json` for scoring correctness, terminology,
   completeness, and hallucinations and stating which response is preferred.
   Those clinical-quality judgments remain explicitly pending human review; the
   script never invents scores.

### Current execution status

The locked three-prompt check passes. The actual
[evaluation preflight record](artifacts/evaluation/preflight.json) reports
`blocked_before_model_load` for nine blockers: missing `torch`, `transformers`,
`peft`, and `accelerate`; missing baseline `outputs.json` and
`architecture.json`; missing adapter configuration/weights and training summary;
and only 4.0 GiB local VRAM versus the conservative 6 GiB bfloat16 evaluation
floor.

**No adapter outputs, comparison metrics, report, or qualitative review template
exists until the baseline and training have actually been run.** No result has
been fabricated.

Run, in order, in the T4/A100 runtime:

```powershell
python scripts/evaluate_adapter.py --check-prompts
python scripts/evaluate_adapter.py --preflight-only
python scripts/evaluate_adapter.py
```

## Phase 7 status — decoding strategy benchmark (Part C1)

**Benchmark pipeline implemented and validated; measured generation is pending.**
[benchmark_decoding.py](scripts/benchmark_decoding.py) runs the base target in
bfloat16 on the same three locked prompts, with no adapter and
`max_new_tokens=150`.

Seven timed configurations are frozen in `CONFIG.decoding`:

| Strategy | Sampling | Key settings |
|---|---|---|
| Greedy | No | one beam |
| Beam search | No | 4 beams, one returned sequence, early stopping |
| Top-K | Yes | `top_k=50`, `top_p=1.0`, temperature 1.0 |
| Top-P | Yes | `top_p=0.9`, `top_k=0`, temperature 1.0 |
| Temperature low | Yes | temperature 0.3, `top_k=0`, `top_p=1.0` |
| Temperature medium | Yes | temperature 0.7, `top_k=0`, `top_p=1.0` |
| Temperature high | Yes | temperature 1.2, `top_k=0`, `top_p=1.0` |

All use repetition penalty 1.0, one return sequence, the target tokenizer, seed
42, and only a user message. This produces **21 timed runs** (3 prompts × 7
configurations).

Implementation details:

- One warm-up generation (`max_new_tokens=2`) is excluded from all measurements.
- Timing covers `model.generate()` only after CUDA synchronisation; load and
  tokenization are excluded. Each run records elapsed seconds and
  tokens/sec = generated tokens / elapsed seconds, plus peak GPU memory, EOS
  status, and whether the token cap was reached without EOS.
- Raw generations are saved unchanged. The exact disclaimer is appended only
  when absent and is not counted toward `max_new_tokens` or timing.
- The script saves every raw/final text, all 21 run records, per-configuration
  summaries (mean/min/max tokens, mean time and throughput, raw length,
  distinct-2 surface diversity), a Markdown report with the full outputs and
  speeds, and a structured deployment-analysis template.
- The required ~100-word deployment recommendation is **left pending author
  analysis** for a reason: it must cite the actual measured outputs and speeds.
  No safety or accuracy claim is inferred from speed or surface diversity.

### Current execution status

Configuration validation passes: 3 prompts, 7 strategies, 21 expected runs. The
actual [decoding preflight](artifacts/benchmark_runs/decoding_preflight.json)
reports `blocked_before_model_load` because `torch`, `transformers`, and
`accelerate` are unavailable locally and the GTX 1650 has only 4.0 GiB VRAM
versus the conservative 6 GiB bfloat16 floor.

**Only the preflight file exists. No decoding outputs, speed measurements,
summary, report, or completed deployment analysis has been fabricated.**

Run in the provisioned T4/A100 runtime:

```powershell
python scripts/benchmark_decoding.py --check-config
python scripts/benchmark_decoding.py --preflight-only
python scripts/benchmark_decoding.py
```

`--overwrite` is required only when intentionally replacing existing timing
outputs. Pass `--overwrite` on the final run only if rerunning deliberately;
preserve the first complete run otherwise.

## Phase 8 status — speculative decoding (Part C2)

**Deliberation-strategy benchmark implemented and validated; model execution is
pending.** [benchmark_speculative.py](scripts/benchmark_speculative.py) uses the
pinned target `Qwen/Qwen2.5-1.5B-Instruct` and the smaller same-family draft
`Qwen/Qwen2.5-0.5B-Instruct`, both at their frozen revisions and in bfloat16.

Planned measured comparison:

1. Load the target alone on CUDA and time greedy target-only generation for all
   three locked C1 prompts (`max_new_tokens=150`, seed 42, no adapter).
2. Keep the target resident, load the smaller draft on the **same CUDA device**,
   and verify both are simultaneously resident. The pinned weight-only estimate
   is 2.875 GiB target + 0.920 GiB draft = **3.796 GiB**, excluding KV cache,
   logits/activations, and CUDA context; the script records actual allocated,
   free, and peak CUDA memory rather than relying on this estimate.
3. Run the same three prompts through Transformers' standard draft-assisted
   decoding (`assistant_model=draft`, `num_assistant_tokens=5`) with greedy
   decoding and the same token cap. Use a separate excluded two-token warm-up
   for each condition.
4. Record latency, generated tokens, tokens/sec, peak VRAM, EOS/token-cap status,
   token IDs, raw/final outputs, and any assistant acceptance metadata exposed
   by the installed Transformers version.
5. Compare target-only versus assisted outputs **exactly**. Report the number of
   token-ID and raw-text matches; do not assume the algorithm guarantees
   identical outputs or claim losslessness without the check.
6. Save JSON/CSV run records and `artifacts/reports/speculative_decoding.md`
   with per-prompt and aggregate throughput gain, latency reduction, memory-fit
   evidence, output examples, and a structured observations template.

### Current execution status

The pinned pair and three locked prompts pass config validation. The actual
[speculative preflight](artifacts/benchmark_runs/speculative_preflight.json)
reports `blocked_before_model_load` because `torch`, `transformers`, and
`accelerate` are unavailable locally and the GTX 1650's 4.0 GiB VRAM is below
the conservative 8 GiB planning floor for loading both models with KV-cache and
activation headroom.

**Only the preflight exists. No timing, memory-fit measurement, generated text,
quality-equivalence result, or observation has been fabricated.**

Run in the planned T4/A100 runtime:

```powershell
python scripts/benchmark_speculative.py --check-config
python scripts/benchmark_speculative.py --preflight-only
python scripts/benchmark_speculative.py
```

The optional `--num-assistant-tokens` defaults to 5 and must be kept the same
for the reported assisted runs. `--overwrite` is only for a deliberate rerun
when outputs already exist.

## Phase 9 status — 4-bit quantization and production cost (Part C3)

**Benchmark and cost pipeline implemented and validated; measured execution is
pending.** [benchmark_quantization_cost.py](scripts/benchmark_quantization_cost.py)
implements all required C3 configurations plus the optional extension.

### Prompt-set resolution

The brief is internally inconsistent here: C1/C2 specify the **three B3
prompts**, whereas C3 explicitly says to benchmark **“the same 10 domain
prompts”** with the best C1 decoding strategy. To honour the literal C3 count
without altering the locked three-prompt C1/C2 registry, Phase 9 adds
[production_prompts.json](prompts/production_prompts.json) with registry ID
`production_cost_10`: **all 10 held-out evaluation instructions** from
`data/eval.jsonl`, covering all seven source documents and all three question
types. They were never used for training. All Phase 9 configurations use these
same ten fixed prompts, and the bfloat16 baseline is measured fresh on them for
a matched comparison; it is explicitly not the separate three-prompt Part A
artifact.

### Strategy selection gate

No default “best” strategy is assumed. After inspecting the actual C1 outputs,
pass the selected name explicitly, for example `--strategy greedy`. Preflight
requires completed C1 measured outputs containing all three B3 prompts for that
strategy. A multi-beam selection is blocked because Transformers
`assistant_model` assisted generation does not support beam search; another
documented speculative method would be needed if beam search were selected.

### Configurations measured on all 10 prompts

| Label | Model / deployment |
|---|---|
| `bf16_base_target_only` | Fresh matched base target in bfloat16, no adapter |
| `nf4_base_target_only` | Same target loaded with exact NF4 configuration, no adapter |
| `nf4_base_plus_speculative` | NF4 base target plus bfloat16 Qwen2.5-0.5B draft assistance |
| `nf4_adapter_b_target_only` | Optional extension: NF4 base + Adapter B |
| `nf4_adapter_b_plus_speculative` | Optional extension: NF4 base + Adapter B + draft assistance |

The quantization configuration is exactly
`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
bnb_4bit_compute_dtype=torch.bfloat16)`. Every configuration uses the same ten
prompts, selected best strategy, seed 42, and `max_new_tokens=150`.

For each prompt it saves raw and final text, token IDs, generated tokens,
elapsed seconds, tokens/sec, peak CUDA allocated VRAM, EOS/cap status, and any
assistant metadata. All models are measured sequentially on one CUDA device;
both-model configurations are kept resident together and their actual allocated
memory is recorded. Target-only bfloat16 is measured alone, and the NF4-only
measurement occurs before the draft is loaded.

### Cost and quality outputs

- Cost per 1M tokens uses the exact formula
  `(1,000,000 ÷ throughput_tok_per_sec) ÷ 3600 × hourly_rate` with **₹3.50/hr
  for T4** (primary frozen profile) and also the A100 rate **₹12.00/hr**.
- The report renders the required three-row table and objective changes in peak
  VRAM, throughput, and T4 cost versus bfloat16.
- Token-ID/raw-text exact-match counts and mean raw word Jaccard are saved as
  surface-equivalence evidence. They are not treated as clinical quality
  scores. The template asks for manual correctness/terminology/completeness/
  hallucination review and the required 2–3 sentence recommendation citing
  measured cost and any quality trade-off.
- Optional Adapter B runs require completed B3 adapter outputs and compare
  NF4+Adapter with/without speculation against the base NF4 versions.

### Current execution status

Production prompt validation passes: 10 unique held-out IDs, seven sources, all
three question types. The [quantization preflight](artifacts/benchmark_runs/quantization_preflight.json)
reports `blocked_before_model_load` because `torch`, `transformers`,
`accelerate`, and `bitsandbytes` are missing locally; the GTX 1650 has 4.0 GiB
versus the conservative 8 GiB floor; C1 measured outputs are missing; and no
best strategy has been selected. The optional extension additionally requires a
trained adapter and completed B3 outputs when requested.

**Only `quantization_preflight.json` and the locked prompt registry exist. No
VRAM, throughput, cost value, recommendation, or optional-extension result has
been fabricated.**

Run after a successful Phase 7:

```powershell
python scripts/benchmark_quantization_cost.py --check-config
python scripts/benchmark_quantization_cost.py --strategy <selected-best-strategy> --preflight-only
python scripts/benchmark_quantization_cost.py --strategy <selected-best-strategy>
# Optional extension, only after Adapter B and B3 outputs exist:
python scripts/benchmark_quantization_cost.py --strategy <selected-best-strategy> --include-adapter-extension
```

## Phase 10 status — notebook, HTML, and submission packaging

**Assembly and packaging executed; GPU-dependent content remains explicitly
pending.** Two standard-library builders make the deliverable reproducible:

- [build_notebook.py](scripts/build_notebook.py) writes
  [assignment1b.ipynb](assignment1b.ipynb) and its self-contained
  [assignment1b.html](assignment1b.html). It embeds the verified Markdown reports,
  real preflight records, the locked prompts, frozen hyperparameters, and
  three actually captured code-cell outputs: execution status, cleaned-corpus
  totals, and instruction-dataset statistics. HTML is rendered from the same
  notebook cells with visible outputs and no external assets.
- [build_submission.py](scripts/build_submission.py) first refreshes the notebook
  and HTML, then builds the `submission/` folder, `submission_manifest.json`,
  `SUBMISSION_STATUS.md`, and the
  [ZIP archive](Assignment1B_V4_Submission.zip). The package includes the four
  required deliverables, reproducibility code, prompt registries, reports,
  manifests, and the train/eval/authored data evidence. It omits raw PDFs, raw
  text, caches, and temporary environments.

The notebook contains Part A source/corpus evidence, baseline protocol and
preflight, Part B1 dataset report/spot-check and examples, Part B2 training
protocol, Part B3 evaluation protocol, Part C1–C3 benchmark protocols/settings,
conclusions, and appendices with **all 13 final locked prompts** (3
baseline/evaluation plus 10 production-cost prompts), frozen hyperparameters,
and reproduction commands.

**Current package state:** `partial_gpu_results_pending`,
`ready_as_complete_graded_submission: false`. Six GPU-dependent measured reports
are absent and both the notebook and HTML say so in their status cells/sections.
Completed corpus and dataset evidence is populated with actual values. No GPU
output, loss, timing, VRAM, cost, recommendation, or detailed GPU-phase inference
has been invented. The builder is dynamic: after real runs produce the report
files, rerunning `python scripts/build_submission.py` refreshes the notebook,
HTML, manifest, status warning, and archive.

## Frozen choices

| Setting | Choice |
|---|---|
| Project | `Assignment1B-V4-ClinicalProtocolLookup` |
| Variant / domain | V4 — Clinical Protocol Lookup |
| Planned benchmark GPU | NVIDIA T4, 16 GB class (15 GiB reported), INR 3.50/hr |
| Alternative GPU | NVIDIA A100, INR 12.00/hr |
| Target model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Target revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Draft model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Draft revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Tokenizer | Target model’s tokenizer, pinned by the target revision |
| Adapter | B: `r=16`, `lora_alpha=32`, `q_proj` and `v_proj` |
| Base precision | `bfloat16` |
| QLoRA quantization | NF4 |
| Global/split seed | 42 |
| Dataset target | 50 pairs: 40 train / 10 evaluation |
| Minimum response length | 30 words |
| Maximum template share | 20% |
| C1 decoding configurations | 7 per prompt: greedy, beam, top-k, top-p, 3 temperatures |
| Generation cap | `max_new_tokens=150` for required benchmark runs |
| Corpus document threshold | 2,000 word tokens |
| Corpus page threshold | 30 word tokens |
| Near-duplicate Jaccard threshold | 0.95 |

The model revisions were pinned to the Hugging Face commits observed during
Phase 0 setup. The Phase 8 script explicitly compares the downloaded target and
draft tokenizers' full vocabularies and special tokens at runtime and refuses
assisted decoding if they differ.

The required disclaimer is kept as data in `CONFIG.dataset.disclaimer`:

> This output is for educational/reference purposes only and must not replace
> professional clinical judgment.

## Project layout

```text
.
├── config.py                         # single source of truth for experiment choices
├── reproducibility.py                # Python/NumPy/PyTorch/Transformers seeding
├── requirements.txt                  # runtime dependencies
├── source_catalog.json               # curated, hash-pinned raw PDF catalog
├── scripts/
│   ├── environment_check.py          # scaffold + RNG checks + environment capture
│   ├── acquire_sources.py            # PDF acquisition, verification, manifests
│   ├── extract_pdf_text.py           # page-by-page extraction + conservative repair
│   ├── clean_corpus.py               # length, dedup, language filters + reports
│   ├── run_baseline.py               # prompt/runtime validation + bfloat16 baseline
│   ├── build_instruction_dataset.py  # append disclaimer, audit, split, report
│   ├── audit_token_lengths.py        # pinned target-tokenizer length audit
│   ├── train_adapter.py              # data/runtime checks + single-adapter QLoRA
│   ├── evaluate_adapter.py           # baseline-vs-adapter B3 three-prompt evaluation
│   ├── benchmark_decoding.py         # Part C1 seven-config decoding benchmark
│   ├── benchmark_speculative.py      # Part C2 target-only vs draft-assisted benchmark
│   ├── benchmark_quantization_cost.py # Part C3 NF4 VRAM/throughput/cost + optional extension
│   ├── build_notebook.py             # artifact-driven notebook + HTML builder
│   └── build_submission.py           # manifest + submission folder + ZIP builder
├── artifacts/
│   ├── adapter_b/                    # learned adapter will go here
│   ├── benchmark_runs/               # timing/output records for Parts C
│   ├── baseline/                     # preflight; measured outputs after GPU run
│   ├── training/                     # QLoRA preflight/logs/summary after GPU run
│   ├── evaluation/                   # adapter outputs, metrics, review template
│   ├── manifests/                    # source, extraction, and cleaning audit tables
│   └── reports/
│       ├── environment.json / .md    # Phase 0 environment record
│       ├── source_intake.md          # source collection totals and provenance
│       ├── extraction_summary.json   # raw extraction statistics and repairs
│       ├── corpus_cleaning.md        # filters, before/after totals, justification
│       ├── dataset_quality.md        # 50-pair dataset audit and coverage
│       ├── spot_check.md             # 15 randomly sampled manual checks
│       ├── tokenizer_length_audit.json
│       ├── decoding_comparison.md    # measured table + pending 100-word analysis
│       ├── speculative_decoding.md   # measured throughput/latency/quality report
│       └── quantization_cost.md      # measured VRAM/throughput/cost + pending recommendation
├── data/
│   ├── raw_pdfs/                     # seven verified source PDFs
│   ├── raw_text/                     # seven page-marked unfiltered text files
│   ├── authored_pairs.json           # manual bodies, evidence, no disclaimer yet
│   ├── train.jsonl                   # 40-row train split
│   └── eval.jsonl                    # 10-row evaluation split
├── domain_corpus/                    # seven final cleaned .txt files
├── prompts/                          # locked 3-prompt baseline + locked 10-prompt production
├── instruction_dataset.jsonl         # final 50-row dataset with prompt metadata
├── chat_app.py                       # local inference engine, browser API, and CLI chat
├── chat_ui.html                      # offline vanilla HTML/CSS/JS chat frontend
├── run_chat_windows.cmd              # Windows launcher: web / cli / check
├── run_chat_linux.sh                 # Linux Bash launcher: web / cli / check
├── assignment1b.ipynb                # generated notebook with real saved outputs
├── assignment1b.html                 # visible-output HTML export (no external assets)
├── submission/                       # packaged deliverables + manifest/status
└── Assignment1B_V4_Submission.zip    # ready-to-open partial package; refresh after GPU runs
```

Only `config.py` should define experiment-wide choices. Later scripts import
`CONFIG` rather than duplicating model IDs, seeds, thresholds, paths, or the
disclaimer.

## Reproduce the corpus

From this directory:

```powershell
python scripts/acquire_sources.py
python scripts/extract_pdf_text.py
python scripts/clean_corpus.py
python scripts/environment_check.py
```

- `acquire_sources.py` downloads missing pinned PDFs or verifies existing ones
  against hashes, page counts, and byte sizes. A clean download of the CDC report
  uses the public PMC mirror because CDC rejects this host with HTTP 403.
- `extract_pdf_text.py` writes `data/raw_text/*.txt` with original page markers
  and records extraction statistics/repairs.
- `clean_corpus.py` applies length → deduplication → language filters, writes
  `domain_corpus/*.txt`, and refreshes all cleaning reports. It is deterministic.
- `environment_check.py` creates missing directories, validates `CONFIG`, checks
  RNG repeatability, and refreshes `artifacts/reports/environment.json`/`.md`.
- `build_instruction_dataset.py` validates the authored pairs against the cleaned
  corpus, appends the exact disclaimer, runs the length/template/duplication/
  provenance audits, makes the fixed-seed split, and writes all three JSONL
  files. `audit_token_lengths.py` reproduces the target-tokenizer length audit
  using the pinned cached tokenizer JSON.
- `train_adapter.py --check-data` validates the train/eval split and disclaimers;
  `train_adapter.py --preflight-only` records the GPU/dependency preflight.
  Without those flags it performs 4-bit QLoRA training of Adapter B and writes
  the adapter, losses, and measured training summaries. It exits before model
  load when preflight fails.
- `evaluate_adapter.py --check-prompts` revalidates the three locked prompts;
  `--preflight-only` checks baseline outputs, adapter/training artifacts, runtime,
  and GPU. With no flags it generates the adapter responses under the same
  settings as baseline and writes objective metrics plus the blank qualitative
  review template. It never fabricates missing outputs or scores.
- `benchmark_decoding.py --check-config` validates the seven frozen strategies
  and three prompts; `--preflight-only` records the runtime/GPU check. With no
  flags it runs the 21 timed generations and writes full outputs, speed tables,
  and the pending deployment-analysis template. `--overwrite` is required only
  for a deliberate rerun when outputs already exist.
- `benchmark_speculative.py --check-config` validates the pinned smaller draft
  against the target using the same three prompts. `--preflight-only` records
  dependency and memory-fit readiness. With no flags it loads both models
  together in bfloat16, measures target-only and draft-assisted greedy
  generation, checks exact output equivalence, and writes memory/timing reports.
- `benchmark_quantization_cost.py --check-config` validates the locked
  ten-prompt held-out production registry. With `--strategy <best>` it verifies
  the C1 measurements, and with `--include-adapter-extension` also requires
  completed adapter/B3 outputs. A real run measures bfloat16, NF4, and
  NF4+speculative (plus optional adapter configurations), records VRAM and
  throughput, computes the specified cost formula, and writes the pending
  manual quality/recommendation template.

For notebook or script work:

```python
from config import CONFIG
from reproducibility import seed_everything

seed_everything(CONFIG.seed)
```

`PYTHONHASHSEED` only controls hash randomization when set before interpreter
start. PyTorch seeding becomes active once PyTorch is installed; the environment
report shows `torch` seeding as `null`/`None` when that package is absent.

## GPU runtime setup for model phases

In a T4 or A100 runtime with a CUDA-enabled PyTorch build:

```bash
python -m pip install -r requirements.txt
python scripts/environment_check.py
```

Before starting model-dependent phases, confirm the refreshed report shows:

- `dependencies_ready_for_model_phases: true`;
- `local_gpu_meets_planned_profile: true` with at least 15 GiB total VRAM for
  the T4 profile (or explicitly switch the recorded execution profile to A100
  before measuring cost);
- `model_execution_ready_locally: true`;
- Python, NumPy, and PyTorch seeding repeatable.

Then execute the real baseline with `python scripts/run_baseline.py` and confirm
that all three judged artifacts exist. Next run `python scripts/train_adapter.py`
and confirm that `artifacts/adapter_b/` contains a saved LoRA adapter and that
the training summary/loss report were produced. This completes the GPU portion
of **Phase 5**.

Then run `python scripts/evaluate_adapter.py`. After it generates the three
adapter responses, read `artifacts/reports/adapter_evaluation.md`, score
correctness/terminology/completeness/hallucinations in
`artifacts/evaluation/qualitative_review_template.json`, and add the detailed
comparison inference to the notebook for Part B3.

Next run `python scripts/benchmark_decoding.py`. After the 21 timed generations
finish, read `artifacts/reports/decoding_comparison.md`, check the generated
texts and speeds, and write the required approximately 100-word evidence-based
deployment recommendation in
`artifacts/benchmark_runs/deployment_analysis_template.json`. That completes
**Phase 7 / Part C1**.

Next run `python scripts/benchmark_speculative.py`. It measures target-only and
draft-assisted generation on the same three prompts, confirms both models fit
on the GPU together, and reports latency/throughput change and exact output
equivalence. Read `artifacts/reports/speculative_decoding.md` and complete
`artifacts/benchmark_runs/speculative_observations_template.json` with the
observed speed and quality evidence. That completes **Phase 8 / Part C2**.

After C1 results exist, choose the best decoding strategy and run
`python scripts/benchmark_quantization_cost.py --strategy <name>`. To include
the optional production extension, add `--include-adapter-extension` after
Adapter B and B3 outputs exist. Review `artifacts/reports/quantization_cost.md`
and the saved raw responses, complete
`artifacts/benchmark_runs/production_quality_review_template.json`, and add the
required 2–3 sentence cost/quality recommendation to the notebook. That
completes **Phase 9 / Part C3**.

**Phase 10 assembly:** rerun `python scripts/build_submission.py` after the GPU
reports and manual review/recommendation files exist. It refreshes
`assignment1b.ipynb`, `assignment1b.html`, the `submission/` package,
`submission_manifest.json`, `SUBMISSION_STATUS.md`, and
`Assignment1B_V4_Submission.zip`. The current build is intentionally marked
partial because the six measured GPU reports do not exist yet. Do not change the
target model, tokenizer, locked baseline or production prompts, or training
rows after baseline outputs are recorded.

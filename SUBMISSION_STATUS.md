# Assignment 1B — submission package status

Package built at `2026-12-17T22:20:19+00:00` by `scripts/build_submission.py`.

## Required deliverables in this package

| Brief requirement | File / directory | State |
|---|---|---|
| 1. Python notebook with output | `assignment1b.ipynb` | Present. Actual outputs for completed local stages; GPU stages explicitly marked pending. |
| 2. HTML export with outputs visible | `assignment1b.html` | Present. Rendered from the same notebook cells, with visible code outputs and reports. |
| 3. Final instruction dataset | `instruction_dataset.jsonl` | Complete: 50 manually authored, ground-checked pairs; 40 train / 10 held-out eval. |
| 4. Cleaned domain corpus | `domain_corpus/*.txt` | Complete: seven cleaned text documents. |

## Important completeness warning

**This is a partial submission build, not a fully executed assignment.**
The notebook and HTML are structurally complete and contain all implemented
protocols, locked prompts, settings, and real completed evidence. However, the
following GPU-dependent measured reports are absent because the local machine
cannot run the models:

- Baseline bfloat16 (A2)
- QLoRA Adapter B (B2)
- Adapter comparison (B3)
- Decoding benchmark (C1)
- Speculative decoding (C2)
- Quantization and cost (C3)

For those stages the notebook shows actual preflight blocker records rather than
model outputs. No measured baseline, adapter quality comparison, decoding timing,
speculative throughput, quantization VRAM, cost, or qualitative inference has
been invented. Do not present this partial build as a complete graded submission.

## Stage evidence

| Stage | Saved execution status | Measured report present |
|---|---|---|
| Baseline bfloat16 (A2) | `blocked_before_model_load` | no |
| QLoRA Adapter B (B2) | `blocked_before_model_load` | no |
| Adapter comparison (B3) | `blocked_before_model_load` | no |
| Decoding benchmark (C1) | `blocked_before_model_load` | no |
| Speculative decoding (C2) | `blocked_before_model_load` | no |
| Quantization and cost (C3) | `blocked_before_model_load` | no |

## Manual review artifacts

| Review / recommendation | Template present |
|---|---|
| adapter_evaluation | no — requires measured outputs first |
| deployment_analysis | no — requires measured outputs first |
| speculative_observations | no — requires measured outputs first |
| production_quality | no — requires measured outputs first |

## How to finish after a real T4/A100 run

From the original project root (not this packaged copy), run in order:

```bash
python -m pip install -r requirements.txt
python scripts/environment_check.py
python scripts/run_baseline.py
python scripts/train_adapter.py
python scripts/evaluate_adapter.py
python scripts/benchmark_decoding.py
python scripts/benchmark_speculative.py
python scripts/benchmark_quantization_cost.py --strategy <measured-best-strategy>
# Optional extension after Adapter B + B3 outputs exist:
python scripts/benchmark_quantization_cost.py --strategy <measured-best-strategy> --include-adapter-extension
python scripts/build_submission.py
```

Then fill the manual review/recommendation templates with evidence from the actual
outputs, update the narrative where needed, and rerun `scripts/build_submission.py`.
That rebuild refreshes the notebook/HTML, evidence manifest, and ZIP automatically.

## Package contents

- Four required deliverables at package root plus `domain_corpus/`.
- Reproducibility code (`scripts/`, `config.py`, `reproducibility.py`, `requirements.txt`).
- Locked prompt registries (`prompts/`).
- All saved reports, manifests, preflights, and measured outputs available at build time (`artifacts/`).
- Training/evaluation split and authored-pair source (`data/` subset).
- `submission_manifest.json` with byte sizes, SHA-256 hashes, stage completeness, and outstanding items.

Raw PDFs, downloaded raw text, tokenizer cache, virtual environments, and temporary
files are not duplicated in the package; their hashes/provenance remain in the saved
source catalog and manifests.

#!/usr/bin/env python3
"""Assemble the submission notebook and a self-contained HTML export.

The builder uses only the Python standard library. It embeds the verified
Markdown reports and preflight records that exist now. GPU-dependent sections
show the real preflight blockers until the actual measured report files exist;
no training, generation, memory, speed, or cost result is simulated.

After the GPU scripts have produced their reports, rerun this builder (or
``scripts/build_submission.py``) to refresh the notebook and HTML with those
measured results.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import html
import io
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402


NOTEBOOK_PATH = ROOT / "assignment1b.ipynb"
HTML_PATH = ROOT / "assignment1b.html"

GPU_STAGES = [
    ("Baseline bfloat16 (A2)", "artifacts/baseline/preflight.json", "artifacts/reports/baseline_report.md"),
    ("QLoRA Adapter B (B2)", "artifacts/training/preflight.json", "artifacts/reports/qlora_training.md"),
    ("Adapter comparison (B3)", "artifacts/evaluation/preflight.json", "artifacts/reports/adapter_evaluation.md"),
    ("Decoding benchmark (C1)", "artifacts/benchmark_runs/decoding_preflight.json", "artifacts/reports/decoding_comparison.md"),
    ("Speculative decoding (C2)", "artifacts/benchmark_runs/speculative_preflight.json", "artifacts/reports/speculative_decoding.md"),
    ("Quantization and cost (C3)", "artifacts/benchmark_runs/quantization_preflight.json", "artifacts/reports/quantization_cost.md"),
]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def json_dump_pretty(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def demote_markdown_headings(text: str) -> str:
    """Put an embedded report below the enclosing notebook section."""

    return re.sub(r"^(#{1,5}) ", lambda match: "#" + match.group(1) + " ", text, flags=re.MULTILINE)


def md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def execute_simple_cell(source: str) -> str:
    """Execute a read-only stdlib notebook cell to capture its actual stdout."""

    namespace: dict[str, Any] = {}
    buffer = io.StringIO()
    previous = Path.cwd()
    import os

    try:
        os.chdir(ROOT)
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, "<submission-notebook-cell>", "exec"), namespace, namespace)
    finally:
        os.chdir(previous)
    return buffer.getvalue()


class NotebookBuilder:
    def __init__(self) -> None:
        self.cells: list[dict[str, Any]] = []
        self.execution_count = 0

    def markdown(self, text: str) -> None:
        if text.strip():
            self.cells.append(md_cell(text))

    def embedded_report(self, path: Path) -> None:
        self.markdown(demote_markdown_headings(read_text(path).strip()))

    def code(self, source: str, expected_output: str | None = None) -> None:
        actual = execute_simple_cell(source) if expected_output is None else expected_output
        self.execution_count += 1
        self.cells.append(
            {
                "cell_type": "code",
                "execution_count": self.execution_count,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": actual.splitlines(keepends=True) or [""],
                    }
                ],
                "source": source.strip("\n").splitlines(keepends=True),
            }
        )

    def notebook(self) -> dict[str, Any]:
        return {
            "cells": self.cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {"name": "python", "version": "3.12"},
                "title": "Assignment 1B — V4 Clinical Protocol Lookup",
                "artifact_snapshot_builder": "scripts/build_notebook.py",
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }


def preflight_markdown(label: str, preflight_rel: str, report_rel: str, report_title: str) -> str:
    report_path = ROOT / report_rel
    preflight_path = ROOT / preflight_rel
    if report_path.is_file():
        return (
            f"**Execution evidence:** the measured report `{report_rel}` is present and is "
            "reproduced in full below.\n\n"
            "<details><summary>Latest preflight/status record (historical; measured report is authoritative)</summary>\n\n"
            f"`{preflight_rel}`\n\n</details>"
        )
    if not preflight_path.is_file():
        return (
            f"**Execution evidence:** no measured {label} report exists, and no preflight record "
            "was found. This section is blocked and is not represented as completed."
        )
    record = json.loads(read_text(preflight_path))
    blockers = record.get("blockers", [])
    lines = [
        f"**Execution evidence:** no measured {report_title} exists. The recorded state is "
        f"`{record.get('execution_status', 'unknown')}`.",
        "",
        f"Preflight record: `{preflight_rel}` (checked `{record.get('checked_at_utc', 'unknown')}`).",
        "",
        "Recorded blockers before the attempt to load a model:",
        "",
    ]
    lines.extend(f"- {item}" for item in blockers)
    if not blockers:
        lines.append("- No blocker recorded; the report still needs to be generated by a real run.")
    lines.extend(
        [
            "",
            "The protocol is implemented, but **no measured outputs, metrics, scores, or "
            "inferences are presented for this stage**. These blockers are actual saved evidence, "
            "not placeholder model results.",
        ]
    )
    return "\n".join(lines)


def corpus_snapshot_code() -> str:
    return """
import csv
from pathlib import Path

manifest = Path("artifacts/manifests/cleaned_corpus_manifest.csv")
rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
print(f"Retained cleaned documents: {len(rows)}")
print(f"Original PDF pages: {sum(int(r['pdf_pages']) for r in rows):,}")
print(f"Retained cleaned pages: {sum(int(r['retained_pages']) for r in rows):,}")
print(f"Raw extracted word tokens: {sum(int(r['raw_word_tokens']) for r in rows):,}")
print(f"Final cleaned word tokens: {sum(int(r['final_word_tokens']) for r in rows):,}")
print()
print(f"{'Document ID':<28} {'Pages':>8} {'Final words':>12}")
print("-" * 52)
for r in rows:
    print(f"{r['id']:<28} {int(r['retained_pages']):>8} {int(r['final_word_tokens']):>12,}")
""".strip("\n")


def dataset_snapshot_code() -> str:
    return """
import json
from collections import Counter
from pathlib import Path

def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

rows = load("instruction_dataset.jsonl")
train = load("data/train.jsonl")
eval_rows = load("data/eval.jsonl")
print(f"Total pairs: {len(rows)} | train: {len(train)} | held-out eval: {len(eval_rows)}")
print("Question types:", dict(Counter(r["question_type"] for r in rows)))
print("Split counts:", dict(Counter(r["split"] for r in rows)))
templates = Counter(r["template_id"] for r in rows)
top_id, top_count = templates.most_common(1)[0]
print(f"Template families: {len(templates)} | largest: {top_id} = {top_count}/{len(rows)} ({top_count/len(rows):.0%})")
print("Source counts:", dict(Counter(r["source_id"] for r in rows)))
print("All rows include exact disclaimer:", all(r["response"].endswith("professional clinical judgment.") for r in rows))
print()
first = train[0]
print(f"First training row {first['id']} — {first['question_type']}")
print("Instruction:", first["instruction"])
print("Response:", first["response"])
""".strip("\n")


def status_snapshot_code() -> str:
    return """
from pathlib import Path
import json

root = Path.cwd()
stages = [
    ("Baseline bfloat16 (A2)", "artifacts/baseline/preflight.json", "artifacts/reports/baseline_report.md"),
    ("QLoRA Adapter B (B2)", "artifacts/training/preflight.json", "artifacts/reports/qlora_training.md"),
    ("Adapter comparison (B3)", "artifacts/evaluation/preflight.json", "artifacts/reports/adapter_evaluation.md"),
    ("Decoding benchmark (C1)", "artifacts/benchmark_runs/decoding_preflight.json", "artifacts/reports/decoding_comparison.md"),
    ("Speculative decoding (C2)", "artifacts/benchmark_runs/speculative_preflight.json", "artifacts/reports/speculative_decoding.md"),
    ("Quantization and cost (C3)", "artifacts/benchmark_runs/quantization_preflight.json", "artifacts/reports/quantization_cost.md"),
]
print(f"{'Stage':<28} {'Saved status / evidence':<47}")
print("-" * 77)
for stage, preflight_rel, report_rel in stages:
    preflight_path = root / preflight_rel
    report_path = root / report_rel
    if report_path.exists():
        state = "MEASURED REPORT PRESENT"
    elif preflight_path.exists():
        state = json.loads(preflight_path.read_text(encoding="utf-8")).get("execution_status", "unknown")
    else:
        state = "NO EXECUTION RECORD"
    print(f"{stage:<28} {state:<47}")
""".strip("\n")


def build_notebook() -> Path:
    b = NotebookBuilder()
    report_states = [
        ("baseline", GPU_STAGES[0][2]),
        ("training", GPU_STAGES[1][2]),
        ("evaluation", GPU_STAGES[2][2]),
        ("decoding", GPU_STAGES[3][2]),
        ("speculative", GPU_STAGES[4][2]),
        ("quantization", GPU_STAGES[5][2]),
    ]
    missing_measured = [name for name, rel in report_states if not (ROOT / rel).is_file()]
    measured_all = not missing_measured
    if measured_all:
        status_sentence = (
            "All six GPU-dependent measured report files are present. Manual quality judgments, "
            "recommendations, and final notebook interpretation must still be reviewed before "
            "submission."
        )
    else:
        status_sentence = (
            "This build contains actual outputs for the completed corpus, source, dataset, audit, "
            "and reproducibility stages. It also contains real preflight records for the six "
            "GPU-dependent stages. **Those stages have not executed locally; their measured "
            "results are missing and are explicitly marked pending below.** No model output, "
            "loss curve, timing, memory reading, cost, or qualitative score has been fabricated."
        )
    b.markdown(
        f"""
# Assignment 1B — V4 Clinical Protocol Lookup

### Submission notebook with visible outputs

**Build snapshot:** `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`

{status_sentence}

This notebook is generated from the files in the project by `scripts/build_notebook.py`.
The exported `assignment1b.html` is rendered from the same notebook cells. Code-cell
outputs below are genuine reads of saved artifacts; rendered Markdown reports are
copied without changing their measured values.

**Submission status:** completed and verified evidence covers Part A source/corpus,
Part B1 instruction dataset, reproducibility, and audits. Part A Step 2 baseline,
Part B2 QLoRA training, Part B3 adapter comparison, and Parts C1–C3 inference
experiments await a CUDA runtime with sufficient VRAM. Details and blockers are in
their sections and in `README.md`.
"""
    )
    b.markdown("## Execution snapshot — what is measured and what is blocked")
    b.code(status_snapshot_code())

    # ---------------- Part A ----------------
    b.markdown(
        """
# Part A — Domain data collection and cleaning

## A1 — Source intake and cleaned corpus

The task requires at least five domain PDFs, page-by-page extraction, and length,
deduplication, and language filters. The executed source and cleaning reports are
embedded below with their measured counts and justification.
"""
    )
    if (ROOT / "artifacts/reports/source_intake.md").is_file():
        b.embedded_report(ROOT / "artifacts/reports/source_intake.md")
    b.markdown("### Cleaned-corpus evidence snapshot")
    b.code(corpus_snapshot_code())
    if (ROOT / "artifacts/reports/corpus_cleaning.md").is_file():
        b.embedded_report(ROOT / "artifacts/reports/corpus_cleaning.md")
    if (ROOT / "artifacts/reports/environment.md").is_file():
        b.markdown("## Reproducibility environment record")
        b.embedded_report(ROOT / "artifacts/reports/environment.md")
    else:
        b.markdown("## Reproducibility environment record\n\nThe environment report was not found.")

    # ---------------- Baseline ----------------
    b.markdown(
        """
# Part A Step 2 — bfloat16 baseline model output

The three locked prompts are reproduced verbatim in Appendix A. They use no
user-supplied system prompt, greedy decoding, and `max_new_tokens=150`. The baseline
runner measures architecture and saves raw/final outputs if the model runtime is
available.
"""
    )
    b.markdown(preflight_markdown("baseline", GPU_STAGES[0][1], GPU_STAGES[0][2], "baseline report"))
    if (ROOT / GPU_STAGES[0][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[0][2])

    # ---------------- Part B1 ----------------
    b.markdown(
        """
# Part B1 — Instruction dataset creation

The final dataset was authored manually from cited cleaned passages. The quality
report includes grounding, length, disclaimer, verbatim-overlap, template-balance,
near-duplicate, split, and tokenizer checks. The random spot-check is included
because detailed validation evidence is part of the task.
"""
    )
    b.markdown("### Dataset evidence snapshot")
    b.code(dataset_snapshot_code())
    if (ROOT / "artifacts/reports/dataset_quality.md").is_file():
        b.embedded_report(ROOT / "artifacts/reports/dataset_quality.md")
    if (ROOT / "artifacts/reports/spot_check.md").is_file():
        b.embedded_report(ROOT / "artifacts/reports/spot_check.md")

    # ---------------- Part B2 ----------------
    adapter = CONFIG.adapter
    train = CONFIG.training
    b.markdown(
        f"""
# Part B2 — QLoRA fine-tuning of Adapter B

Only one adapter configuration is trained: **Adapter {adapter.name}**, `r={adapter.r}`,
`lora_alpha={adapter.lora_alpha}`, target modules `{', '.join(adapter.target_modules)}`,
dropout {adapter.lora_dropout}, bias `{adapter.bias}`, task `{adapter.task_type}`.

| Training setting | Frozen value |
|---|---|
| Target | `{CONFIG.model.target_id}` at `{CONFIG.model.target_revision}` |
| Base / compute precision | bfloat16 / 4-bit NF4 bfloat16 compute |
| Training rows | 40 train only; 10 held-out eval excluded |
| Effective batch | {train.per_device_train_batch_size} per device × {train.gradient_accumulation_steps} accumulation = {train.per_device_train_batch_size * train.gradient_accumulation_steps} |
| Learning rate | {train.learning_rate} |
| Epochs | {train.num_train_epochs} |
| LR schedule / warm-up | {train.lr_scheduler_type} / {train.warmup_ratio} |
| Optimizer / max grad norm | {train.optimizer} / {train.max_grad_norm} |
| Max sequence length | {train.max_seq_length} |
| Gradient checkpointing | {train.gradient_checkpointing} |
| Global seed | {CONFIG.seed} |
| Loss masking | assistant-only; prompt labels −100; disclaimer included in assistant targets |
"""
    )
    b.markdown(preflight_markdown("QLoRA training", GPU_STAGES[1][1], GPU_STAGES[1][2], "training report"))
    if (ROOT / GPU_STAGES[1][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[1][2])

    # ---------------- Part B3 ----------------
    b.markdown(
        """
# Part B3 — Adapter B compared with the baseline

The implemented evaluator uses the same three locked prompts and generation
settings. It compares raw/final outputs and records objective timing, token,
disclaimer, and surface-overlap evidence. Clinical correctness, terminology,
completeness, and hallucination judgments are explicitly left to manual review.
"""
    )
    b.markdown(preflight_markdown("adapter evaluation", GPU_STAGES[2][1], GPU_STAGES[2][2], "adapter evaluation report"))
    if (ROOT / GPU_STAGES[2][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[2][2])
        b.markdown(
            "The reviewer must complete `artifacts/evaluation/qualitative_review_template.json` "
            "from actual outputs and source evidence before claiming a quality difference or preference."
        )

    # ---------------- Part C1 ----------------
    b.markdown(
        """
# Part C1 — Decoding strategy and sampling comparison

All seven frozen configurations run on the same three baseline prompts with
`max_new_tokens=150`. One warm-up per condition is excluded. Speed is measured around
`model.generate()` only; the full generated text is saved for each prompt and setting.
The selected deployment strategy must be supported by the measured table and the
approximately 100-word analysis, not assumed in advance.
"""
    )
    decoding_rows = "\n".join(
        f"| {cfg.name} | {cfg.do_sample} | {cfg.num_beams} | {cfg.top_k} | {cfg.top_p} | {cfg.temperature} | {cfg.repetition_penalty} |"
        for cfg in CONFIG.decoding
    )
    b.markdown(
        "| Strategy | do_sample | beams | top_k | top_p | temperature | repetition penalty |\n"
        "|---|---|---|---:|---:|---:|---:|\n" + decoding_rows
    )
    b.markdown(preflight_markdown("decoding benchmark", GPU_STAGES[3][1], GPU_STAGES[3][2], "decoding report"))
    if (ROOT / GPU_STAGES[3][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[3][2])
        b.markdown(
            "The reviewer must write the required approximately 100-word evidence-based deployment "
            "recommendation in `artifacts/benchmark_runs/deployment_analysis_template.json` before "
            "claiming Part C1 analysis complete."
        )

    # ---------------- Part C2 ----------------
    b.markdown(
        f"""
# Part C2 — Speculative decoding

The pinned draft is `{CONFIG.model.draft_id}` at `{CONFIG.model.draft_revision}`,
smaller than the target `{CONFIG.model.target_id}`. Both base models are loaded in
bfloat16 on the same CUDA device. The script times target-only and draft-assisted
greedy generation on the same three prompts, records actual simultaneous memory, and
checks exact token-ID/raw-text equivalence. Pinned parameter counts imply weight-only
sizes 2.875 GiB target + 0.920 GiB draft = 3.796 GiB, excluding KV caches, activations,
logits, and CUDA context. No memory-fit or speed claim is accepted without actual
measurement.
"""
    )
    b.markdown(preflight_markdown("speculative benchmark", GPU_STAGES[4][1], GPU_STAGES[4][2], "speculative report"))
    if (ROOT / GPU_STAGES[4][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[4][2])
        b.markdown(
            "Complete `artifacts/benchmark_runs/speculative_observations_template.json` with "
            "measured throughput/latency, any quality difference, and when draft assistance helps."
        )

    # ---------------- Part C3 ----------------
    b.markdown(
        f"""
# Part C3 — 4-bit NF4 quantization and production cost

**Prompt-count resolution.** C1/C2 require three B3 prompts; C3 explicitly requires
"the same 10 domain prompts". Phase 9 therefore uses a locked ten-prompt production
registry made from all ten held-out evaluation instructions. All configurations below
use those ten prompts, including a fresh matched bfloat16 baseline.

| Configuration | Meaning |
|---|---|
| `bf16_base_target_only` | matched bfloat16 base, no adapter |
| `nf4_base_target_only` | NF4 base, no adapter |
| `nf4_base_plus_speculative` | NF4 base + bfloat16 draft |
| `nf4_adapter_b_target_only` | optional extension: NF4 + Adapter B |
| `nf4_adapter_b_plus_speculative` | optional extension: NF4 + Adapter B + draft |

Quantized loading uses exactly `BitsAndBytesConfig(load_in_4bit=True,
bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`.
The selected "best" strategy must come from actual C1 results and be passed explicitly
to the benchmark; nothing assumes greedy is best before measurement.

**Cost formula:** `(1,000,000 ÷ throughput_tok_per_sec) ÷ 3600 × hourly_rate`.
Primary T4 rate is ₹{CONFIG.execution_profile.hourly_rate_inr:.2f}/hour; A100 alternative
is ₹{CONFIG.execution_profile.alternative_hourly_rate_inr:.2f}/hour. The required
recommendation is 2–3 sentences citing measured cost and quality trade-off.
"""
    )
    b.markdown(preflight_markdown("quantization benchmark", GPU_STAGES[5][1], GPU_STAGES[5][2], "quantization report"))
    if (ROOT / GPU_STAGES[5][2]).is_file():
        b.embedded_report(ROOT / GPU_STAGES[5][2])
        b.markdown(
            "Complete `artifacts/benchmark_runs/production_quality_review_template.json` with "
            "manual quality judgments and the 2–3 sentence evidence-based deployment recommendation."
        )

    # ---------------- Conclusions / limitations ----------------
    b.markdown(
        """
# Conclusions, limitations, and what remains before submission

## Claims supported now

- The domain corpus was acquired, page-extracted, cleaned, and audited; measured
  before/after statistics and provenance are in the embedded reports.
- The 50-row instruction dataset was manually authored from cited cleaned pages,
  validated, split 40/10 with fixed seed, tokenizer-audited, and spot-checked.
- The source/cleaning/dataset work is reproducible through saved scripts and manifests.

## Claims not supported yet

- No baseline completion, QLoRA loss curve/trained adapter, adapter-comparison result,
  decoding timing/text table, speculative throughput/memory result, or quantization/cost
  figure exists on this local machine.
- The preflight blockers are real: the local interpreter lacks the ML packages and the
  GTX 1650 exposes 4.0 GiB VRAM. Planned experiments require the T4/A100 runtime.
- No qualitative recommendation or detailed inference for a GPU-dependent phase is
  written before its output exists. The PDFs require detailed inferences; pending
  reviewer templates identify exactly what evidence must be read and recorded.

## Submission checklist

| Required deliverable | State in this build |
|---|---|
| Python notebook with outputs | Present; actual outputs for completed stages; GPU stages explicitly pending |
| HTML export with visible outputs | Present; rendered from this notebook |
| `instruction_dataset.jsonl` | Complete, 50 pairs |
| `domain_corpus/*.txt` | Complete, seven cleaned text files |

Rerun the GPU scripts in README order, fill the manual review/recommendation templates
from measured outputs, then rebuild this notebook and package. A partial build must not
be represented as a fully executed assignment.
"""
    )

    # ---------------- Appendix A ----------------
    baseline_registry = json.loads(read_text(CONFIG.prompts.baseline_registry))
    production_registry = json.loads(read_text(CONFIG.prompts.production_registry))
    prompt_lines = [
        "# Appendix A — Final locked prompts",
        "",
        "## A.1 Three baseline/evaluation prompts (B01–B03)",
        "",
        "These exact strings are used for the bfloat16 baseline, Adapter B comparison, and C1/C2. "
        "No experiment-supplied system prompt is used.",
        "",
    ]
    for prompt in baseline_registry["prompts"]:
        prompt_lines.extend(
            [
                f"### {prompt['id']} — {prompt['question_type']}",
                "",
                "Sources: " + ", ".join(prompt["source_ids"]) + "; original PDF pages: "
                + ", ".join(str(page) for page in prompt["evidence_pages"]) + ".",
                "",
                "> " + prompt["prompt"],
                "",
            ]
        )
    prompt_lines.extend(
        [
            "## A.2 Ten production-cost prompts (Part C3)",
            "",
            "These are all ten held-out evaluation instructions, locked before any measured "
            "Part C benchmark. Only the instruction is sent to the model; scoring references are not included.",
            "",
        ]
    )
    for prompt in production_registry["prompts"]:
        prompt_lines.extend(
            [
                f"### {prompt['id']} — {prompt['question_type']}",
                "",
                "Source: " + ", ".join(prompt["source_ids"]) + "; held-out split: eval.",
                "",
                "> " + prompt["prompt"],
                "",
            ]
        )
    b.markdown("\n".join(prompt_lines))

    # ---------------- Appendix B ----------------
    training = asdict(CONFIG.training)
    b.markdown(
        f"""
# Appendix B — Key frozen experiment settings

| Setting | Value |
|---|---|
| Variant / domain | {CONFIG.variant} — {CONFIG.domain} |
| Target model | `{CONFIG.model.target_id}` |
| Target revision | `{CONFIG.model.target_revision}` |
| Draft model | `{CONFIG.model.draft_id}` |
| Draft revision | `{CONFIG.model.draft_revision}` |
| Tokenizer | target model tokenizer, pinned target revision |
| Generation cap | `max_new_tokens={CONFIG.max_new_tokens}` |
| Global/split seed | {CONFIG.seed} |
| Evaluation split size | {CONFIG.dataset.eval_count} held out of {CONFIG.dataset.expected_pairs} total dataset pairs |
| Adapter | {CONFIG.adapter.name}: r={CONFIG.adapter.r}, alpha={CONFIG.adapter.lora_alpha}, targets={', '.join(CONFIG.adapter.target_modules)}, dropout={CONFIG.adapter.lora_dropout} |
| QLoRA quantization | 4-bit NF4, bfloat16 compute |
| Training optimizer | {training['optimizer']} |
| Planned paid GPU | {CONFIG.execution_profile.gpu_label}, {CONFIG.execution_profile.vram_gib:g} GiB class, ₹{CONFIG.execution_profile.hourly_rate_inr:.2f}/hr |
| Cost alternative | {CONFIG.execution_profile.alternative_gpu_label}, ₹{CONFIG.execution_profile.alternative_hourly_rate_inr:.2f}/hr |

All decoding settings are listed in the Part C1 table. Dynamic timestamps, measured
counts, and exact model outputs are stored in the artifacts referenced by each section.
"""
    )

    # ---------------- Appendix C ----------------
    b.markdown(
        """
# Appendix C — Reproduction and artifact map

Run the completed local stages from the project root:

```powershell
python scripts/acquire_sources.py
python scripts/extract_pdf_text.py
python scripts/clean_corpus.py
python scripts/build_instruction_dataset.py
python scripts/audit_token_lengths.py
python scripts/environment_check.py
```

Run the remaining measured stages in a T4/A100 runtime, in dependency order:

```powershell
python scripts/run_baseline.py
python scripts/train_adapter.py
python scripts/evaluate_adapter.py
python scripts/benchmark_decoding.py
python scripts/benchmark_speculative.py
python scripts/benchmark_decoding.py --check-config
# After reading C1 results, pass the actual selected strategy name:
python scripts/benchmark_quantization_cost.py --strategy <selected-best-strategy>
# Optional extension only after Adapter B and B3 outputs exist:
python scripts/benchmark_quantization_cost.py --strategy <selected-best-strategy> --include-adapter-extension
python scripts/build_submission.py
```

## Local chat application

After the model runtime is installed (and optionally Adapter B is trained), the
project also provides a local reference assistant with both a browser UI and a
CLI. It loads the pinned target directly and uses Adapter B automatically when
saved adapter weights exist; every reply is wrapped with the mandatory disclaimer.

```bat
:: Windows
run_chat_windows.cmd          (browser UI; default)
run_chat_windows.cmd cli      (terminal chat)
run_chat_windows.cmd check    (dependency check only)
```

```bash
# Linux
./run_chat_linux.sh           # browser UI; default
./run_chat_linux.sh cli       # terminal chat
./run_chat_linux.sh check     # dependency check only
```

Direct invocation: `python chat_app.py --cli` or `python chat_app.py` for the
browser UI. Default address is `http://127.0.0.1:7860/`; use `--no-open` on a
headless server. This local demo is not a medical device and does not replace the
measured benchmark results required by the assignment.

The full command reference, preconditions, and measured-versus-pending status are in
`README.md`. Structured machine-readable evidence is under `artifacts/`; final required
deliverables are copied into the submission package by `scripts/build_submission.py`.
"""
    )

    notebook = b.notebook()
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    HTML_PATH.write_text(render_notebook_html(notebook), encoding="utf-8", newline="\n")
    print(f"Notebook: {NOTEBOOK_PATH} ({NOTEBOOK_PATH.stat().st_size:,} bytes, {len(b.cells)} cells)")
    print(f"HTML: {HTML_PATH} ({HTML_PATH.stat().st_size:,} bytes)")
    if missing_measured:
        print("Measured reports missing (expected at this checkpoint): " + ", ".join(missing_measured))
    else:
        print("All six GPU-dependent measured reports are present.")
    return NOTEBOOK_PATH


# ---------------------------------------------------------------------------
# Small deterministic Markdown -> HTML renderer for the generated notebook.
# It supports exactly the constructs used by the project reports.
# ---------------------------------------------------------------------------

INLINE_CODE_RE = re.compile(r"`([^`]+)`")
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
LIST_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
LIST_OL_RE = re.compile(r"^(\s*)\d+\.\s+(.*)$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def inline_markdown(text: str) -> str:
    codeparts: list[str] = []

    def save_code(match: re.Match[str]) -> str:
        codeparts.append("<code>" + html.escape(match.group(1)) + "</code>")
        return f"\x00CODE{len(codeparts) - 1}\x00"

    text = INLINE_CODE_RE.sub(save_code, text)
    escaped = html.escape(text, quote=False)

    def link_repl(match: re.Match[str]) -> str:
        label = match.group(1)
        target = html.escape(match.group(2), quote=True)
        return f'<a href="{target}">{label}</a>'

    escaped = LINK_RE.sub(link_repl, escaped)
    escaped = BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = ITALIC_RE.sub(r"<em>\1</em>", escaped)
    escaped = escaped.replace("&amp;#124;", "&#124;")
    escaped = escaped.replace("&lt;br&gt;", "<br>")
    for index, part in enumerate(codeparts):
        escaped = escaped.replace(f"\x00CODE{index}\x00", part)
    return escaped


def split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|")
    if "|" not in line or "-" not in stripped:
        return False
    cells = [cell.strip() for cell in stripped.split("|")]
    return all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells)


def render_markdown(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            output.append("<p>" + inline_markdown(" ".join(line.strip() for line in paragraph)) + "</p>")
            paragraph = []

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush_paragraph()
            i += 1
            continue
        if line.lstrip().startswith("```"):
            flush_paragraph()
            language = line.strip().strip("`").strip()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].lstrip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{html.escape(language)}"' if language else ""
            output.append(f"<pre><code{cls}>" + html.escape("\n".join(code_lines)) + "</code></pre>")
            continue
        heading = HEADING_RE.match(line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            output.append(f"<h{level}>{inline_markdown(heading.group(2).strip())}</h{level}>")
            i += 1
            continue
        if line.strip() in {"---", "***"}:
            flush_paragraph()
            output.append("<hr />")
            i += 1
            continue
        if "|" in line and i + 1 < len(lines) and is_table_separator(lines[i + 1]):
            flush_paragraph()
            headers = split_table_row(line)
            separators = split_table_row(lines[i + 1])
            aligns = []
            for item in separators:
                if item.startswith(":") and item.endswith(":"):
                    aligns.append("center")
                elif item.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            parts = ["<div class=\"table-wrap\"><table><thead><tr>"]
            for col, header in enumerate(headers):
                align = aligns[col] if col < len(aligns) else "left"
                parts.append(f'<th style="text-align:{align}">{inline_markdown(header)}</th>')
            parts.append("</tr></thead><tbody>")
            for row in rows:
                parts.append("<tr>")
                for col in range(len(headers)):
                    cell = row[col] if col < len(row) else ""
                    align = aligns[col] if col < len(aligns) else "left"
                    parts.append(f'<td style="text-align:{align}">{inline_markdown(cell)}</td>')
                parts.append("</tr>")
            parts.append("</tbody></table></div>")
            output.append("".join(parts))
            continue
        if line.startswith(">"):
            flush_paragraph()
            quotes: list[str] = []
            while i < len(lines) and lines[i].startswith(">"):
                content = lines[i][1:]
                if content.startswith(" "):
                    content = content[1:]
                quotes.append(content)
                i += 1
            output.append("<blockquote>" + inline_markdown(" ".join(q for q in quotes if q.strip())) + "</blockquote>")
            continue
        unordered = LIST_UL_RE.match(line)
        ordered = LIST_OL_RE.match(line)
        if unordered or ordered:
            flush_paragraph()
            is_ordered = ordered is not None
            pattern = LIST_OL_RE if is_ordered else LIST_UL_RE
            tag = "ol" if is_ordered else "ul"
            items: list[str] = []
            while i < len(lines):
                m = pattern.match(lines[i])
                if m:
                    items.append(m.group(2).strip())
                    i += 1
                    # Continuation lines (indented and not another list marker)
                    while i < len(lines) and lines[i].startswith("  ") and not pattern.match(lines[i]):
                        if not lines[i].strip():
                            break
                        items[-1] += " " + lines[i].strip()
                        i += 1
                elif not lines[i].strip() and i + 1 < len(lines) and pattern.match(lines[i + 1]):
                    i += 1
                else:
                    break
            output.append(f"<{tag}>" + "".join(f"<li>{inline_markdown(item)}</li>" for item in items) + f"</{tag}>")
            continue
        paragraph.append(line)
        i += 1
    flush_paragraph()
    return "\n".join(output)


def render_notebook_html(notebook: dict[str, Any]) -> str:
    body: list[str] = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "markdown":
            body.append('<section class="cell markdown-cell">' + render_markdown("".join(cell["source"])) + "</section>")
        else:
            prompt = f"In [{cell.get('execution_count', ' ')}]:"
            body.append(
                '<section class="cell code-cell">'
                f'<div class="prompt">{prompt}</div>'
                '<pre class="input"><code>'
                + html.escape("".join(cell["source"]))
                + "</code></pre>"
                + f'<div class="output-label">Out [{cell.get("execution_count", " ")}]:</div>'
            )
            for output in cell.get("outputs", []):
                if output.get("output_type") == "stream":
                    body.append('<pre class="output"><code>' + html.escape("".join(output.get("text", []))) + "</code></pre>")
                elif output.get("output_type") == "error":
                    body.append("<pre class=\"error\">" + html.escape("\n".join(output.get("traceback", []))) + "</pre>")
            body.append("</section>")
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Assignment 1B — V4 Clinical Protocol Lookup</title>
<style>
:root {{ --ink:#14243b; --muted:#52647a; --line:#d9e2ec; --paper:#ffffff; --bg:#eef3f8; --accent:#0f766e; --code:#f5f7fa; --warn:#8a4b08; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:"Segoe UI",Arial,sans-serif; line-height:1.55; }}
main {{ max-width:1180px; margin:28px auto; padding:0 22px 60px; }}
.page-head {{ background:linear-gradient(125deg,#0f766e,#164e63); color:white; padding:24px 30px; border-radius:14px 14px 0 0; }}
.page-head h1 {{ margin:0 0 6px; font-size:1.55rem; }}
.page-head p {{ margin:0; opacity:.9; }}
.notebook {{ background:var(--paper); border:1px solid var(--line); border-top:0; border-radius:0 0 14px 14px; padding:24px 30px 44px; }}
.cell {{ margin:18px 0; }}
.markdown-cell h1 {{ font-size:1.7rem; border-bottom:2px solid var(--line); padding-bottom:.3em; margin-top:2rem; color:#12354b; }}
.markdown-cell h2 {{ font-size:1.35rem; margin-top:1.8rem; color:#155e75; }}
.markdown-cell h3 {{ font-size:1.12rem; margin-top:1.45rem; color:#1e3a5f; }}
.markdown-cell p {{ margin:.55rem 0; }}
.markdown-cell code, .code-cell code {{ font-family:Consolas,"Courier New",monospace; }}
.markdown-cell :not(pre) > code {{ background:#edf2f7; padding:.1em .32em; border-radius:4px; font-size:.9em; }}
pre {{ overflow-x:auto; padding:13px 15px; border-radius:8px; background:var(--code); border:1px solid var(--line); font-size:.85rem; line-height:1.45; }}
blockquote {{ border-left:4px solid #14b8a6; margin:.8rem 0; padding:.35rem 1rem; color:#28465b; background:#f0fdfa; }}
table {{ border-collapse:collapse; width:100%; font-size:.9rem; }}
.table-wrap {{ overflow-x:auto; margin:.8rem 0; }}
th {{ background:#12354b; color:#fff; padding:7px 9px; border:1px solid #7d96a8; }}
td {{ padding:7px 9px; border:1px solid var(--line); vertical-align:top; }}
tbody tr:nth-child(even) {{ background:#f7fafc; }}
ul, ol {{ margin:.5rem 0; padding-left:1.6rem; }}
li {{ margin:.25rem 0; }}
.code-cell {{ border:1px solid var(--line); border-radius:8px; padding:10px 14px 12px; background:#fcfdff; }}
.prompt, .output-label {{ font-family:Consolas,monospace; font-size:.8rem; color:var(--accent); font-weight:600; margin-top:8px; }}
.input {{ margin:6px 0 0; border-left:4px solid #0f766e; background:#f0fdfa; }}
.output {{ border-left:4px solid #64748b; }}
.error {{ border-left:4px solid #b91c1c; background:#fef2f2; }}
a {{ color:#0f766e; }}
hr {{ border:0; border-top:1px solid var(--line); margin:1.6rem 0; }}
footer {{ color:var(--muted); font-size:.82rem; padding:14px 4px; }}
@media print {{ body {{ background:white; }} main {{ max-width:none; margin:0; padding:0; }} .notebook {{ border:0; }} pre, table, blockquote {{ break-inside:avoid; }} }}
</style>
</head>
<body>
<main>
<div class="page-head">
<h1>Assignment 1B — V4 Clinical Protocol Lookup</h1>
<p>Notebook HTML export · outputs rendered from persisted artifacts · generated {html.escape(generated)}</p>
</div>
<div class="notebook">
{chr(10).join(body)}
</div>
<footer>Generated by scripts/build_notebook.py. Pending GPU-dependent stages are explicitly marked; no missing result is simulated.</footer>
</main>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build_notebook()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

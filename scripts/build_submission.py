#!/usr/bin/env python3
"""Build the final notebook/HTML, submission folder, manifest, and ZIP archive.

The package always includes the four required submission deliverables. It records
honestly whether GPU-dependent measured reports exist. This local build has those
stages pending; after a real T4/A100 run produces the reports, rerun this script
to refresh the notebook, HTML, evidence inventory, and archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_notebook  # noqa: E402


PACKAGE_DIR = ROOT / "submission"
ARCHIVE_PATH = ROOT / "Assignment1B_V4_Submission.zip"
ARCHIVE_ROOT = "Assignment1B_V4_Submission"
SINGLE_FILES = [
    "assignment1b.ipynb",
    "assignment1b.html",
    "instruction_dataset.jsonl",
    "README.md",
    "config.py",
    "reproducibility.py",
    "requirements.txt",
    "source_catalog.json",
    "chat_app.py",
    "chat_ui.html",
    "run_chat_windows.cmd",
    "run_chat_linux.sh",
    ".gitignore",
]
DATA_FILES = [
    "data/train.jsonl",
    "data/eval.jsonl",
    "data/authored_pairs.json",
]
DIRECTORIES = ["domain_corpus", "prompts", "scripts", "artifacts"]
MANUAL_REVIEW_FILES = [
    ("adapter_evaluation", "artifacts/evaluation/qualitative_review_template.json"),
    ("deployment_analysis", "artifacts/benchmark_runs/deployment_analysis_template.json"),
    ("speculative_observations", "artifacts/benchmark_runs/speculative_observations_template.json"),
    ("production_quality", "artifacts/benchmark_runs/production_quality_review_template.json"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gpu_stage_status() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, preflight_rel, report_rel in build_notebook.GPU_STAGES:
        preflight_path = ROOT / preflight_rel
        report_path = ROOT / report_rel
        status = "no_execution_record"
        if preflight_path.is_file():
            try:
                status = json.loads(preflight_path.read_text(encoding="utf-8")).get(
                    "execution_status", "unknown"
                )
            except (OSError, json.JSONDecodeError):
                status = "unreadable_preflight"
        rows.append(
            {
                "stage": label,
                "preflight_path": preflight_rel,
                "report_path": report_rel,
                "measured_report_present": report_path.is_file(),
                "preflight_status": status,
            }
        )
    return rows


def submission_status_markdown(
    built_at: str,
    gpu_rows: list[dict[str, Any]],
    manual_rows: list[dict[str, Any]],
) -> str:
    missing = [row["stage"] for row in gpu_rows if not row["measured_report_present"]]
    lines = [
        "# Assignment 1B — submission package status",
        "",
        f"Package built at `{built_at}` by `scripts/build_submission.py`.",
        "",
        "## Required deliverables in this package",
        "",
        "| Brief requirement | File / directory | State |",
        "|---|---|---|",
        "| 1. Python notebook with output | `assignment1b.ipynb` | Present. Actual outputs for completed local stages; GPU stages explicitly marked pending. |",
        "| 2. HTML export with outputs visible | `assignment1b.html` | Present. Rendered from the same notebook cells, with visible code outputs and reports. |",
        "| 3. Final instruction dataset | `instruction_dataset.jsonl` | Complete: 50 manually authored, ground-checked pairs; 40 train / 10 held-out eval. |",
        "| 4. Cleaned domain corpus | `domain_corpus/*.txt` | Complete: seven cleaned text documents. |",
        "",
        "## Important completeness warning",
        "",
    ]
    if missing:
        lines.extend(
            [
                "**This is a partial submission build, not a fully executed assignment.**",
                "The notebook and HTML are structurally complete and contain all implemented",
                "protocols, locked prompts, settings, and real completed evidence. However, the",
                "following GPU-dependent measured reports are absent because the local machine",
                "cannot run the models:",
                "",
            ]
        )
        lines.extend(f"- {name}" for name in missing)
        lines.extend(
            [
                "",
                "For those stages the notebook shows actual preflight blocker records rather than",
                "model outputs. No measured baseline, adapter quality comparison, decoding timing,",
                "speculative throughput, quantization VRAM, cost, or qualitative inference has",
                "been invented. Do not present this partial build as a complete graded submission.",
            ]
        )
    else:
        lines.append(
            "All six GPU-dependent measured report files are present. Review the manual "
            "quality judgments and recommendations before final submission."
        )
    lines.extend(
        [
            "",
            "## Stage evidence",
            "",
            "| Stage | Saved execution status | Measured report present |",
            "|---|---|---|",
        ]
    )
    for row in gpu_rows:
        lines.append(
            f"| {row['stage']} | `{row['preflight_status']}` | "
            f"{'yes' if row['measured_report_present'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Manual review artifacts",
            "",
            "| Review / recommendation | Template present |",
            "|---|---|",
        ]
    )
    for row in manual_rows:
        lines.append(f"| {row['name']} | {'yes' if row['present'] else 'no — requires measured outputs first'} |")
    lines.extend(
        [
            "",
            "## How to finish after a real T4/A100 run",
            "",
            "From the original project root (not this packaged copy), run in order:",
            "",
            "```bash",
            "python -m pip install -r requirements.txt",
            "python scripts/environment_check.py",
            "python scripts/run_baseline.py",
            "python scripts/train_adapter.py",
            "python scripts/evaluate_adapter.py",
            "python scripts/benchmark_decoding.py",
            "python scripts/benchmark_speculative.py",
            "python scripts/benchmark_quantization_cost.py --strategy <measured-best-strategy>",
            "# Optional extension after Adapter B + B3 outputs exist:",
            "python scripts/benchmark_quantization_cost.py --strategy <measured-best-strategy> --include-adapter-extension",
            "python scripts/build_submission.py",
            "```",
            "",
            "Then fill the manual review/recommendation templates with evidence from the actual",
            "outputs, update the narrative where needed, and rerun `scripts/build_submission.py`.",
            "That rebuild refreshes the notebook/HTML, evidence manifest, and ZIP automatically.",
            "",
            "## Package contents",
            "",
            "- Four required deliverables at package root plus `domain_corpus/`.",
            "- Reproducibility code (`scripts/`, `config.py`, `reproducibility.py`, `requirements.txt`).",
            "- Locked prompt registries (`prompts/`).",
            "- All saved reports, manifests, preflights, and measured outputs available at build time (`artifacts/`).",
            "- Training/evaluation split and authored-pair source (`data/` subset).",
            "- `submission_manifest.json` with byte sizes, SHA-256 hashes, stage completeness, and outstanding items.",
            "",
            "Raw PDFs, downloaded raw text, tokenizer cache, virtual environments, and temporary",
            "files are not duplicated in the package; their hashes/provenance remain in the saved",
            "source catalog and manifests.",
            "",
        ]
    )
    return "\n".join(lines)


def copy_file(relative: str) -> None:
    source = ROOT / relative
    if not source.is_file():
        raise FileNotFoundError(f"Required package input is missing: {relative}")
    destination = PACKAGE_DIR / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def directory_files(base: Path) -> list[Path]:
    return sorted(
        path for path in base.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(base).parts
    )


def build_package() -> dict[str, Any]:
    built_at = utc_now()
    build_notebook.build_notebook()
    if PACKAGE_DIR.exists():
        resolved = PACKAGE_DIR.resolve()
        if resolved != (ROOT / "submission").resolve():
            raise RuntimeError("Unexpected submission directory target")
        # submission/ can itself be a Git working tree. Refresh generated
        # deliverables in place and preserve .git so rebuilding never destroys
        # the repository history or remote configuration.
        for child in PACKAGE_DIR.iterdir():
            if child.name == ".git":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        PACKAGE_DIR.mkdir(parents=True)
    for relative in SINGLE_FILES + DATA_FILES:
        copy_file(relative)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")
    for directory in DIRECTORIES:
        source = ROOT / directory
        if not source.is_dir():
            raise FileNotFoundError(f"Required package directory is missing: {directory}")
        shutil.copytree(source, PACKAGE_DIR / directory, ignore=ignore)

    gpu_rows = gpu_stage_status()
    manual_rows = [
        {"name": name, "path": rel, "present": (PACKAGE_DIR / rel).is_file()}
        for name, rel in MANUAL_REVIEW_FILES
    ]
    missing = [row["stage"] for row in gpu_rows if not row["measured_report_present"]]
    (PACKAGE_DIR / "SUBMISSION_STATUS.md").write_text(
        submission_status_markdown(built_at, gpu_rows, manual_rows), encoding="utf-8", newline="\n"
    )

    required_files = {
        "python_notebook_with_output": "assignment1b.ipynb",
        "html_export_with_output": "assignment1b.html",
        "instruction_dataset_jsonl": "instruction_dataset.jsonl",
        "cleaned_domain_corpus_directory": "domain_corpus",
    }
    deliverable_checks = []
    for requirement, relative in required_files.items():
        path = PACKAGE_DIR / relative
        if path.is_dir():
            files = directory_files(path)
            deliverable_checks.append(
                {
                    "requirement": requirement,
                    "path": relative,
                    "present": bool(files),
                    "file_count": len(files),
                    "files": [f.relative_to(PACKAGE_DIR).as_posix() for f in files],
                    "total_bytes": sum(file.stat().st_size for file in files),
                }
            )
        else:
            deliverable_checks.append(
                {
                    "requirement": requirement,
                    "path": relative,
                    "present": path.is_file(),
                    "bytes": path.stat().st_size if path.is_file() else None,
                    "sha256": sha256_file(path) if path.is_file() else None,
                }
            )
    files = []
    for path in directory_files(PACKAGE_DIR):
        if path.name == "submission_manifest.json":
            continue
        files.append(
            {
                "path": path.relative_to(PACKAGE_DIR).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    outstanding = [
        "Measured GPU report missing: " + name for name in missing
    ]
    outstanding.extend(
        f"Manual review/recommendation pending: {row['name']}" for row in manual_rows if not row["present"]
    )
    manifest = {
        "schema_version": "1.0",
        "package_name": ARCHIVE_ROOT,
        "built_at_utc": built_at,
        "builder": "scripts/build_submission.py",
        "submission_state": "partial_gpu_results_pending" if missing else "measured_reports_present_manual_review_required",
        "ready_as_complete_graded_submission": not missing,
        "required_deliverables": deliverable_checks,
        "gpu_stage_evidence": gpu_rows,
        "manual_review_artifacts": manual_rows,
        "outstanding_items": outstanding,
        "file_count_excluding_this_manifest": len(files),
        "total_bytes_excluding_this_manifest": sum(item["bytes"] for item in files),
        "files": files,
        "notes": [
            "Completed local stages have actual outputs and reports included.",
            "GPU-dependent stages are explicitly pending in the notebook/HTML; no values are simulated.",
            "Rerun scripts/build_submission.py after real GPU reports and manual reviews exist.",
        ],
    }
    manifest_path = PACKAGE_DIR / "submission_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in directory_files(PACKAGE_DIR):
            arcname = f"{ARCHIVE_ROOT}/{path.relative_to(PACKAGE_DIR).as_posix()}"
            if path.suffix == ".sh":
                # Preserve an executable Unix mode in the archive even when the
                # package was built on Windows/NTFS (which has no POSIX +x bit).
                info = zipfile.ZipInfo.from_file(path, arcname)
                info.external_attr = (0o100755 & 0xFFFF) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
            else:
                archive.write(path, arcname=arcname)
    archive_size = ARCHIVE_PATH.stat().st_size
    archive_sha = sha256_file(ARCHIVE_PATH)
    print(f"Submission package: {PACKAGE_DIR}")
    print(f"Manifest: {manifest_path}")
    print(f"ZIP archive: {ARCHIVE_PATH} ({archive_size:,} bytes)")
    print(f"ZIP SHA-256: {archive_sha}")
    print(f"State: {manifest['submission_state']}")
    if missing:
        print("Outstanding measured GPU reports: " + ", ".join(missing))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build_package()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

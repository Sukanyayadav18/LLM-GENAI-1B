#!/usr/bin/env python3
"""Extract every verified source PDF page-by-page into page-marked raw text.

Outputs:
  data/raw_text/<source_id>.txt  -- UTF-8 text with [[PAGE NNNN]] boundaries
  artifacts/manifests/extracted_pages.csv -- one audit row per PDF page
  artifacts/manifests/extraction_summary.json -- extraction totals per document

This is extraction only. Length filtering, deduplication, language filtering,
and final domain_corpus/ text creation are handled by clean_corpus.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402


logging.getLogger("pypdf").setLevel(logging.ERROR)
PAGE_MARKER_RE = re.compile(r"^\[\[PAGE (\d{4})\]\][ \t]*$", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def repair_extracted_text(text: str) -> tuple[str, dict[str, int]]:
    """Repair known pypdf glyph artifacts without changing clinical wording.

    The WHO AWaRe PDF's embedded fonts map fi/fl ligatures to glyph names such
    as ``/g246`` and ``/g248`` in pypdf's text output. Three occurrences also
    arrive with a spaced remainder. These rules were checked against word
    contexts and are deliberately limited to those two glyph names; no
    spell-checking, synonym replacement, or medical rewriting is performed.
    """

    text = normalize_newlines(text)
    repairs = {
        "ligature_fi": 0,
        "ligature_fl": 0,
        "private_use_glyphs_removed": 0,
    }
    # Handle the three spaced "fi rst" occurrences before the general rule.
    spaced_fi = text.count("/g246 rst")
    text = text.replace("/g246 rst", "first")
    repairs["ligature_fi"] += spaced_fi
    spaced_fl = text.count("/g248 ag")
    text = text.replace("/g248 ag", "flag")
    repairs["ligature_fl"] += spaced_fl

    repairs["ligature_fi"] += text.count("/g246")
    text = text.replace("/g246", "fi")
    repairs["ligature_fl"] += text.count("/g248")
    text = text.replace("/g248", "fl")

    # Normalise presentation ligatures and compatibility glyph forms.
    text = unicodedata.normalize("NFKC", text)

    repaired_private = PRIVATE_USE_RE.sub("", text)
    repairs["private_use_glyphs_removed"] = len(text) - len(repaired_private)
    text = repaired_private

    # Remove trailing spaces and runs of spaces/tabs without dropping lines.
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return text, repairs


def page_marker(number: int) -> str:
    return f"[[PAGE {number:04d}]]"


def build_marked_text(pages: list[str]) -> str:
    blocks = []
    for number, text in enumerate(pages, start=1):
        # Prevent a source page's final newlines from changing marker matching.
        blocks.append(f"{page_marker(number)}\n{text.strip()}\n")
    return "\n".join(blocks)


def extract_all() -> dict[str, Any]:
    manifest = json.loads(
        CONFIG.paths.source_manifest_json.read_text(encoding="utf-8")
    )
    if not manifest.get("raw_intake_complete"):
        raise RuntimeError("source_manifest.json does not report a complete raw intake")

    CONFIG.paths.raw_text.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.manifests.mkdir(parents=True, exist_ok=True)

    page_rows: list[dict[str, Any]] = []
    per_document: list[dict[str, Any]] = []
    started = datetime.now(timezone.utc)

    for source in manifest["sources"]:
        source_id = source["id"]
        pdf_path = ROOT / source["path"]
        if sha256_file(pdf_path) != source["sha256"]:
            raise RuntimeError(f"{source_id}: PDF changed since intake verification")

        reader = PdfReader(pdf_path)
        if reader.is_encrypted:
            raise RuntimeError(f"{source_id}: unexpectedly encrypted PDF")
        if len(reader.pages) != source["pages"]:
            raise RuntimeError(
                f"{source_id}: page count changed "
                f"({len(reader.pages)} != {source['pages']})"
            )

        pages: list[str] = []
        extraction_errors = 0
        repair_totals = {
            "ligature_fi": 0,
            "ligature_fl": 0,
            "private_use_glyphs_removed": 0,
        }
        for page_number, page in enumerate(reader.pages, start=1):
            error: str | None = None
            try:
                raw_text = normalize_newlines(page.extract_text() or "")
                text, repairs = repair_extracted_text(raw_text)
                for key, value in repairs.items():
                    repair_totals[key] += value
            except Exception as exc:  # keep the page boundary and record the failure
                text = ""
                error = f"{type(exc).__name__}: {exc}"
                extraction_errors += 1
            pages.append(text)
            row = {
                "source_id": source_id,
                "page": page_number,
                "extracted_chars": len(text.strip()),
                "word_tokens": len(WORD_RE.findall(text)),
                "blank_or_whitespace_only": not bool(text.strip()),
                "extraction_error": error or "",
            }
            page_rows.append(row)

        raw_path = CONFIG.paths.raw_text / f"{source_id}.txt"
        raw_path.write_text(build_marked_text(pages), encoding="utf-8")
        extracted_chars = sum(len(text.strip()) for text in pages)
        extracted_words = sum(len(WORD_RE.findall(text)) for text in pages)
        blank_pages = sum(1 for text in pages if not text.strip())
        per_document.append(
            {
                "id": source_id,
                "organization_code": source["organization_code"],
                "pdf_filename": source["filename"],
                "raw_txt_filename": raw_path.name,
                "pdf_pages": len(pages),
                "raw_txt_pages": len(PAGE_MARKER_RE.findall(raw_path.read_text(encoding="utf-8"))),
                "blank_or_whitespace_only_pages": blank_pages,
                "extracted_chars": extracted_chars,
                "extracted_word_tokens": extracted_words,
                "extraction_errors": extraction_errors,
                "repairs": repair_totals,
            }
        )
        print(
            f"{source_id}: {len(pages)} pages, {blank_pages} blank, "
            f"{extracted_words:,} word tokens, {extraction_errors} errors",
            flush=True,
        )

    index_path = CONFIG.paths.manifests / "extracted_pages.csv"
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(page_rows[0].keys()))
        writer.writeheader()
        writer.writerows(page_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extractor": "pypdf PdfReader.extract_text()",
        "pypdf_version": getattr(__import__("pypdf"), "__version__", "unknown"),
        "stage": "extraction_with_conservative_glyph_repair_before_corpus_filters",
        "marker_format": "[[PAGE NNNN]] on its own line; NNNN is original 1-based PDF page number",
        "source_manifest": str(CONFIG.paths.source_manifest_json.relative_to(ROOT).as_posix()),
        "totals": {
            "pdfs": len(per_document),
            "raw_txt_files": len(per_document),
            "pdf_pages": sum(item["pdf_pages"] for item in per_document),
            "raw_txt_pages": sum(item["raw_txt_pages"] for item in per_document),
            "blank_or_whitespace_only_pages": sum(
                item["blank_or_whitespace_only_pages"] for item in per_document
            ),
            "extracted_chars": sum(item["extracted_chars"] for item in per_document),
            "extracted_word_tokens": sum(
                item["extracted_word_tokens"] for item in per_document
            ),
            "extraction_errors": sum(item["extraction_errors"] for item in per_document),
            "ligature_fi_repairs": sum(item["repairs"]["ligature_fi"] for item in per_document),
            "ligature_fl_repairs": sum(item["repairs"]["ligature_fl"] for item in per_document),
            "private_use_glyphs_removed": sum(
                item["repairs"]["private_use_glyphs_removed"] for item in per_document
            ),
        },
        "normalization_note": (
            "After pypdf extraction, applied NFKC, mapped /g246->fi and /g248->fl "
            "(plus spaced forms), removed private-use glyph markers, and collapsed "
            "horizontal whitespace. No spelling or clinical rewriting is performed."
        ),
        "documents": per_document,
        "started_at_utc": started.isoformat(timespec="seconds"),
        "elapsed_seconds": round(
            (datetime.now(timezone.utc) - started).total_seconds(), 2
        ),
    }
    if summary["totals"]["pdf_pages"] != summary["totals"]["raw_txt_pages"]:
        raise RuntimeError("page-marker count does not match extracted PDF pages")
    path = CONFIG.paths.reports / "extraction_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Extraction summary: {path}")
    return summary


if __name__ == "__main__":
    result = extract_all()
    print(json.dumps(result["totals"], indent=2))

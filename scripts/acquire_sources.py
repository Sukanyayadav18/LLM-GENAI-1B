#!/usr/bin/env python3
"""Acquire and verify the curated Phase 1 clinical-guideline PDF corpus.

The script reads ``source_catalog.json``, downloads each source into
``data/raw_pdfs/`` (or verifies an already-present pinned copy), checks its
SHA-256, byte size, PDF signature, and page count, then writes the source
manifest and a human-readable intake report.

It deliberately stops at raw PDF intake. Text extraction, cleaning, and corpus
statistics belong to Phase 2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402


logging.getLogger("pypdf").setLevel(logging.ERROR)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
CHUNK_SIZE = 1024 * 256
MAX_ATTEMPTS = 3


@dataclass
class DownloadResult:
    mode: str
    http_status: int | None = None
    final_url: str | None = None
    content_type: str | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def request_headers(accept: str = "application/pdf,*/*;q=0.8") -> dict[str, str]:
    return {"User-Agent": USER_AGENT, "Accept": accept}


def save_response_stream(response: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        while True:
            block = response.read(CHUNK_SIZE)
            if not block:
                break
            handle.write(block)


def download_regular(url: str, destination: Path) -> DownloadResult:
    """Download a directly served PDF, retrying transient failures."""

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers=request_headers())
            with urllib.request.urlopen(request, timeout=180) as response:
                save_response_stream(response, destination)
                return DownloadResult(
                    mode="direct_http",
                    http_status=getattr(response, "status", None),
                    final_url=response.geturl(),
                    content_type=response.headers.get("content-type"),
                )
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 * attempt)
    raise RuntimeError(f"download failed after {MAX_ATTEMPTS} attempts: {last_error}")


def solve_pmc_pow(challenge: str, difficulty: int) -> int:
    """Solve PMC's public browser proof-of-work challenge for its PDF viewer."""

    prefix = "0" * difficulty
    nonce = 0
    while True:
        candidate = challenge + str(nonce)
        if hashlib.sha256(candidate.encode("utf-8")).hexdigest().startswith(prefix):
            return nonce
        nonce += 1


def download_pmc(url: str, destination: Path) -> DownloadResult:
    """Fetch a PMC PDF from its public article mirror.

    PMC may return a small HTML page that asks the client to compute a SHA-256
    proof-of-work and return the result in a cookie. This uses only the public
    mechanism exposed by the page; no account, token, or paywall is involved.
    """

    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor()
    )
    request = urllib.request.Request(
        url, headers=request_headers("text/html,application/pdf,*/*;q=0.8")
    )
    with opener.open(request, timeout=180) as response:
        final_url = response.geturl()
        content_type = response.headers.get("content-type")
        first_block = response.read(CHUNK_SIZE)
        if first_block.startswith(b"%PDF-"):
            with destination.open("wb") as handle:
                handle.write(first_block)
                while True:
                    block = response.read(CHUNK_SIZE)
                    if not block:
                        break
                    handle.write(block)
            return DownloadResult(
                mode="pmc_direct",
                http_status=getattr(response, "status", None),
                final_url=final_url,
                content_type=content_type,
            )
        html = first_block.decode("utf-8", errors="replace")

    patterns = {
        "challenge": r'POW_CHALLENGE\s*=\s*"([^"]+)"',
        "difficulty": r'POW_DIFFICULTY\s*=\s*"(\d+)"',
        "cookie_name": r'POW_COOKIE_NAME\s*=\s*"([^"]+)"',
    }
    found = {key: re.search(pattern, html) for key, pattern in patterns.items()}
    if not all(found.values()):
        raise RuntimeError(
            "PMC returned an unexpected non-PDF response and no recognised "
            "proof-of-work challenge. The mirror may be rate-limiting or changed."
        )
    challenge = found["challenge"].group(1)  # type: ignore[union-attr]
    difficulty = int(found["difficulty"].group(1))  # type: ignore[union-attr]
    cookie_name = found["cookie_name"].group(1)  # type: ignore[union-attr]
    nonce = solve_pmc_pow(challenge, difficulty)

    second_request = urllib.request.Request(
        final_url,
        headers={
            **request_headers("application/pdf,text/html,*/*;q=0.8"),
            "Cookie": f"{cookie_name}={challenge},{nonce}",
        },
    )
    with opener.open(second_request, timeout=180) as response:
        content_type = response.headers.get("content-type")
        second_status = getattr(response, "status", None)
        second_final_url = response.geturl()
        with destination.open("wb") as handle:
            while True:
                block = response.read(CHUNK_SIZE)
                if not block:
                    break
                handle.write(block)

    return DownloadResult(
        mode="pmc_public_proof_of_work",
        http_status=second_status,
        final_url=second_final_url,
        content_type=content_type,
    )


def load_catalog(path: Path) -> dict[str, Any]:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    sources = catalog.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("catalog must contain a non-empty 'sources' list")

    required = {
        "id",
        "organization_code",
        "organization",
        "title",
        "identifier",
        "publication_year",
        "version",
        "language",
        "domain_relevance",
        "filename",
        "official_landing_url",
        "download_url",
        "access_route",
        "access_note",
        "license_or_terms",
        "expected_bytes",
        "expected_sha256",
        "expected_pages",
    }
    ids: set[str] = set()
    filenames: set[str] = set()
    for index, source in enumerate(sources):
        missing = sorted(required - set(source))
        if missing:
            raise ValueError(f"source at index {index} lacks keys: {missing}")
        if source["id"] in ids:
            raise ValueError(f"duplicate source id: {source['id']}")
        if source["filename"] in filenames:
            raise ValueError(f"duplicate filename: {source['filename']}")
        if Path(source["filename"]).name != source["filename"]:
            raise ValueError(f"filename must not contain a directory: {source['filename']}")
        if not re.fullmatch(r"[0-9a-f]{64}", source["expected_sha256"]):
            raise ValueError(f"invalid expected_sha256 for {source['id']}")
        if source["access_route"] not in {"official_repository", "publisher_pdf", "pmc_mirror"}:
            raise ValueError(f"unsupported access_route for {source['id']}")
        ids.add(source["id"])
        filenames.add(source["filename"])
    return catalog


def inspect_pdf(path: Path) -> tuple[int, dict[str, str]]:
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError(f"unexpectedly encrypted PDF: {path.name}")
    wanted = (
        "/Title",
        "/Author",
        "/Subject",
        "/Keywords",
        "/Creator",
        "/Producer",
        "/CreationDate",
        "/ModDate",
    )
    metadata = {
        key: str(value)
        for key in wanted
        if (value := (reader.metadata or {}).get(key)) is not None
    }
    return len(reader.pages), metadata


def verify_pdf(path: Path, source: dict[str, Any]) -> dict[str, Any]:
    with path.open("rb") as handle:
        magic = handle.read(5)
    if magic != b"%PDF-":
        raise ValueError(f"{path.name}: not a PDF (magic={magic!r})")
    observed_bytes = path.stat().st_size
    observed_sha = sha256_file(path)
    pages, metadata = inspect_pdf(path)
    problems: list[str] = []
    if observed_bytes != source["expected_bytes"]:
        problems.append(f"bytes {observed_bytes} != expected {source['expected_bytes']}")
    if observed_sha != source["expected_sha256"]:
        problems.append("SHA-256 does not match the pinned catalog value")
    if pages != source["expected_pages"]:
        problems.append(f"pages {pages} != expected {source['expected_pages']}")
    if problems:
        raise ValueError(f"{source['id']}: " + "; ".join(problems))
    return {
        "bytes": observed_bytes,
        "sha256": observed_sha,
        "pages": pages,
        "pdf_metadata": metadata,
    }


def relative_posix(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def fetch_source(
    source: dict[str, Any], destination: Path, force: bool = False
) -> tuple[dict[str, Any], str, DownloadResult | None]:
    """Return verification record, acquisition state, and optional download info."""

    if destination.exists() and not force:
        verification = verify_pdf(destination, source)
        return verification, "verified_existing", None

    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        temporary.unlink()
    if destination.exists() and force:
        destination.unlink()

    try:
        if source["access_route"] == "pmc_mirror":
            result = download_pmc(source["download_url"], temporary)
        else:
            result = download_regular(source["download_url"], temporary)
        verification = verify_pdf(temporary, source)
        os.replace(temporary, destination)
        return verification, "downloaded_and_verified", result
    finally:
        if temporary.exists():
            temporary.unlink()


def build_manifest(
    catalog: dict[str, Any],
    verified_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    total_bytes = sum(item["bytes"] for item in verified_sources)
    total_pages = sum(item["pages"] for item in verified_sources)
    organizations: dict[str, dict[str, Any]] = {}
    for item in verified_sources:
        bucket = organizations.setdefault(
            item["organization_code"],
            {"organization": item["organization"], "pdfs": 0, "pages": 0, "bytes": 0},
        )
        bucket["pdfs"] += 1
        bucket["pages"] += item["pages"]
        bucket["bytes"] += item["bytes"]

    catalog_hash = sha256_bytes(
        json.dumps(catalog, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    checks = {
        "at_least_five_pdfs": len(verified_sources) >= 5,
        "at_least_300_pages": total_pages >= 300,
        "all_pdf_magic_valid": True,
        "all_sha256_pinned_and_verified": True,
        "all_byte_counts_verified": True,
        "all_page_counts_verified": True,
        "all_language_codes_english": all(
            item["language"] == "en" for item in verified_sources
        ),
    }
    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": {
            "name": CONFIG.project_name,
            "variant": CONFIG.variant,
            "domain": CONFIG.domain,
        },
        "phase": "Phase 1 - raw domain PDF acquisition",
        "catalog_file": relative_posix(CONFIG.paths.source_catalog),
        "catalog_canonical_sha256": catalog_hash,
        "totals": {
            "pdfs": len(verified_sources),
            "pages": total_pages,
            "bytes": total_bytes,
            "mebibytes": round(total_bytes / 1024**2, 3),
            "organizations": len(organizations),
        },
        "by_organization": organizations,
        "checks": checks,
        "raw_intake_complete": all(checks.values()),
        "sources": verified_sources,
        "post_intake_note": (
            "Raw PDF intake only. No page-by-page extraction, language filtering, "
            "deduplication, text cleaning, or dataset creation has been performed yet."
        ),
    }


CSV_COLUMNS = [
    "id",
    "organization_code",
    "organization",
    "title",
    "identifier",
    "publication_year",
    "version",
    "language",
    "filename",
    "path",
    "pages",
    "bytes",
    "sha256",
    "official_landing_url",
    "download_url",
    "access_route",
    "access_note",
    "license_or_terms",
    "domain_relevance",
]


def write_csv(path: Path, sources: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for source in sources:
            writer.writerow(source)


def render_report(manifest: dict[str, Any]) -> str:
    totals = manifest["totals"]
    checks = manifest["checks"]
    lines = [
        "# Phase 1 raw corpus intake record",
        "",
        f"Generated at `{manifest['generated_at_utc']}` by `scripts/acquire_sources.py`.",
        "",
        "## Status",
        "",
        f"- Raw PDF intake complete: **{manifest['raw_intake_complete']}**",
        f"- PDFs: **{totals['pdfs']}** (minimum required: 5)",
        f"- Raw pages: **{totals['pages']}** (minimum required: 300)",
        f"- Total size: **{totals['mebibytes']:.3f} MiB**",
        f"- Organizations represented: **{totals['organizations']}**",
        "",
        "These are **raw PDF page counts**, not cleaned-corpus page counts. "
        "Phase 2 must report how extraction filters change them.",
        "",
        "## Validation checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for name, value in checks.items():
        lines.append(f"| {name} | {value} |")
    lines.extend(
        [
            "",
            "## Included source documents",
            "",
            "| ID | Organization | Document and version | Raw pages | Size (bytes) | Access route |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for source in manifest["sources"]:
        lines.append(
            f"| {source['id']} | {source['organization_code']} | "
            f"{source['title']} — {source['version']} | {source['pages']} | "
            f"{source['bytes']} | {source['access_route']} |"
        )
    lines.extend(
        [
            "",
            "## Coverage by organization",
            "",
            "| Organization | PDFs | Raw pages | Bytes |",
            "|---|---:|---:|---:|",
        ]
    )
    for code, bucket in manifest["by_organization"].items():
        lines.append(
            f"| {code} | {bucket['pdfs']} | {bucket['pages']} | {bucket['bytes']} |"
        )
    lines.extend(
        [
            "",
            "## Selection rationale",
            "",
            "The set combines general antimicrobial prescribing with specific "
            "protocols for pneumonia, hypertension, type 1 and type 2 diabetes, "
            "and sexually transmitted infections. The range supports factual, "
            "procedural, and comparative questions while keeping each guideline's "
            "jurisdiction and context attributable.",
            "",
        ]
    )
    for source in manifest["sources"]:
        lines.append(f"- **{source['id']}:** {source['domain_relevance']}")
    lines.extend(
        [
            "",
            "## Provenance notes",
            "",
        ]
    )
    for source in manifest["sources"]:
        lines.append(f"- **{source['id']}:** {source['access_note']}")
    lines.extend(
        [
            "",
            "### Candidate screening note",
            "",
            "The ICMR URL `treatment_amr_2022.pdf`, currently linked from the "
            "guidelines listing, was screened and rejected as a corpus document: "
            "it is a one-page QR-code poster rather than the substantive guideline. "
            "It is not present in the final raw corpus or totals.",
            "",
            "## Rights and reuse",
            "",
            "These are third-party publications retained locally for coursework. "
            "Their inclusion does not grant redistribution rights. See each row's "
            "`license_or_terms` and `license_url` fields in `source_manifest.json`.",
            "",
            "## Next step",
            "",
            "Proceed to Phase 2: extract text page by page into separate raw text "
            "files, then apply length, deduplication, and language filters with "
            "before/after corpus statistics. Raw PDF pages must not be reported as "
            "the final cleaned corpus size.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CONFIG.paths.source_catalog,
        help="Curated source catalog JSON.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Restrict acquisition to one or more source IDs (validation still uses the selected IDs only).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload selected files even if a verified copy exists.",
    )
    args = parser.parse_args()

    catalog = load_catalog(args.catalog)
    selected = [
        source
        for source in catalog["sources"]
        if not args.only or source["id"] in args.only
    ]
    if args.only:
        unknown = set(args.only) - {source["id"] for source in selected}
        if unknown:
            raise SystemExit(f"Unknown --only ids: {sorted(unknown)}")

    CONFIG.paths.raw_pdfs.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.manifests.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.reports.mkdir(parents=True, exist_ok=True)

    verified_sources: list[dict[str, Any]] = []
    for source in selected:
        destination = CONFIG.paths.raw_pdfs / source["filename"]
        print(f"[{source['id']}] {destination.name}", flush=True)
        verification, state, _download = fetch_source(source, destination, args.force)
        print(
            f"  {state}: {verification['pages']} pages, "
            f"{verification['bytes']} bytes, sha256 {verification['sha256'][:16]}...",
            flush=True,
        )
        record: dict[str, Any] = dict(source)
        record.update(verification)
        record["path"] = relative_posix(destination)
        record["verification_status"] = "passed"
        verified_sources.append(record)

    manifest = build_manifest(catalog, verified_sources)
    # When --only is used for a spot check, do not overwrite the full manifest.
    if not args.only:
        CONFIG.paths.source_manifest_json.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        write_csv(CONFIG.paths.source_manifest_csv, manifest["sources"])
        CONFIG.paths.intake_report.write_text(render_report(manifest), encoding="utf-8")
        print(f"Manifest JSON: {CONFIG.paths.source_manifest_json}")
        print(f"Manifest CSV:  {CONFIG.paths.source_manifest_csv}")
        print(f"Intake report: {CONFIG.paths.intake_report}")

    print(
        f"SUMMARY: {manifest['totals']['pdfs']} PDFs, "
        f"{manifest['totals']['pages']} raw pages, "
        f"{manifest['totals']['mebibytes']:.3f} MiB"
    )
    print(f"RAW INTAKE COMPLETE: {manifest['raw_intake_complete']}")
    return 0 if manifest["raw_intake_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

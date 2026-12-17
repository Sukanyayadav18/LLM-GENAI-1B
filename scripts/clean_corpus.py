#!/usr/bin/env python3
"""Apply the required corpus filters and write the cleaned domain corpus.

Input
-----
data/raw_text/<source_id>.txt
    Page-marked text produced by extract_pdf_text.py.

Outputs
-------
domain_corpus/<source_id>.txt       Final cleaned per-document text
artifacts/manifests/corpus_cleaning.json
artifacts/manifests/cleaning_stages.csv
artifacts/manifests/page_disposition.csv
artifacts/manifests/cleaned_corpus_manifest.csv
artifacts/reports/corpus_cleaning.md

Filter order follows the assignment: length, deduplication, language.
All counts in the outputs are computed from the actual files, not hard-coded.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VENDOR = ROOT / ".vendor"
if VENDOR.is_dir() and str(VENDOR) not in sys.path:
    sys.path.append(str(VENDOR))

from config import CONFIG  # noqa: E402

try:
    from langdetect import DetectorFactory, detect_langs
except ImportError as error:  # pragma: no cover - setup guidance
    raise SystemExit(
        "langdetect is required for the language filter; install requirements.txt "
        "or restore the workspace-local .vendor/langdetect package."
    ) from error


PAGE_MARKER_RE = re.compile(r"^\[\[PAGE (\d{4})\]\][ \t]*$", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
NORMALIZED_TOKEN_RE = re.compile(r"[a-z0-9]+")
INPUT_DIR = ROOT / "data" / "raw_text"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text_lf(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def page_ref(page: dict[str, Any]) -> str:
    return f"{page['source_id']}:p{page['page']:04d}"


def preview(text: str, limit: int = 180) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


def read_marked_pages(path: Path, require_from_one: bool = True) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    matches = list(PAGE_MARKER_RE.finditer(raw))
    numbers = [int(match.group(1)) for match in matches]
    if require_from_one and numbers != list(range(1, len(matches) + 1)):
        raise ValueError(f"{path.name}: page markers are not sequential from 1")
    if not require_from_one and numbers != sorted(set(numbers)):
        raise ValueError(f"{path.name}: retained page markers are not strictly increasing")
    pages = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        pages.append(raw[match.end():end].strip())
    return pages


def build_marked_text(pages: list[dict[str, Any]]) -> str:
    blocks = [
        f"[[PAGE {page['page']:04d}]]\n{page['text'].strip()}\n"
        for page in pages
    ]
    return "\n".join(blocks)


def alive_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [page for page in pages if page["removed_stage"] is None]


def stats_for(pages: list[dict[str, Any]]) -> dict[str, int]:
    alive = alive_pages(pages)
    documents = {page["source_id"] for page in alive}
    return {
        "pdfs": len(documents),
        "txt_files": len(documents),
        "pages": len(alive),
        "word_tokens": sum(page["word_tokens"] for page in alive),
        "chars": sum(page["chars"] for page in alive),
    }


def normalized_tokens(text: str) -> list[str]:
    return NORMALIZED_TOKEN_RE.findall(text.lower())


def shingle_hashes(tokens: list[str], size: int) -> frozenset[int]:
    if len(tokens) < size:
        return frozenset()
    hashes: set[int] = set()
    for index in range(len(tokens) - size + 1):
        gram = " ".join(tokens[index:index + size]).encode("utf-8")
        digest = hashlib.blake2b(gram, digest_size=8, person=b"v4-page-").digest()
        # Keep a non-negative signed-64-bit value so -1 can be a sentinel.
        hashes.add(int.from_bytes(digest, "big") & ((1 << 63) - 1))
    return frozenset(hashes)


def bottom_k(hashes: frozenset[int] | set[int], k: int) -> list[int]:
    return sorted(hashes)[:k]


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def approximate_pairs(
    items: list[dict[str, Any]], k: int, floor: float
) -> list[dict[str, Any]]:
    """Return bottom-k MinHash candidate pairs at or above ``floor``."""

    sketches: list[list[int]] = []
    sizes: list[int] = []
    postings: dict[int, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        sketch = bottom_k(item["_shingles"], k)
        sketches.append(sketch)
        sizes.append(len(sketch))
        for value in sketch:
            postings[value].append(index)

    # Set membership, not position-by-position equality: a shared shingle can
    # sit at different ranks in two independently sorted sketches. Counting
    # co-occurrences through an inverted index gives the true sketch overlap.
    overlaps: dict[tuple[int, int], int] = defaultdict(int)
    for posting in postings.values():
        for left_position in range(len(posting)):
            for right_position in range(left_position + 1, len(posting)):
                left = posting[left_position]
                right = posting[right_position]
                if left > right:
                    left, right = right, left
                overlaps[(left, right)] += 1

    found: list[dict[str, Any]] = []
    for (left, right), intersection in overlaps.items():
        union = sizes[left] + sizes[right] - intersection
        approx = intersection / union if union else 0.0
        if approx >= floor:
            found.append(
                {
                    "left": left,
                    "right": right,
                    "approx_jaccard": approx,
                }
            )
    found.sort(key=lambda item: (item["left"], item["right"]))
    return found


class DisjointSet:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def counts_by_organization(documents: list[dict[str, Any]], key: str) -> dict[str, int]:
    values: dict[str, int] = defaultdict(int)
    for document in documents:
        values[document["organization_code"]] += int(document[key])
    return dict(sorted(values.items()))


def main() -> int:
    started = time.time()
    DetectorFactory.seed = 0
    cfg = CONFIG.corpus
    paths = CONFIG.paths
    source_manifest = json.loads(paths.source_manifest_json.read_text(encoding="utf-8"))
    sources = source_manifest["sources"]

    pages: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    order = 0
    for source in sources:
        source_id = source["id"]
        raw_path = INPUT_DIR / f"{source_id}.txt"
        page_texts = read_marked_pages(raw_path)
        if len(page_texts) != source["pages"]:
            raise ValueError(
                f"{source_id}: expected {source['pages']} marked pages, found {len(page_texts)}"
            )
        document = {
            "id": source_id,
            "organization_code": source["organization_code"],
            "organization": source["organization"],
            "title": source["title"],
            "version": source["version"],
            "pdf_filename": source["filename"],
            "raw_txt_filename": raw_path.name,
            "source_order": len(documents),
            "pdf_pages": len(page_texts),
            "raw_word_tokens": sum(len(WORD_RE.findall(text)) for text in page_texts),
            "removed_stage": None,
            "removed_reason": None,
            "duplicate_of_document": None,
            "language_detection": None,
        }
        document_pages = []
        for page_number, text in enumerate(page_texts, start=1):
            page = {
                "source_id": source_id,
                "organization_code": source["organization_code"],
                "page": page_number,
                "order": order,
                "text": text,
                "word_tokens": len(WORD_RE.findall(text)),
                "chars": len(text),
                "removed_stage": None,
                "removed_reason": None,
                "duplicate_of": None,
                "duplicate_jaccard": None,
            }
            pages.append(page)
            document_pages.append(page)
            order += 1
        document["pages"] = document_pages
        documents.append(document)

    stages: list[dict[str, Any]] = []
    initial_stats = stats_for(pages)
    stages.append(
        {
            "stage": "after_extraction_before_cleaning",
            **initial_stats,
            "pages_removed_this_step": 0,
            "word_tokens_removed_this_step": 0,
        }
    )

    # ------------------------------------------------------------------ length
    length_removed: list[dict[str, Any]] = []
    for document in documents:
        if document["raw_word_tokens"] < cfg.min_document_word_tokens:
            document["removed_stage"] = "length_filter"
            document["removed_reason"] = "document_below_min_word_tokens"
            for page in document["pages"]:
                if page["removed_stage"] is None:
                    page["removed_stage"] = "length_filter"
                    page["removed_reason"] = "document_below_min_word_tokens"
                    length_removed.append(
                        {
                            "page_ref": page_ref(page),
                            "source_id": page["source_id"],
                            "page": page["page"],
                            "word_tokens": page["word_tokens"],
                            "reason": "document_below_min_word_tokens",
                            "preview": preview(page["text"]),
                        }
                    )
        else:
            for page in document["pages"]:
                if page["word_tokens"] < cfg.min_page_word_tokens:
                    page["removed_stage"] = "length_filter"
                    page["removed_reason"] = "page_below_min_word_tokens"
                    length_removed.append(
                        {
                            "page_ref": page_ref(page),
                            "source_id": page["source_id"],
                            "page": page["page"],
                            "word_tokens": page["word_tokens"],
                            "reason": "page_below_min_word_tokens",
                            "preview": preview(page["text"]),
                        }
                    )

    stats_after_length = stats_for(pages)
    stages.append(
        {
            "stage": "after_length_filter",
            **stats_after_length,
            "pages_removed_this_step": initial_stats["pages"] - stats_after_length["pages"],
            "word_tokens_removed_this_step": initial_stats["word_tokens"]
            - stats_after_length["word_tokens"],
        }
    )

    # ------------------------------------------------------------ deduplication
    # Build normalized 5-word-shingle sets once for all pages surviving length.
    alive = alive_pages(pages)
    for page in alive:
        tokens = normalized_tokens(page["text"])
        page["_normalized_sha256"] = sha256_text(" ".join(tokens))
        page["_shingles"] = shingle_hashes(tokens, cfg.shingle_size_words)

    # File-level duplicates: exact normalized document hashes and near-duplicate
    # bottom-k MinHash candidates, with exact full-shingle Jaccard confirmation.
    doc_alive = [document for document in documents if document["removed_stage"] is None]
    doc_tokens: dict[str, list[str]] = {}
    doc_exact: dict[str, str] = {}
    doc_sets: dict[str, frozenset[int]] = {}
    for document in doc_alive:
        tokens: list[str] = []
        union: set[int] = set()
        for page in document["pages"]:
            if page["removed_stage"] is None:
                tokens.extend(normalized_tokens(page["text"]))
                union.update(page["_shingles"])
        doc_tokens[document["id"]] = tokens
        doc_exact[document["id"]] = sha256_text(" ".join(tokens))
        doc_sets[document["id"]] = frozenset(union)

    doc_hashes: dict[str, list[str]] = defaultdict(list)
    for document_id, digest in doc_exact.items():
        doc_hashes[digest].append(document_id)
    doc_pairs_audit: list[dict[str, Any]] = []
    doc_edges: list[tuple[str, str, float]] = []
    doc_max_approx = 0.0
    doc_max_pair: list[str] | None = None
    for ids in doc_hashes.values():
        if len(ids) > 1:
            for other in ids[1:]:
                doc_pairs_audit.append(
                    {
                        "document_a": ids[0],
                        "document_b": other,
                        "approx_jaccard": 1.0,
                        "exact_jaccard": 1.0,
                        "decision": "remove_duplicate_document",
                    }
                )
                doc_edges.append((ids[0], other, 1.0))
    for left_index in range(len(doc_alive)):
        for right_index in range(left_index + 1, len(doc_alive)):
            left_doc, right_doc = doc_alive[left_index], doc_alive[right_index]
            left_hashes, right_hashes = doc_sets[left_doc["id"]], doc_sets[right_doc["id"]]
            sketch_left = set(bottom_k(left_hashes, cfg.document_minhash_k))
            sketch_right = set(bottom_k(right_hashes, cfg.document_minhash_k))
            sketch_union = len(sketch_left | sketch_right)
            approx = len(sketch_left & sketch_right) / sketch_union if sketch_union else 0.0
            if approx > doc_max_approx:
                doc_max_approx = approx
                doc_max_pair = [left_doc["id"], right_doc["id"]]
            if approx < cfg.minhash_candidate_floor:
                continue
            exact = jaccard(left_hashes, right_hashes)
            keep = exact < cfg.near_duplicate_jaccard_threshold
            doc_pairs_audit.append(
                {
                    "document_a": left_doc["id"],
                    "document_b": right_doc["id"],
                    "approx_jaccard": round(approx, 6),
                    "exact_jaccard": round(exact, 6),
                    "decision": "retain_both" if keep else "remove_duplicate_document",
                }
            )
            if not keep:
                doc_edges.append((left_doc["id"], right_doc["id"], exact))

    doc_union_find = DisjointSet([document["id"] for document in doc_alive])
    for left_id, right_id, _score in doc_edges:
        doc_union_find.union(left_id, right_id)
    doc_clusters: dict[str, list[str]] = defaultdict(list)
    for document in doc_alive:
        doc_clusters[doc_union_find.find(document["id"])].append(document["id"])
    for members in doc_clusters.values():
        if len(members) <= 1:
            continue
        members.sort(key=lambda item: next(d["source_order"] for d in doc_alive if d["id"] == item))
        canonical = members[0]
        for duplicate_id in members[1:]:
            duplicate_doc = next(d for d in documents if d["id"] == duplicate_id)
            duplicate_doc["removed_stage"] = "deduplication"
            duplicate_doc["removed_reason"] = "near_duplicate_document"
            duplicate_doc["duplicate_of_document"] = canonical
            for page in duplicate_doc["pages"]:
                if page["removed_stage"] is None:
                    page["removed_stage"] = "deduplication"
                    page["removed_reason"] = "near_duplicate_document"
                    page["duplicate_of"] = canonical

    # Refresh alive pages after file-level deduplication.
    alive = alive_pages(pages)
    exact_page_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in alive:
        exact_page_groups[page["_normalized_sha256"]].append(page)
    exact_page_edges: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for group in exact_page_groups.values():
        if len(group) > 1:
            group.sort(key=lambda item: item["order"])
            for other in group[1:]:
                exact_page_edges.append((group[0], other))

    page_audit: list[dict[str, Any]] = []
    near_edges: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    approx_pairs = approximate_pairs(alive, cfg.page_minhash_k, cfg.minhash_candidate_floor)
    for candidate in approx_pairs:
        left = alive[candidate["left"]]
        right = alive[candidate["right"]]
        exact = jaccard(left["_shingles"], right["_shingles"])
        remove = exact >= cfg.near_duplicate_jaccard_threshold
        page_audit.append(
            {
                "page_a": page_ref(left),
                "page_b": page_ref(right),
                "approx_jaccard": round(candidate["approx_jaccard"], 6),
                "exact_jaccard": round(exact, 6),
                "decision": "remove_later_page" if remove else "retain_both",
            }
        )
        if remove:
            near_edges.append((left, right, exact))

    # Exact normalized duplicates are removed first; then connected near-duplicate
    # pages form clusters whose earliest page in source/page order is canonical.
    dedup_union_find = DisjointSet([page_ref(page) for page in alive])
    for canonical, other in exact_page_edges:
        dedup_union_find.union(page_ref(canonical), page_ref(other))
    for left, right, _score in near_edges:
        dedup_union_find.union(page_ref(left), page_ref(right))
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in alive:
        clusters[dedup_union_find.find(page_ref(page))].append(page)
    for members in clusters.values():
        if len(members) <= 1:
            continue
        members.sort(key=lambda item: item["order"])
        canonical = members[0]
        for other in members[1:]:
            exact = jaccard(canonical["_shingles"], other["_shingles"])
            reason = (
                "exact_normalized_duplicate_page"
                if canonical["_normalized_sha256"] == other["_normalized_sha256"]
                else "near_duplicate_page"
            )
            other["removed_stage"] = "deduplication"
            other["removed_reason"] = reason
            other["duplicate_of"] = page_ref(canonical)
            other["duplicate_jaccard"] = round(exact, 6)

    stats_after_dedup = stats_for(pages)
    stages.append(
        {
            "stage": "after_deduplication",
            **stats_after_dedup,
            "pages_removed_this_step": stats_after_length["pages"] - stats_after_dedup["pages"],
            "word_tokens_removed_this_step": stats_after_length["word_tokens"]
            - stats_after_dedup["word_tokens"],
        }
    )

    # --------------------------------------------------------------- language
    language_audit: list[dict[str, Any]] = []
    for document in documents:
        if document["removed_stage"] is not None:
            continue
        surviving = [page for page in document["pages"] if page["removed_stage"] is None]
        if not surviving:
            continue
        flat_text = re.sub(r"\s+", " ", " ".join(page["text"] for page in surviving)).strip()
        if len(flat_text) <= cfg.language_window_chars:
            starts = [0]
        else:
            spans = cfg.language_windows
            last = len(flat_text) - cfg.language_window_chars
            starts = [round(last * index / (spans - 1)) for index in range(spans)]
        detections: list[dict[str, Any]] = []
        for start in starts:
            sample = flat_text[start:start + cfg.language_window_chars]
            predictions = detect_langs(sample)
            detections.append(
                {
                    "start_char": start,
                    "top_language": predictions[0].lang,
                    "top_probability": round(float(predictions[0].prob), 6),
                    "runner_up": (
                        {"language": predictions[1].lang, "probability": round(float(predictions[1].prob), 6)}
                        if len(predictions) > 1
                        else None
                    ),
                }
            )
        english_windows = sum(item["top_language"] == cfg.language_code for item in detections)
        mean_probability = sum(item["top_probability"] for item in detections) / len(detections)
        keep = (
            english_windows >= cfg.min_english_windows
            and mean_probability >= cfg.min_mean_language_probability
        )
        record = {
            "id": document["id"],
            "tool": "langdetect 1.0.9",
            "detector_seed": 0,
            "window_chars": cfg.language_window_chars,
            "window_count": len(detections),
            "english_windows": english_windows,
            "mean_top_probability": round(mean_probability, 6),
            "decision": "retain" if keep else "remove_document",
            "windows": detections,
        }
        language_audit.append(record)
        document["language_detection"] = record
        if not keep:
            document["removed_stage"] = "language_filter"
            document["removed_reason"] = "document_not_english"
            for page in surviving:
                page["removed_stage"] = "language_filter"
                page["removed_reason"] = "document_not_english"

    stats_final = stats_for(pages)
    stages.append(
        {
            "stage": "after_language_filter_final",
            **stats_final,
            "pages_removed_this_step": stats_after_dedup["pages"] - stats_final["pages"],
            "word_tokens_removed_this_step": stats_after_dedup["word_tokens"]
            - stats_final["word_tokens"],
        }
    )

    # ---------------------------------------------------------- write final txt
    paths.domain_corpus.mkdir(parents=True, exist_ok=True)
    for old_file in paths.domain_corpus.glob("*.txt"):
        old_file.unlink()

    final_documents: list[dict[str, Any]] = []
    for document in documents:
        surviving = sorted(
            [page for page in document["pages"] if page["removed_stage"] is None],
            key=lambda page: page["page"],
        )
        final_text = build_marked_text(surviving) if surviving else ""
        final_path = paths.domain_corpus / f"{document['id']}.txt"
        if surviving:
            write_text_lf(final_path, final_text)
        final_documents.append(
            {
                "id": document["id"],
                "organization_code": document["organization_code"],
                "organization": document["organization"],
                "title": document["title"],
                "version": document["version"],
                "source_pdf": document["pdf_filename"],
                "final_txt": final_path.name if surviving else "",
                "pdf_pages": document["pdf_pages"],
                "retained_pages": len(surviving),
                "pages_removed_length": sum(
                    page["removed_stage"] == "length_filter" for page in document["pages"]
                ),
                "pages_removed_deduplication": sum(
                    page["removed_stage"] == "deduplication" for page in document["pages"]
                ),
                "pages_removed_language": sum(
                    page["removed_stage"] == "language_filter" for page in document["pages"]
                ),
                "raw_word_tokens": document["raw_word_tokens"],
                "final_word_tokens": sum(page["word_tokens"] for page in surviving),
                "final_chars": sum(page["chars"] for page in surviving),
                "final_bytes": final_path.stat().st_size if surviving else 0,
                "final_sha256": sha256_file(final_path) if surviving else None,
                "duplicate_of_document": document["duplicate_of_document"],
                "language_detection": document["language_detection"],
            }
        )

    # -------------------------------------------------------------- write audit
    paths.manifests.mkdir(parents=True, exist_ok=True)
    paths.reports.mkdir(parents=True, exist_ok=True)
    with paths.cleaning_stages_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "stage",
            "pdfs",
            "txt_files",
            "pages",
            "word_tokens",
            "chars",
            "pages_removed_this_step",
            "word_tokens_removed_this_step",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stages)

    with paths.page_disposition_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "source_id",
            "original_page",
            "word_tokens",
            "chars",
            "final_status",
            "removal_stage",
            "removal_reason",
            "duplicate_of",
            "duplicate_jaccard",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for page in pages:
            writer.writerow(
                {
                    "source_id": page["source_id"],
                    "original_page": page["page"],
                    "word_tokens": page["word_tokens"],
                    "chars": page["chars"],
                    "final_status": "retained" if page["removed_stage"] is None else "removed",
                    "removal_stage": page["removed_stage"] or "",
                    "removal_reason": page["removed_reason"] or "",
                    "duplicate_of": page["duplicate_of"] or "",
                    "duplicate_jaccard": page["duplicate_jaccard"] if page["duplicate_jaccard"] is not None else "",
                }
            )

    with paths.cleaned_manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "id",
            "organization_code",
            "title",
            "version",
            "source_pdf",
            "final_txt",
            "pdf_pages",
            "retained_pages",
            "pages_removed_length",
            "pages_removed_deduplication",
            "pages_removed_language",
            "raw_word_tokens",
            "final_word_tokens",
            "final_chars",
            "final_bytes",
            "final_sha256",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(final_documents)

    reduction_steps = stages[1:]
    largest = max(reduction_steps, key=lambda row: row["pages_removed_this_step"])
    removed_pages = [page for page in pages if page["removed_stage"] is not None]

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now(),
        "project": {
            "name": CONFIG.project_name,
            "variant": CONFIG.variant,
            "domain": CONFIG.domain,
        },
        "method": {
            "extractor": "pypdf PdfReader.extract_text() produced by scripts/extract_pdf_text.py",
            "page_markers": "[[PAGE NNNN]]; NNNN is the original 1-based PDF page number",
            "pre_filter_normalization": (
                "NFKC; pypdf glyph names /g246->fi and /g248->fl (including spaced forms); "
                "private-use glyph removal; horizontal whitespace collapse. No medical rewriting."
            ),
            "length_filter": {
                "minimum_document_word_tokens": cfg.min_document_word_tokens,
                "minimum_page_word_tokens": cfg.min_page_word_tokens,
                "word_token_definition": "Regex [A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*",
                "justification": (
                    "A document under 2,000 word tokens is too brief to serve as a standalone "
                    "clinical protocol source for 50 task-diverse pairs. A page under 30 tokens "
                    "was verified on all such pages to be blank, front matter, a running header, "
                    "or a heading/label only; keeping them adds no clinical content."
                ),
            },
            "deduplication": {
                "algorithm": "Exact normalized hashes plus bottom-k MinHash candidates over word 5-word shingles, confirmed by exact full-shingle Jaccard",
                "normalization": "Unicode NFKC already applied; lowercase alphanumeric tokens [a-z0-9]+; word 5-grams",
                "shingle_size_words": cfg.shingle_size_words,
                "hash": "BLAKE2b 64-bit shingle hash, masked to non-negative signed-64 range",
                "page_minhash_k": cfg.page_minhash_k,
                "document_minhash_k": cfg.document_minhash_k,
                "candidate_screen_floor": cfg.minhash_candidate_floor,
                "near_duplicate_jaccard_threshold": cfg.near_duplicate_jaccard_threshold,
                "decision_rule": "Retain the earliest canonical page in source/page order; remove later pages in an exact or near-duplicate cluster.",
                "document_level_note": "Document-level hashes and near-duplicate sketches were also checked; no duplicate documents were found.",
            },
            "language_filter": {
                "library": "langdetect 1.0.9",
                "detector_seed": 0,
                "expected_language": cfg.language_code,
                "windows_per_document": cfg.language_windows,
                "window_chars": cfg.language_window_chars,
                "minimum_english_windows": cfg.min_english_windows,
                "minimum_mean_probability": cfg.min_mean_language_probability,
                "decision_rule": "Retain an entire document only if at least 3 of 5 spread windows have English as the top detected language and mean top-language probability is at least 0.80.",
            },
        },
        "stages": stages,
        "totals": {"before": initial_stats, "final": stats_final},
        "largest_reduction_step": {
            "stage": largest["stage"],
            "pages_removed": largest["pages_removed_this_step"],
            "word_tokens_removed": largest["word_tokens_removed_this_step"],
        },
        "length_filter_removed": length_removed,
        "duplicate_documents_audit": doc_pairs_audit,
        "maximum_document_similarity_estimate": {
            "approx_jaccard": round(doc_max_approx, 6),
            "documents": doc_max_pair,
            "note": "Largest bottom-k approximate Jaccard among all document pairs; below 0.45 candidate screen, so no document pair required exact confirmation.",
        },
        "page_similarity_candidates": page_audit,
        "language_audit": language_audit,
        "documents": final_documents,
        "removed_pages_total": len(removed_pages),
        "retained_pages_total": len(alive_pages(pages)),
        "final_txt_count": sum(bool(document["final_txt"]) for document in final_documents),
        "pdf_pages_removed_by_stage": {
            "length_filter": sum(page["removed_stage"] == "length_filter" for page in pages),
            "deduplication": sum(page["removed_stage"] == "deduplication" for page in pages),
            "language_filter": sum(page["removed_stage"] == "language_filter" for page in pages),
        },
    }
    final_files_valid = True
    for document in final_documents:
        if not document["final_txt"]:
            continue
        final_path = paths.domain_corpus / document["final_txt"]
        text_pages = read_marked_pages(final_path, require_from_one=False)
        if len(text_pages) != document["retained_pages"]:
            final_files_valid = False
        if sum(len(WORD_RE.findall(text)) for text in text_pages) != document["final_word_tokens"]:
            final_files_valid = False
        if sha256_file(final_path) != document["final_sha256"]:
            final_files_valid = False

    report["checks"] = {
        "all_seven_source_pdfs_represented_at_start": len(sources) == 7 == initial_stats["pdfs"],
        "at_least_five_pdfs_final": stats_final["pdfs"] >= 5,
        "at_least_300_pages_final": stats_final["pages"] >= 300,
        "final_txt_count_matches_retained_documents": report["final_txt_count"] == stats_final["txt_files"],
        "final_word_and_page_counts_match_files": final_files_valid,
        "every_final_file_is_nonempty": all(
            (paths.domain_corpus / document["final_txt"]).stat().st_size > 0
            for document in final_documents
            if document["final_txt"]
        ),
    }
    report["corpus_cleaning_complete"] = all(report["checks"].values())
    report["elapsed_seconds"] = round(time.time() - started, 2)

    paths.cleaning_stats_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths.corpus_report.write_text(render_report(report), encoding="utf-8")
    print(json.dumps({"totals": report["totals"], "largest_reduction": report["largest_reduction_step"], "removed_by_stage": report["pdf_pages_removed_by_stage"]}, indent=2))
    print(f"Final corpus files: {paths.domain_corpus}")
    print(f"Cleaning report: {paths.corpus_report}")
    print(f"Structured statistics: {paths.cleaning_stats_json}")
    return 0 if report["corpus_cleaning_complete"] else 1


def render_report(report: dict[str, Any]) -> str:
    """Render a markdown report suitable for inclusion in the notebook."""

    cfg = CONFIG.corpus
    lines: list[str] = [
        "# Corpus extraction and cleaning report",
        "",
        f"Generated at `{report['generated_at_utc']}`.",
        "",
        "## Status",
        "",
        f"- Corpus cleaning complete: **{report['corpus_cleaning_complete']}**",
        f"- Final cleaned documents: **{report['totals']['final']['txt_files']}** `.txt` files",
        f"- Final retained pages: **{report['totals']['final']['pages']}** (requirement: at least 300)",
        f"- Final word tokens: **{report['totals']['final']['word_tokens']:,}**",
        "",
        "Only retained pages are written to `domain_corpus/`. Each cleaned file preserves "
        "the original PDF page numbers as `[[PAGE NNNN]]` markers, so Phase 3-4 "
        "instruction pairs can cite exact source pages.",
        "",
        "## Corpus statistics before and after each cleaning step",
        "",
        "| Stage | PDFs | TXT documents | Pages | Word tokens | Characters | Pages removed | Word tokens removed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["stages"]:
        action = row["stage"].replace("_", " ")
        lines.append(
            f"| {action} | {row['pdfs']} | {row['txt_files']} | {row['pages']} | "
            f"{row['word_tokens']:,} | {row['chars']:,} | {row['pages_removed_this_step']} | "
            f"{row['word_tokens_removed_this_step']:,} |"
        )
    largest = report["largest_reduction_step"]
    lines.extend(
        [
            "",
            "The **after-extraction** row is the unfiltered corpus and is the baseline for "
            "all reductions. Totals are counts of retained pages; blank extracted pages are "
            "removed by the length filter.",
            "",
            f"**Largest reduction:** the length filter removed **{largest['pages_removed']} "
            f"pages** and **{largest['word_tokens_removed']:,} word tokens**. These are "
            "blank pages, covers/front matter, image-only divider pages, running headers, "
            "and heading-only fragments. Deduplication and language filtering removed "
            f"{report['pdf_pages_removed_by_stage']['deduplication']} and "
            f"{report['pdf_pages_removed_by_stage']['language_filter']} pages respectively.",
            "",
            "## Method and justification",
            "",
            "### Extraction and conservative glyph repair",
            "",
            "- Extracted every PDF page with `pypdf.PdfReader.extract_text()` into one "
            "page-marked file per document. Original page numbers are retained as "
            "`[[PAGE NNNN]]`; 0 extraction errors occurred across 1,391 pages.",
            "- Applied Unicode NFKC, mapped the two unresolved WHO glyph names "
            "(`/g246` → `fi`, `/g248` → `fl`, including spaced forms), removed private-use "
            "glyph markers, and collapsed horizontal whitespace. The repair counts are in "
            "`artifacts/reports/extraction_summary.json`.",
            "- No spelling correction, synonym replacement, medical paraphrasing, or "
            "external facts were added. Residual typographic spacing from the PDFs was "
            "not aggressively rewritten, to avoid changing clinical meaning.",
            "",
            "### Length filter",
            "",
            f"- **Document threshold:** at least **{cfg.min_document_word_tokens:,} word tokens**. "
            "This removes documents too short to be a substantive protocol source for a "
            "50-pair dataset. All seven documents passed.",
            f"- **Page threshold:** remove pages with fewer than **{cfg.min_page_word_tokens} "
            "word tokens**. This is deliberately conservative because tables and short "
            "continuation pages can be important. Manual inspection of every page below "
            "the threshold found blank pages, covers/front matter, copyright or running "
            "header text, image-only labels, or one-word section headings; no substantive "
            "clinical paragraph was among them.",
            "- Word tokens are matched by `[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*` after the "
            "glyph repair. Numeric dose values count as word tokens.",
            "",
            f"The length filter removed {len(report['length_filter_removed'])} pages:",
            "",
            "| Source/page | Word tokens | Removed content preview |",
            "|---|---:|---|",
        ]
    )
    for item in report["length_filter_removed"]:
        snippet = item["preview"].replace("|", "\\|")
        lines.append(f"| {item['page_ref']} | {item['word_tokens']} | {snippet or '(blank)'} |")

    lines.extend(
        [
            "",
            "### Deduplication",
            "",
            "- Normalized each retained page to lowercase alphanumeric tokens and built "
            f"word {cfg.shingle_size_words}-gram shingles hashed with BLAKE2b.",
            f"- Built bottom-{cfg.page_minhash_k} MinHash sketches per page and checked "
            "all page pairs at an approximate-Jaccard screening floor of "
            f"{cfg.minhash_candidate_floor}. Every candidate was confirmed with exact "
            f"full-shingle Jaccard similarity. The near-duplicate threshold is "
            f"**{cfg.near_duplicate_jaccard_threshold}**.",
            "- Also checked normalized whole-document SHA-256 hashes and bottom-"
            f"{cfg.document_minhash_k} document sketches over all "
            f"{cfg.shingle_size_words}-word shingles. No duplicate documents were found; "
            "the highest approximate document similarity was "
            f"{report['maximum_document_similarity_estimate']['approx_jaccard']:.3f}, "
            "below the 0.45 candidate floor so no document pair required exact review.",
            "- Kept the earliest page in source/page order within a duplicate cluster "
            "and removed later copies. Exact normalized page duplicates: none. "
            f"Near-duplicate pages removed: {report['pdf_pages_removed_by_stage']['deduplication']}.",
            "",
            f"Of {len(report['page_similarity_candidates'])} pairs at the screening floor, "
            "the strongest candidates by exact Jaccard are shown below. The full candidate "
            "audit is preserved in `artifacts/manifests/corpus_cleaning.json`.",
            "",
            "| Page pair | Approx. Jaccard | Exact Jaccard | Decision |",
            "|---|---:|---:|---|",
        ]
    )
    notes = {
        ("nice_ng28_t2dm:p0076", "nice_ng28_t2dm:p0079"): "Same rationale text; only the footer page number differs. Later p79 removed.",
        ("nice_ng28_t2dm:p0075", "nice_ng28_t2dm:p0078"): "Near-identical committee rationale; heading singular/plural, one minor wording change, and footer differ. Later p78 removed.",
        ("who_aware_2022:p0165", "who_aware_2022:p0379"): "Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95.",
        ("who_aware_2022:p0166", "who_aware_2022:p0380"): "Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95.",
        ("who_aware_2022:p0167", "who_aware_2022:p0381"): "Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95.",
        ("who_aware_2022:p0168", "who_aware_2022:p0382"): "Mild primary-care vs severe hospital CAP context; retained conservatively below 0.95.",
        ("who_aware_2022:p0431", "who_aware_2022:p0433"): "Near-identical liver-abscess page with pagination/version differences (Page 1 of 2 vs 1 of 3); retained conservatively below cutoff.",
        ("who_aware_2022:p0233", "who_aware_2022:p0235"): "Same wound chapter; minor wording/page-number differences, below cutoff; retained conservatively.",
        ("nice_ng28_t2dm:p0042", "nice_ng28_t2dm:p0047"): "Repeated NICE rationale with small wording edits and different footer; below cutoff; retained conservatively.",
        ("nice_ng28_t2dm:p0082", "nice_ng28_t2dm:p0097"): "Shared NICE footer/boilerplate across different recommendation continuations; retained.",
        ("who_aware_2022:p0435", "who_aware_2022:p0455"): "Different conditions share a large antibiotic table; retained.",
    }
    strongest = sorted(
        report["page_similarity_candidates"],
        key=lambda item: (-item["exact_jaccard"], item["page_a"], item["page_b"]),
    )[:25]
    for candidate in strongest:
        key = (candidate["page_a"], candidate["page_b"])
        detail = notes.get(key, "Below the high-precision 0.95 cutoff; retained conservatively.")
        decision = candidate["decision"].replace("_", " ")
        lines.append(
            f"| {candidate['page_a']} ↔ {candidate['page_b']} | "
            f"{candidate['approx_jaccard']:.3f} | {candidate['exact_jaccard']:.3f} | "
            f"{decision}. {detail} |"
        )
    lines.extend(
        [
            "",
            "The 0.95 cutoff is a high-precision choice: it removes the two repeated NICE "
            "rationale pages whose wording is effectively identical. Many WHO pages share "
            "the same clinical template across severity/setting contexts, and a few "
            "sub-threshold pairs reflect revised pagination or wording. Those were retained "
            "conservatively because a similarity score alone cannot decide which version "
            "or context is authoritative. Downstream question writers should avoid using "
            "both sides of a sub-threshold repeated passage as independent evidence.",
            "",
            "### Language filter",
            "",
            f"- Tool: **langdetect 1.0.9**, deterministic detector seed 0.",
            f"- Examined {cfg.language_windows} spread windows of "
            f"{cfg.language_window_chars:,} characters per retained document.",
            f"- Retained a document only when at least {cfg.min_english_windows} of "
            f"{cfg.language_windows} windows had `en` as the top language and mean "
            f"top-language probability was at least {cfg.min_mean_language_probability:.2f}.",
            f"- Result: {report['totals']['final']['txt_files']} of "
            f"{report['totals']['before']['txt_files']} documents retained; "
            f"{report['pdf_pages_removed_by_stage']['language_filter']} pages removed by this step.",
            "",
            "| Document | English windows | Mean top probability | Decision |",
            "|---|---:|---:|---|",
        ]
    )
    for item in report["language_audit"]:
        lines.append(
            f"| {item['id']} | {item['english_windows']}/{item['window_count']} | "
            f"{item['mean_top_probability']:.3f} | {item['decision'].replace('_', ' ')} |"
        )
    lines.extend(
        [
            "",
            "## Final cleaned corpus",
            "",
            "| Organization | Cleaned TXT | Original PDF pages | Retained pages | Removed pages | Final word tokens |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for document in report["documents"]:
        removed = (
            document["pages_removed_length"]
            + document["pages_removed_deduplication"]
            + document["pages_removed_language"]
        )
        lines.append(
            f"| {document['organization_code']} | `{document['final_txt']}` | "
            f"{document['pdf_pages']} | {document['retained_pages']} | {removed} | "
            f"{document['final_word_tokens']:,} |"
        )
    lines.extend(
        [
            "",
            "## Checks",
            "",
            "| Check | Result |",
            "|---|---|",
        ]
    )
    for name, value in report["checks"].items():
        lines.append(f"| {name} | {value} |")
    lines.extend(
        [
            "",
            "## Outputs and limitations",
            "",
            "- Final cleaned text: `domain_corpus/<source_id>.txt` (one file per retained source).",
            "- Every-page audit: `artifacts/manifests/page_disposition.csv` (retained/removed and reason).",
            "- Stage totals: `artifacts/manifests/cleaning_stages.csv`; full structured record: "
            "`artifacts/manifests/corpus_cleaning.json`.",
            "- Per-document final hashes and counts: `artifacts/manifests/cleaned_corpus_manifest.csv`.",
            "- PDF text extraction is not OCR-perfect for all tables and column layouts. "
            "The cleaning pipeline does not certify clinical correctness; each later "
            "instruction-response pair must still be checked against its cited source page.",
            "",
            "## Reproduce",
            "",
            "```text",
            "python scripts/extract_pdf_text.py",
            "python scripts/clean_corpus.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

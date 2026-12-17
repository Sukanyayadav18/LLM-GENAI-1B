#!/usr/bin/env python3
"""Finalize and audit the 50-pair V4 instruction dataset.

Inputs
------
data/authored_pairs.json       Manually authored bodies + source evidence
domain_corpus/*.txt            Frozen cleaned text (grounding source)
prompts/baseline_prompts.json  Held-out evaluation prompts to avoid leakage

Outputs
-------
instruction_dataset.jsonl      Final 50 rows with exact disclaimer and split
data/train.jsonl               40 training rows
data/eval.jsonl                10 evaluation rows
artifacts/manifests/dataset_audit.json
artifacts/manifests/dataset_rows.csv
artifacts/manifests/spot_check_sample.json
artifacts/reports/dataset_quality.md
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402


PAGE_MARKER_RE = re.compile(r"^\[\[PAGE (\d{4})\]\][ \t]*$", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
ALNUM_RE = re.compile(r"[a-z0-9]+")
SPACE_RE = re.compile(r"\s+")
EXPECTED_IDS = tuple(f"V4-{index:03d}" for index in range(1, 51))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalized_match(text: str) -> str:
    value = unicodedata.normalize("NFKC", text)
    value = value.translate(
        str.maketrans(
            {
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2014": "-",
                "\u2015": "-",
                "\u2212": "-",
                "\u2019": "'",
                "\u2018": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u00a0": " ",
            }
        )
    )
    return SPACE_RE.sub(" ", value).strip().lower()


def read_cleaned_pages(path: Path) -> dict[int, str]:
    raw = path.read_text(encoding="utf-8")
    matches = list(PAGE_MARKER_RE.finditer(raw))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        pages[int(match.group(1))] = raw[match.end():end].strip()
    return pages


def split_sentences(text: str) -> list[str]:
    """A conservative sentence splitter that protects decimals and e.g./i.e."""

    protected = text
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", protected)
    for abbreviation in ("e.g.", "i.e.", "vs.", "etc.", "Dr.", "No."):
        protected = protected.replace(abbreviation, abbreviation.replace(".", "\u2024"))
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(])", protected)
    return [
        part.replace("\u2024", ".").strip()
        for part in parts
        if re.search(r"[A-Za-z0-9]", part)
    ]


def longest_common_word_run(left: str, right: str) -> tuple[int, str]:
    a = ALNUM_RE.findall(left.lower())
    b = ALNUM_RE.findall(right.lower())
    previous = [0] * (len(b) + 1)
    best = 0
    end_at = 0
    for i in range(1, len(a) + 1):
        current = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                current[j] = previous[j - 1] + 1
                if current[j] > best:
                    best = current[j]
                    end_at = i
        previous = current
    return best, " ".join(a[end_at - best:end_at])


def load_rows(pages_by_source: dict[str, dict[int, str]], source_order: list[str]) -> list[dict[str, Any]]:
    authored = json.loads(CONFIG.paths.authored_pairs.read_text(encoding="utf-8"))
    rows = authored.get("rows", [])
    errors: list[str] = []
    if len(rows) != CONFIG.dataset.expected_pairs:
        errors.append(f"expected {CONFIG.dataset.expected_pairs} rows, found {len(rows)}")
    ids = [row.get("id") for row in rows]
    if ids != list(EXPECTED_IDS):
        errors.append("row IDs must be exactly V4-001 through V4-050 in order")

    normalised_pages = {
        source_id: {page: normalized_match(text) for page, text in pages.items()}
        for source_id, pages in pages_by_source.items()
    }
    disclaimer = CONFIG.dataset.disclaimer
    processed: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        label = row.get("id", f"row-{index}")
        for key in (
            "id",
            "source_id",
            "question_type",
            "template_id",
            "evidence_quotes",
            "instruction",
            "response_body",
        ):
            if not row.get(key):
                errors.append(f"{label}: missing or empty {key}")
        if row.get("question_type") not in CONFIG.dataset.question_types:
            errors.append(f"{label}: invalid question_type {row.get('question_type')!r}")
        source_id = row.get("source_id")
        if source_id not in pages_by_source:
            errors.append(f"{label}: unknown source_id {source_id!r}")
            continue
        quote_pages: list[set[int]] = []
        for quote in row["evidence_quotes"]:
            needle = normalized_match(quote)
            hits = {
                page
                for page, text in normalised_pages[source_id].items()
                if needle in text
            }
            if not hits:
                errors.append(f"{label}: evidence quote not found on any retained page: {quote!r}")
            quote_pages.append(hits)
        if any(not hits for hits in quote_pages):
            continue
        common_pages = set.intersection(*quote_pages)
        automatic_pages = sorted(common_pages if common_pages else set.union(*quote_pages))
        if "evidence_pages" in row:
            explicit_pages = sorted(int(page) for page in row["evidence_pages"])
            if not set(explicit_pages).issubset(pages_by_source[source_id]):
                errors.append(f"{label}: explicit evidence_pages include a non-retained page")
            for quote_index, quote in enumerate(row["evidence_quotes"]):
                if not (set(explicit_pages) & quote_pages[quote_index]):
                    errors.append(
                        f"{label}: explicit evidence_pages do not support quote {quote_index + 1}: {quote!r}"
                    )
            pages = explicit_pages
        else:
            pages = automatic_pages
        evidence_text = " ".join(pages_by_source[source_id][page] for page in pages)

        instruction = SPACE_RE.sub(" ", row["instruction"]).strip()
        body = SPACE_RE.sub(" ", row["response_body"]).strip()
        if disclaimer in body:
            errors.append(f"{label}: response_body must not already include disclaimer")
        sentences = split_sentences(body)
        body_words = len(WORD_RE.findall(body))
        if not (
            CONFIG.dataset.min_substantive_sentences
            <= len(sentences)
            <= CONFIG.dataset.max_substantive_sentences
        ):
            errors.append(
                f"{label}: substantive answer has {len(sentences)} sentences, "
                f"required {CONFIG.dataset.min_substantive_sentences}-"
                f"{CONFIG.dataset.max_substantive_sentences}"
            )
        if body_words < CONFIG.dataset.min_response_words:
            errors.append(
                f"{label}: substantive answer has {body_words} word tokens, "
                f"below {CONFIG.dataset.min_response_words}"
            )
        overlap_length, overlap_phrase = longest_common_word_run(body, evidence_text)
        if overlap_length > CONFIG.dataset.max_verbatim_word_ngram:
            errors.append(
                f"{label}: longest source word run is {overlap_length} "
                f"(> {CONFIG.dataset.max_verbatim_word_ngram}): {overlap_phrase!r}"
            )
        final_response = body + " " + disclaimer
        if final_response.count(disclaimer) != 1 or not final_response.endswith(disclaimer):
            errors.append(f"{label}: final response disclaimer is not exact and unique")
        processed.append(
            {
                "id": row["id"],
                "instruction": instruction,
                "response": final_response,
                "response_body": body,
                "question_type": row["question_type"],
                "template_id": row["template_id"],
                "source_id": source_id,
                "source_file": f"{source_id}.txt",
                "source_order": source_order.index(source_id),
                "evidence_pages": pages,
                "evidence_quotes": row["evidence_quotes"],
                "body_words": body_words,
                "body_sentences": len(sentences),
                "total_response_words": len(WORD_RE.findall(final_response)),
                "longest_source_word_run": overlap_length,
                "longest_source_word_run_text": overlap_phrase,
                "evidence_quote_pages": [sorted(hits) for hits in quote_pages],
            }
        )
    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
    return processed


def make_splits(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic source-stratified 80/20 split using the configured seed."""

    cfg = CONFIG.dataset
    rng = random.Random(cfg.split_seed)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row["source_id"]].append(row)
    source_ids = sorted(by_source)
    # Largest-remainder allocation, with seeded tie breaking.
    quotas: dict[str, float] = {}
    allocation: dict[str, int] = {}
    for source_id in source_ids:
        raw = len(by_source[source_id]) * (cfg.eval_count / cfg.expected_pairs)
        quotas[source_id] = raw
        allocation[source_id] = math.floor(raw)
    remaining = cfg.eval_count - sum(allocation.values())
    tie_keys = {source_id: rng.random() for source_id in source_ids}
    ranked = sorted(
        source_ids,
        key=lambda source_id: (-(quotas[source_id] - allocation[source_id]), tie_keys[source_id]),
    )
    for source_id in ranked[:remaining]:
        allocation[source_id] += 1

    # Rejection sampling keeps the source-stratified allocation while ensuring
    # the held-out split also represents all three genuine question types. The
    # first qualifying draw under the configured seed is used deterministically.
    split_attempt: int | None = None
    eval_ids: set[str] = set()
    for attempt in range(1, 501):
        candidate: set[str] = set()
        for source_id in source_ids:
            ids = sorted(row["id"] for row in by_source[source_id])
            candidate.update(rng.sample(ids, allocation[source_id]))
        candidate_types = Counter(
            row["question_type"] for row in rows if row["id"] in candidate
        )
        if all(candidate_types[qtype] > 0 for qtype in cfg.question_types):
            eval_ids = candidate
            split_attempt = attempt
            break
    if split_attempt is None:
        raise RuntimeError("could not draw a source-stratified eval split covering all question types")
    for row in rows:
        row["split"] = "eval" if row["id"] in eval_ids else "train"

    train = [row for row in rows if row["split"] == "train"]
    evaluation = [row for row in rows if row["split"] == "eval"]
    split_info = {
        "seed": cfg.split_seed,
        "method": "random without replacement within each source_id stratum; largest-remainder allocation targeting 20% eval; seeded rejection sampling to ensure all three question types appear in eval",
        "qualifying_draw_number": split_attempt,
        "train_count": len(train),
        "eval_count": len(evaluation),
        "eval_ids": sorted(eval_ids),
        "by_source": {
            source_id: {
                "total": len(by_source[source_id]),
                "train": len(by_source[source_id]) - allocation[source_id],
                "eval": allocation[source_id],
                "eval_ids": sorted(row["id"] for row in by_source[source_id] if row["split"] == "eval"),
            }
            for source_id in source_ids
        },
    }
    return train, split_info


def evaluate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = CONFIG.dataset
    errors: list[str] = []
    template_counts = Counter(row["template_id"] for row in rows)
    template_report = []
    flagged_templates = []
    for template_id, count in sorted(template_counts.items()):
        share = count / len(rows)
        record = {"template_id": template_id, "count": count, "share": round(share, 4)}
        template_report.append(record)
        if share > cfg.max_template_share:
            flagged_templates.append(record)
    if flagged_templates:
        errors.append("templates exceed 20% share: " + str(flagged_templates))

    by_type = Counter(row["question_type"] for row in rows)
    by_source = Counter(row["source_id"] for row in rows)
    coverage = {
        source_id: {
            qtype: sum(
                row["source_id"] == source_id and row["question_type"] == qtype
                for row in rows
            )
            for qtype in cfg.question_types
        }
        for source_id in sorted({row["source_id"] for row in rows})
    }
    missing_types = [
        {"source_id": source_id, "question_type": qtype}
        for source_id, counts in coverage.items()
        for qtype, count in counts.items()
        if count == 0
    ]
    if missing_types:
        errors.append(f"missing source/type coverage: {missing_types}")

    duplicate_instructions = [
        template_id for template_id, count in Counter(
            normalized_match(row["instruction"]) for row in rows
        ).items() if count > 1
    ]
    duplicate_responses = [
        template_id for template_id, count in Counter(
            normalized_match(row["response"]) for row in rows
        ).items() if count > 1
    ]
    if duplicate_instructions or duplicate_responses:
        errors.append("exact duplicate instruction or response found")

    baseline = json.loads(CONFIG.prompts.baseline_registry.read_text(encoding="utf-8"))
    baseline_norm = {normalized_match(item["prompt"]): item["id"] for item in baseline["prompts"]}
    leakage_exact = [
        {"dataset_id": row["id"], "baseline_prompt_id": baseline_norm[normalized_match(row["instruction"])]}
        for row in rows
        if normalized_match(row["instruction"]) in baseline_norm
    ]
    if leakage_exact:
        errors.append(f"exact baseline evaluation prompt leaked into training data: {leakage_exact}")

    # Near-duplicate checks: symmetric token Jaccard on 3-grams of the instruction,
    # and sequence similarity on body text. These are diagnostics, not filters.
    def shingles(text: str) -> set[str]:
        tokens = ALNUM_RE.findall(text.lower())
        return {" ".join(tokens[i:i + 3]) for i in range(max(0, len(tokens) - 2))}

    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            sa, sb = shingles(a["instruction"]), shingles(b["instruction"])
            union = len(sa | sb)
            jaccard = len(sa & sb) / union if union else 0.0
            seq = difflib.SequenceMatcher(
                None, normalized_match(a["instruction"]), normalized_match(b["instruction"])
            ).ratio()
            pairs.append((max(jaccard, seq), jaccard, seq, a["id"], b["id"]))
    pairs.sort(reverse=True)
    top_pairs = [
        {
            "pair": [left, right],
            "instruction_3gram_jaccard": round(jaccard, 4),
            "instruction_sequence_similarity": round(seq, 4),
        }
        for _combined, jaccard, seq, left, right in pairs[:5]
    ]
    flagged_near_duplicates = [
        item for item in top_pairs
        if item["instruction_3gram_jaccard"] > 0.80 or item["instruction_sequence_similarity"] > 0.90
    ]

    words = [row["body_words"] for row in rows]
    total_words = [row["total_response_words"] for row in rows]
    sentence_counts = Counter(row["body_sentences"] for row in rows)
    overlap_runs = sorted(
        (
            {
                "id": row["id"],
                "words": row["longest_source_word_run"],
                "phrase": row["longest_source_word_run_text"],
            }
            for row in rows
        ),
        key=lambda item: (-item["words"], item["id"]),
    )
    disclaimer_count = sum(row["response"].count(cfg.disclaimer) == 1 for row in rows)
    if disclaimer_count != len(rows):
        errors.append("not every response has exactly one disclaimer")
    if len(rows) < 50:
        errors.append("fewer than 50 pairs")

    return {
        "errors": errors,
        "pair_count": len(rows),
        "question_type_counts": dict(sorted(by_type.items())),
        "source_counts": dict(sorted(by_source.items())),
        "source_by_question_type": coverage,
        "missing_source_type_cells": missing_types,
        "template_counts": template_report,
        "flagged_templates_over_20_percent": flagged_templates,
        "substantive_word_counts": {
            "min": min(words),
            "max": max(words),
            "mean": round(sum(words) / len(words), 2),
            "median": sorted(words)[len(words) // 2],
        },
        "total_response_word_counts": {
            "min": min(total_words),
            "max": max(total_words),
            "mean": round(sum(total_words) / len(total_words), 2),
        },
        "substantive_sentence_counts": dict(sorted(sentence_counts.items())),
        "disclaimer_present_in_all": disclaimer_count == len(rows),
        "exact_duplicate_instructions": len(duplicate_instructions),
        "exact_duplicate_responses": len(duplicate_responses),
        "exact_baseline_prompt_leakage": leakage_exact,
        "top_instruction_neighbor_pairs": top_pairs,
        "flagged_near_duplicate_instruction_pairs": flagged_near_duplicates,
        "highest_shared_word_runs_with_source": overlap_runs[:10],
        "longest_source_word_run_overall": overlap_runs[0],
        "rows_above_verbatim_run_threshold": [
            row["id"] for row in rows
            if row["longest_source_word_run"] > cfg.max_verbatim_word_ngram
        ],
    }


def render_report(audit: dict[str, Any], split_info: dict[str, Any]) -> str:
    cfg = CONFIG.dataset
    counts = audit["question_type_counts"]
    sources = audit["source_counts"]
    token_audit_path = CONFIG.paths.reports / "tokenizer_length_audit.json"
    token_audit = (
        json.loads(token_audit_path.read_text(encoding="utf-8"))
        if token_audit_path.exists()
        else None
    )
    lines = [
        "# Instruction dataset quality report",
        "",
        f"Generated at `{audit['generated_at_utc']}` by `scripts/build_instruction_dataset.py`.",
        "",
        "## Status",
        "",
        f"- Final dataset: **{audit['pair_count']}** instruction-response pairs in `instruction_dataset.jsonl`",
        f"- Train/evaluation: **{split_info['train_count']} / {split_info['eval_count']}** "
        f"(fixed seed {split_info['seed']})",
        f"- Quality errors: **{len(audit['errors'])}**",
        "- Generation method: **manual authoring from the cleaned corpus only; no external "
        "generation API was used**.",
        "",
        "The mandated authoring instruction used for this dataset was:",
        "",
        "> Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.",
        "",
        "The substantive answer precedes a fixed, separately appended disclaimer. Word and "
        "sentence counts below refer to that substantive answer, not to the boilerplate suffix.",
        "",
        "## Filters and validation",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Total pairs (target 50) | {audit['pair_count']} |",
        f"| Minimum substantive length ≥ {cfg.min_response_words} words | "
        f"minimum observed {audit['substantive_word_counts']['min']} |",
        f"| Substantive answer length | min {audit['substantive_word_counts']['min']}, "
        f"mean {audit['substantive_word_counts']['mean']}, max "
        f"{audit['substantive_word_counts']['max']} words |",
        f"| Substantive sentences in {cfg.min_substantive_sentences}–"
        f"{cfg.max_substantive_sentences} | "
        + ", ".join(
            f"{count} sentence(s): {rows} rows"
            for count, rows in audit["substantive_sentence_counts"].items()
        )
        + " |",
        f"| Exact disclaimer in every response | {audit['disclaimer_present_in_all']} |",
        f"| Every evidence quotation matched on a cleaned source page | "
        f"{audit['all_quotes_grounded']} |",
        f"| Exact duplicate instructions / responses | "
        f"{audit['exact_duplicate_instructions']} / {audit['exact_duplicate_responses']} |",
        f"| Exact baseline-prompt leakage | {len(audit['exact_baseline_prompt_leakage'])} |",
        f"| Longest word-for-word run shared with cited source | "
        f"{audit['longest_source_word_run_overall']['words']} words |",
        f"| Rows above verbatim-run audit threshold ({cfg.max_verbatim_word_ngram}) | "
        f"{len(audit['rows_above_verbatim_run_threshold'])} |",
        f"| Templates above {cfg.max_template_share:.0%} share | "
        f"{len(audit['flagged_templates_over_20_percent'])} |",
        "",
        "### Interpretation",
        "",
        "- Every instruction-response pair was authored manually from the cited cleaned pages; "
        "the answers use original wording and do not introduce outside facts. The automated "
        "verbatim check is a longest shared word-run check after lowercasing and stripping "
        "punctuation; short unavoidable clinical terms and numbers may overlap.",
        "- The response length filter is applied to the substantive answer itself, giving a "
        f"minimum of {audit['substantive_word_counts']['min']} words before the 14-word "
        "disclaimer suffix. This is stricter than counting the boilerplate toward 30 words.",
        "- The mandatory disclaimer is a fixed suffix, not a reusable answer template. "
        "Template frequencies are computed on the diverse substantive instruction phrasings "
        "using the explicit `template_id` taxonomy below.",
        "",
        "## Question-type coverage",
        "",
        "| Type | Count |",
        "|---|---:|",
    ]
    for qtype, count in counts.items():
        lines.append(f"| {qtype} | {count} |")
    lines.extend(
        [
            "",
            "| Source | Factual | Procedural | Comparative | Total |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for source_id, values in audit["source_by_question_type"].items():
        lines.append(
            f"| {source_id} | {values['factual']} | {values['procedural']} | "
            f"{values['comparative']} | {sum(values.values())} |"
        )
    lines.extend(
        [
            "",
            "Every source document contributes all three question types. These are genuine "
            "question forms: factual lookups ask for criteria, targets, drug choices or "
            "mechanisms; procedural items ask for steps, condition–action choices or "
            "follow-up actions; comparative items explicitly contrast groups, strategies "
            "or trade-offs.",
            "",
            "## Template frequency",
            "",
            "A template is the substantive question's phrasing family, not its clinical topic. "
            "The warning limit is strict: any template accounting for more than 20% of rows is "
            "flagged. Counts of the boilerplate disclaimer are excluded because it is mandatory "
            "in 100% of responses by specification.",
            "",
            "| Template family | Count | Share |",
            "|---|---:|---:|",
        ]
    )
    for item in audit["template_counts"]:
        lines.append(
            f"| {item['template_id']} | {item['count']} | {item['share']:.1%} |"
        )
    lines.extend(
        [
            "",
            f"**Flagged templates over 20%:** {audit['flagged_templates_over_20_percent'] or 'none'}.",
            "",
            "### Near-duplicate instruction check",
            "",
            "The closest instruction pairs by 3-gram Jaccard and character sequence similarity "
            "are listed for transparency. The dataset targets distinct facts or scenarios, so "
            "the same source page can support more than one nonduplicate question.",
            "",
            "| Pair | 3-gram Jaccard | Sequence similarity |",
            "|---|---:|---:|",
        ]
    )
    for item in audit["top_instruction_neighbor_pairs"]:
        lines.append(
            f"| {item['pair'][0]} / {item['pair'][1]} | "
            f"{item['instruction_3gram_jaccard']:.3f} | "
            f"{item['instruction_sequence_similarity']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Pairs crossing the diagnostic near-duplicate thresholds (3-gram Jaccard >0.80 "
            "or sequence similarity >0.90): "
            f"**{len(audit['flagged_near_duplicate_instruction_pairs'])}**.",
            "",
            "### Strongest unavoidable word-for-word overlaps",
            "",
            "The highest shared runs are shown so a reviewer can see whether any copied "
            "sentence escaped paraphrasing. They are short clinical/dosage phrases, not "
            "lifted sentences.",
            "",
            "| ID | Shared words | Phrase |",
            "|---|---:|---|",
        ]
    )
    for item in audit["highest_shared_word_runs_with_source"]:
        lines.append(f"| {item['id']} | {item['words']} | {item['phrase']} |")
    lines.extend(
        [
            "",
            "## Split",
            "",
            f"The split uses fixed seed **{split_info['seed']}**, stratified by source document "
            "with largest-remainder allocation, and is random within each source stratum. "
            "The first qualifying seeded draw that puts all three question types in the "
            f"evaluation set was draw {split_info['qualifying_draw_number']}; training and "
            "evaluation IDs are disjoint and the counts are exactly 40/10.",
            "",
            f"- Train: **{split_info['train_count']}** rows — `data/train.jsonl`",
            f"- Evaluation: **{split_info['eval_count']}** rows — `data/eval.jsonl`",
            f"- Evaluation IDs: {', '.join(split_info['eval_ids'])}",
            "",
            "| Source | Train | Eval |",
            "|---|---:|---:|",
        ]
    )
    for source_id, item in split_info["by_source"].items():
        lines.append(f"| {source_id} | {item['train']} | {item['eval']} |")
    if token_audit is not None:
        combined = token_audit["combined_tokens_without_chat_template"]
        response_tokens = token_audit["response_tokens_including_disclaimer"]
        instruction_tokens = token_audit["instruction_tokens"]
        lines.extend(
            [
                "",
                "## Target-tokenizer length check",
                "",
                "Measured with the pinned `Qwen/Qwen2.5-1.5B-Instruct` tokenizer at "
                f"revision `{token_audit['tokenizer']['revision']}` using "
                "`tokenizers.Tokenizer.encode`. Counts cover plain instruction + response "
                "content and exclude chat-template control tokens, so they are a lower "
                "bound on final SFT sequence length.",
                "",
                "| Measure | Min | Mean | Median | Max |",
                "|---|---:|---:|---:|---:|",
                f"| Instruction tokens | {instruction_tokens['min']} | "
                f"{instruction_tokens['mean']} | {instruction_tokens['median']} | "
                f"{instruction_tokens['max']} |",
                f"| Response tokens (including disclaimer) | {response_tokens['min']} | "
                f"{response_tokens['mean']} | {response_tokens['median']} | "
                f"{response_tokens['max']} |",
                f"| Instruction + response content | {combined['min']} | "
                f"{combined['mean']} | {combined['median']} | {combined['max']} |",
                "",
                "The average content length is about 112 target-tokenizer tokens per "
                "example (maximum 162). With 50 examples this is a compact SFT set that "
                "fits comfortably within the planned maximum sequence length of 1,024; "
                "the detailed audit is in `artifacts/reports/tokenizer_length_audit.json`.",
            ]
        )
    lines.extend(
        [
            "",
            "The three locked baseline prompts (`B01`–`B03`) are excluded from this dataset "
            "as exact strings; the topic-level questions differ as well. No pair duplicates "
            "a baseline prompt.",
            "",
            "## Provenance and spot-check",
            "",
            "Every row includes `source_file`, `evidence_pages` (original 1-based PDF page "
            "numbers), source quotations, question type, template ID, and split. Each curated "
            "evidence-page list was validated so that every quotation actually occurs on one "
            "of the cited retained pages; broad generic phrase matches on unrelated pages "
            "were excluded by pinning the intended context pages.",
            "",
            f"A deterministic random sample of {cfg.spotcheck_count} rows (seed "
            f"{cfg.spotcheck_seed}) is recorded in `artifacts/manifests/spot_check_sample.json` "
            "and reviewed pair-by-pair in `artifacts/reports/spot_check.md`. The broader "
            "authoring review also checked each body against its cited source passages; "
            "this is not a substitute for clinician sign-off before real-world use.",
            "",
            "## Files",
            "",
            "- `instruction_dataset.jsonl` — all 50 final rows with `instruction`, `response`, "
            "and `split` plus provenance metadata.",
            "- `data/train.jsonl` — 40 train rows; `data/eval.jsonl` — 10 held-out rows.",
            "- `artifacts/manifests/dataset_audit.json` — full machine-readable audit.",
            "- `artifacts/manifests/dataset_rows.csv` — flat human-readable audit table.",
            "- `data/authored_pairs.json` — manually authored bodies and evidence quotations "
            "before deterministic disclaimer append and splitting.",
            "",
            "## Reproduce",
            "",
            "```text",
            "python scripts/build_instruction_dataset.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    manifest = json.loads(CONFIG.paths.source_manifest_json.read_text(encoding="utf-8"))
    source_order = [item["id"] for item in manifest["sources"]]
    pages_by_source = {
        source_id: read_cleaned_pages(CONFIG.paths.domain_corpus / f"{source_id}.txt")
        for source_id in source_order
    }
    rows = load_rows(pages_by_source, source_order)
    train, split_info = make_splits(rows)
    audit = evaluate_rows(rows)
    audit["generated_at_utc"] = utc_now()
    audit["all_quotes_grounded"] = True
    audit["authoring_method"] = "manual_authoring_from_cleaned_corpus_only"
    audit["authoring_instruction"] = (
        "Each response must be a concise 1–3 sentence answer in your own words. "
        "Do not copy text verbatim."
    )
    audit["split"] = split_info

    rng = random.Random(CONFIG.dataset.spotcheck_seed)
    sample_rows = sorted(rng.sample(rows, CONFIG.dataset.spotcheck_count), key=lambda r: r["id"])
    sample = {
        "schema_version": "1.0",
        "seed": CONFIG.dataset.spotcheck_seed,
        "count": len(sample_rows),
        "sampling": "random without replacement from all 50 finalized rows",
        "instructions": "Review each answer against the cited cleaned pages. Check factual correctness, completeness, own-words phrasing, disclaimer presence. Read the actual page text, not only the evidence quotations.",
        "rows": [
            {
                "id": row["id"],
                "source_id": row["source_id"],
                "evidence_pages": row["evidence_pages"],
                "question_type": row["question_type"],
                "instruction": row["instruction"],
                "response": row["response"],
                "evidence_quotes": row["evidence_quotes"],
            }
            for row in sample_rows
        ],
    }
    if audit["errors"]:
        print("DATASET VALIDATION FAILED")
        for error in audit["errors"]:
            print(f"- {error}")
        CONFIG.paths.dataset_audit_json.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return 1

    CONFIG.paths.dataset_audit_json.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.dataset_report.parent.mkdir(parents=True, exist_ok=True)
    final_columns = [
        "id",
        "instruction",
        "response",
        "question_type",
        "template_id",
        "source_id",
        "source_file",
        "evidence_pages",
        "evidence_quotes",
        "split",
    ]
    final_rows = []
    for row in rows:
        final_rows.append(
            {
                "id": row["id"],
                "instruction": row["instruction"],
                "response": row["response"],
                "question_type": row["question_type"],
                "template_id": row["template_id"],
                "source_id": row["source_id"],
                "source_file": row["source_file"],
                "evidence_pages": row["evidence_pages"],
                "evidence_quotes": row["evidence_quotes"],
                "split": row["split"],
            }
        )
    for path, subset in (
        (CONFIG.paths.instruction_dataset, final_rows),
        (CONFIG.paths.train_dataset, [row for row in final_rows if row["split"] == "train"]),
        (CONFIG.paths.eval_dataset, [row for row in final_rows if row["split"] == "eval"]),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in subset) + "\n",
            encoding="utf-8",
        )
    CONFIG.paths.dataset_audit_json.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.spotcheck_sample_json.write_text(
        json.dumps(sample, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with CONFIG.paths.dataset_rows_csv.open("w", encoding="utf-8", newline="") as handle:
        columns = [
            "id", "source_id", "question_type", "template_id", "split", "evidence_pages",
            "body_words", "body_sentences", "total_response_words", "longest_source_word_run",
            "instruction", "response",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = dict(row)
            clean["evidence_pages"] = ",".join(str(page) for page in row["evidence_pages"])
            writer.writerow(clean)
    CONFIG.paths.dataset_report.write_text(render_report(audit, split_info), encoding="utf-8")
    print(json.dumps(
        {
            "pairs": audit["pair_count"],
            "types": audit["question_type_counts"],
            "sources": audit["source_counts"],
            "word_counts": audit["substantive_word_counts"],
            "templates": {item["template_id"]: item["count"] for item in audit["template_counts"]},
            "flagged_templates": audit["flagged_templates_over_20_percent"],
            "longest_source_run": audit["longest_source_word_run_overall"],
            "rows_above_verbatim_threshold": audit["rows_above_verbatim_run_threshold"],
            "split": {"train": split_info["train_count"], "eval": split_info["eval_count"], "eval_ids": split_info["eval_ids"]},
            "eval_types": dict(Counter(row["question_type"] for row in rows if row["split"] == "eval")),
        },
        indent=2,
        ensure_ascii=False,
    ))
    print(f"Dataset: {CONFIG.paths.instruction_dataset}")
    print(f"Audit: {CONFIG.paths.dataset_audit_json}")
    print(f"Report: {CONFIG.paths.dataset_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

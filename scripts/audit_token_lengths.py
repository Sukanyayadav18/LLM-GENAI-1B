#!/usr/bin/env python3
"""Measure dataset lengths with the pinned target tokenizer.

The tokenizer JSON is fetched separately during the audit from the target
model's pinned Hugging Face revision. ``tokenizers`` is installed in the local
``.vendor`` folder; in the T4/A100 runtime it comes with ``transformers``.
These are plain instruction+response content token counts, excluding chat
template control tokens.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / ".vendor") not in sys.path:
    sys.path.insert(0, str(ROOT / ".vendor"))

from config import CONFIG  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402


def summary(values: list[int]) -> dict[str, float | int]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
    }


def main() -> int:
    tokenizer_path = ROOT / ".tokenizer_cache" / "tokenizer.json"
    if not tokenizer_path.exists():
        raise SystemExit(
            "Pinned tokenizer.json is absent from .tokenizer_cache; see the "
            "fetch URL recorded in the dataset notes."
        )
    tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()
    rows = [
        json.loads(line)
        for line in CONFIG.paths.instruction_dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_example = []
    for row in rows:
        instruction_tokens = len(tokenizer.encode(row["instruction"]).ids)
        response_tokens = len(tokenizer.encode(row["response"]).ids)
        combined_tokens = len(
            tokenizer.encode(row["instruction"] + "\n" + row["response"]).ids
        )
        per_example.append(
            {
                "id": row["id"],
                "split": row["split"],
                "instruction_tokens": instruction_tokens,
                "response_tokens_including_disclaimer": response_tokens,
                "combined_tokens_without_chat_template": combined_tokens,
            }
        )
    combined = [item["combined_tokens_without_chat_template"] for item in per_example]
    response = [item["response_tokens_including_disclaimer"] for item in per_example]
    instruction = [item["instruction_tokens"] for item in per_example]
    audit = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokenizer": {
            "model_id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "tokenizer_json_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "source_url": (
                "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/"
                + CONFIG.model.target_revision
                + "/tokenizer.json"
            ),
        },
        "measurement": "tokenizers.Tokenizer.encode(plain text).ids; no special tokens or chat-template control tokens added",
        "counts": len(rows),
        "instruction_tokens": summary(instruction),
        "response_tokens_including_disclaimer": summary(response),
        "combined_tokens_without_chat_template": summary(combined),
        "per_example": per_example,
    }
    CONFIG.paths.reports.mkdir(parents=True, exist_ok=True)
    output = CONFIG.paths.reports / "tokenizer_length_audit.json"
    output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: audit[key] for key in (
        "tokenizer", "instruction_tokens", "response_tokens_including_disclaimer",
        "combined_tokens_without_chat_template",
    )}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

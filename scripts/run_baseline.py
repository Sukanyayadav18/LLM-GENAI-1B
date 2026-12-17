#!/usr/bin/env python3
"""Run the fixed three-prompt bfloat16 baseline and persist its outputs.

The runner has two purposes:

1. ``--preflight-only`` validates the three locked prompts and checks whether
   this interpreter/GPU can execute the pinned model. It never fabricates model
   outputs when a runtime dependency or GPU is missing.
2. With a working CUDA runtime, the default mode loads the pinned target model
   in bfloat16, prints the required architecture facts, runs the same three
   prompts with no user-supplied system message, and saves raw/final outputs
   as JSON, CSV, and Markdown for reuse in Parts B3 and C1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402
from reproducibility import seed_everything  # noqa: E402


REQUIRED_MODULES = ("torch", "transformers", "accelerate", "safetensors")
PAGE_MARKER_RE = re.compile(r"^\[\[PAGE (\d{4})\]\][ \t]*$", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
EXPECTED_PROMPT_IDS = ("B01", "B02", "B03")
EXPECTED_QUESTION_TYPES = ("factual", "procedural", "comparative")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def read_marked_pages(path: Path) -> dict[int, str]:
    raw = path.read_text(encoding="utf-8")
    matches = list(PAGE_MARKER_RE.finditer(raw))
    numbers = [int(match.group(1)) for match in matches]
    if numbers != sorted(set(numbers)):
        raise ValueError(f"{path.name}: page markers are not strictly increasing")
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        pages[numbers[index]] = raw[match.end():end].strip()
    return pages


def load_and_validate_prompts() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = CONFIG.prompts.baseline_registry
    registry = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if registry.get("schema_version") != "1.0":
        errors.append("unexpected schema_version")
    if registry.get("registry_id") != "baseline":
        errors.append("registry_id must be 'baseline'")
    if registry.get("locked") is not True:
        errors.append("prompt registry must be locked before baseline execution")
    if registry.get("system_prompt") is not None:
        errors.append("baseline registry must not define a user-supplied system prompt")
    prompts = registry.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != CONFIG.prompts.baseline_count:
        errors.append("baseline registry must contain exactly three prompts")
        prompts = prompts if isinstance(prompts, list) else []

    ids = tuple(prompt.get("id") for prompt in prompts)
    types = tuple(prompt.get("question_type") for prompt in prompts)
    if ids != EXPECTED_PROMPT_IDS:
        errors.append(f"prompt IDs must be exactly {EXPECTED_PROMPT_IDS}, found {ids}")
    if types != EXPECTED_QUESTION_TYPES:
        errors.append(f"question types must be exactly {EXPECTED_QUESTION_TYPES}, found {types}")
    if len({prompt.get("prompt") for prompt in prompts}) != len(prompts):
        errors.append("prompt texts must be unique")

    for prompt in prompts:
        prompt_id = prompt.get("id", "<missing>")
        for key in (
            "prompt",
            "question_type",
            "topic",
            "source_ids",
            "evidence_pages",
            "expected_key_points",
            "reference_answer",
            "evidence_quotes",
        ):
            if not prompt.get(key):
                errors.append(f"{prompt_id}: missing or empty {key}")
        if not isinstance(prompt.get("source_ids"), list) or len(prompt.get("source_ids", [])) != 1:
            errors.append(f"{prompt_id}: expected one primary source_id for evidence checking")
            continue
        source_id = prompt["source_ids"][0]
        cleaned_path = CONFIG.paths.domain_corpus / f"{source_id}.txt"
        if not cleaned_path.is_file():
            errors.append(f"{prompt_id}: cleaned source not found: {cleaned_path.name}")
            continue
        pages = read_marked_pages(cleaned_path)
        missing_pages = [page for page in prompt.get("evidence_pages", []) if page not in pages]
        if missing_pages:
            errors.append(f"{prompt_id}: evidence pages absent from cleaned text: {missing_pages}")
            continue
        evidence_norm = normalize_space(
            " ".join(pages[page] for page in prompt["evidence_pages"])
        )
        for quote in prompt.get("evidence_quotes", []):
            if normalize_space(quote) not in evidence_norm:
                errors.append(f"{prompt_id}: evidence quote not found on cited pages: {quote!r}")
        if len(WORD_RE.findall(prompt.get("prompt", ""))) == 0:
            errors.append(f"{prompt_id}: prompt has no word tokens")
        if not prompt.get("reference_answer", "").strip():
            errors.append(f"{prompt_id}: reference_answer is empty")

    if errors:
        raise ValueError("Prompt registry validation failed:\n- " + "\n- ".join(errors))
    return registry, prompts


def packages_present() -> dict[str, bool]:
    return {name: bool(importlib.util.find_spec(name)) for name in REQUIRED_MODULES}


def gpu_facts() -> list[dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    command = [
        executable,
        "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    records: list[dict[str, Any]] = []
    if result.returncode != 0:
        return records
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 6:
            continue
        index, name, total_mib, free_mib, driver, capability = fields
        records.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_mib": float(total_mib),
                "memory_free_mib": float(free_mib),
                "memory_total_gib": round(float(total_mib) / 1024, 2),
                "memory_free_gib": round(float(free_mib) / 1024, 2),
                "driver_version": driver,
                "compute_capability": capability,
            }
        )
    return records


def build_preflight(registry: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    modules = packages_present()
    torch_runtime: dict[str, Any] | None = None
    blockers: list[str] = []
    for name, installed in modules.items():
        if not installed:
            blockers.append(f"Required Python module '{name}' is not installed in this interpreter.")
    if all(modules.values()):
        import torch

        torch_runtime = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "cuda_device_names": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available()
                else []
            ),
        }
        if not torch.cuda.is_available():
            blockers.append("PyTorch reports CUDA is not available; bfloat16 GPU baseline cannot run.")
    gpus = gpu_facts()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    elif max(gpu["memory_total_gib"] for gpu in gpus) < 6.0:
        blockers.append(
            "Detected GPU has less than the conservative 6 GiB estimate for a bfloat16 "
            "1.5B target plus KV cache/logits; use the planned T4/A100 runtime."
        )

    prompt_facts = [
        {
            "id": prompt["id"],
            "question_type": prompt["question_type"],
            "source_ids": prompt["source_ids"],
            "evidence_pages": prompt["evidence_pages"],
            "prompt_word_count": len(WORD_RE.findall(prompt["prompt"])),
            "reference_answer_word_count": len(WORD_RE.findall(prompt["reference_answer"])),
        }
        for prompt in prompts
    ]
    return {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_gpu_execution" if not blockers else "blocked_before_model_load",
        "blockers": blockers,
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "modules_available": modules,
            "torch_runtime": torch_runtime,
            "nvidia_smi_gpus": gpus,
        },
        "prompt_registry": {
            "path": str(CONFIG.prompts.baseline_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.baseline_registry),
            "registry_id": registry["registry_id"],
            "version": registry["version"],
            "locked": registry["locked"],
            "prompt_count": len(prompts),
            "system_prompt": registry["system_prompt"],
            "prompts": prompt_facts,
        },
        "target_model": {
            "id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "requested_dtype": CONFIG.model.dtype,
        },
    }


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.baseline_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.baseline_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def ensure_disclaimer(raw_output: str) -> tuple[str, bool]:
    """Return displayed response with exact disclaimer; never change raw output."""

    disclaimer = CONFIG.dataset.disclaimer
    stripped = raw_output.strip()
    if disclaimer in stripped:
        return stripped, False
    if not stripped:
        return disclaimer, True
    return stripped + "\n\n" + disclaimer, True


def measured_architecture(model: Any, torch: Any) -> dict[str, Any]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    config = model.config
    required = {
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "hidden_size": getattr(config, "hidden_size", None),
        "vocab_size": getattr(config, "vocab_size", None),
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"model config did not expose architecture fields: {missing}")

    param_devices = sorted({str(parameter.device) for parameter in model.parameters()})
    param_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    device_map = getattr(model, "hf_device_map", None)
    try:
        json.dumps(device_map)
    except TypeError:
        device_map = {str(key): str(value) for key, value in (device_map or {}).items()}
    return {
        "status": "measured_from_loaded_model",
        "model_id": CONFIG.model.target_id,
        "requested_revision": CONFIG.model.target_revision,
        "resolved_commit_hash": getattr(config, "_commit_hash", None),
        "total_parameter_count": int(total_parameters),
        "trainable_parameter_count": int(trainable_parameters),
        "decoder_layer_count": int(required["num_hidden_layers"]),
        "hidden_size": int(required["hidden_size"]),
        "vocabulary_size": int(required["vocab_size"]),
        "num_attention_heads": getattr(config, "num_attention_heads", None),
        "num_key_value_heads": getattr(config, "num_key_value_heads", None),
        "intermediate_size": getattr(config, "intermediate_size", None),
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "tie_word_embeddings": bool(getattr(config, "tie_word_embeddings", False)),
        "parameter_count_matches_pinned_metadata": (
            int(total_parameters) == CONFIG.model.target_num_parameters
        ),
        "loaded_parameter_dtypes": param_dtypes,
        "parameter_devices": param_devices,
        "all_parameters_on_cuda": bool(param_devices)
        and all(device.startswith("cuda") for device in param_devices),
        "device_map": device_map,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_names": (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        ),
    }


def render_baseline_report(architecture: dict[str, Any], outputs: dict[str, Any]) -> str:
    lines = [
        "# Baseline model report — pre-adaptation, bfloat16",
        "",
        f"Completed at `{outputs['completed_at_utc']}`.",
        "",
        "## Status",
        "",
        "- Baseline completion: **True (measured model run)**",
        "- Prompts: **3** — one factual, one procedural, one comparative.",
        "- Model mode: **base target, bfloat16, no adapter**.",
        "- System message: **none supplied by the experiment**; the tokenizer's native chat "
        "template is used. For Qwen2.5 it inserts its own fixed default system line when "
        "no system message is passed; this is recorded per run as "
        "`native_chat_template_default_system_present`.",
        "",
        "## Architecture report",
        "",
        "| Field | Measured value |",
        "|---|---:|",
        f"| Target model | `{architecture['model_id']}` |",
        f"| Requested revision | `{architecture['requested_revision']}` |",
        f"| Total parameter count | {architecture['total_parameter_count']:,} |",
        f"| Trainable parameter count (no adapter) | {architecture['trainable_parameter_count']:,} |",
        f"| Decoder layers | {architecture['decoder_layer_count']} |",
        f"| Hidden size | {architecture['hidden_size']} |",
        f"| Vocabulary size | {architecture['vocabulary_size']} |",
        f"| Attention heads | {architecture['num_attention_heads']} |",
        f"| Key/value heads | {architecture['num_key_value_heads']} |",
        f"| Loaded parameter dtypes | {', '.join(architecture['loaded_parameter_dtypes'])} |",
        f"| Parameter devices | {', '.join(architecture['parameter_devices'])} |",
        "",
        "The total parameter count matches the pinned metadata: "
        f"**{architecture['parameter_count_matches_pinned_metadata']}**.",
        "",
        "## Baseline generation settings",
        "",
        f"- `max_new_tokens`: {outputs['decoding']['max_new_tokens']}",
        "- `do_sample`: False; `num_beams`: 1; greedy decoding.",
        "- `max_new_tokens` applies to the raw generation. The exact mandatory disclaimer "
        "is appended afterwards if the model does not emit it.",
        f"- Global seed: {outputs['seed']}.",
        "- Chat template: target tokenizer's native template, `add_generation_prompt=True`.",
        "- Prompt text is unchanged from `prompts/baseline_prompts.json`.",
        "",
        "## Saved baseline outputs",
        "",
    ]
    for run in outputs["runs"]:
        lines.extend(
            [
                f"### {run['id']} — {run['question_type']} — {run['topic']}",
                "",
                "**Prompt (user only):**",
                "",
                "> " + run["prompt"].replace("\n", " "),
                "",
                f"**Raw generated output** ({run['generated_tokens']} tokens, "
                f"{run['elapsed_seconds']:.3f} s, {run['tokens_per_second']:.2f} tok/s; "
                f"disclaimer appended by wrapper: {run['disclaimer_appended']}):",
                "",
            ]
        )
        raw = run["raw_output"].strip()
        if raw:
            lines.extend("    " + line for line in raw.splitlines())
        else:
            lines.append("    (empty raw output)")
        lines.extend(
            [
                "",
                f"**Saved final output** (with required disclaimer):",
                "",
            ]
        )
        lines.extend("    " + line for line in run["final_output"].splitlines())
        lines.extend(
            [
                "",
                f"- Input tokens: {run['input_tokens']}; generated tokens: "
                f"{run['generated_tokens']}; ended with EOS: {run['ended_with_eos']}; "
                f"hit output limit without EOS: {run['hit_max_new_tokens_without_eos']}.",
                f"- Peak allocated GPU memory during generation: "
                f"{run['peak_generation_vram_gib']:.3f} GiB.",
                "",
            ]
        )
    lines.extend(
        [
            "## Observations to carry into Part B3",
            "",
            f"- Across three prompts, the model produced a total of "
            f"{sum(run['generated_tokens'] for run in outputs['runs'])} tokens in "
            f"{sum(run['elapsed_seconds'] for run in outputs['runs']):.3f} s of generation.",
            f"- The raw base model omitted the required disclaimer in "
            f"{sum(run['disclaimer_appended'] for run in outputs['runs'])} of 3 outputs; "
            "those omissions were handled only by the deterministic output wrapper.",
            f"- Raw outputs that reached the token limit without EOS: "
            f"{sum(run['hit_max_new_tokens_without_eos'] for run in outputs['runs'])} of 3.",
            "- This report records measurements and saved outputs only. Correctness, "
            "completeness, terminology, and hallucination comparisons against the "
            "fine-tuned adapter belong to Part B3 and require inspecting the actual text.",
            "",
            "## Reuse",
            "",
            "- For B3, generate adapter outputs on the exact prompt text in the registry and "
            "compare both raw and final responses using the same scoring criteria.",
            "- For C1, reuse these three prompts unchanged with `max_new_tokens=150`.",
            "- `outputs.json` is the full machine-readable record; `outputs.csv` is the "
            "Markdown/CSV form requested by Part A Step 2.",
            "",
        ]
    )
    return "\n".join(lines)


def execute_baseline(
    registry: dict[str, Any], prompts: list[dict[str, Any]], preflight: dict[str, Any]
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    CONFIG.paths.baseline_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(CONFIG.seed)
    torch.cuda.empty_cache()
    started_at = utc_now()

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.model.tokenizer_id,
        revision=CONFIG.model.target_revision,
        trust_remote_code=CONFIG.model.trust_remote_code,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    architecture = measured_architecture(model, torch)
    if not architecture["all_parameters_on_cuda"]:
        raise RuntimeError("Not all model parameters are on CUDA; refusing GPU baseline measurement.")
    if "torch.bfloat16" not in architecture["loaded_parameter_dtypes"]:
        raise RuntimeError(
            f"Model weights are not loaded in bfloat16: {architecture['loaded_parameter_dtypes']}"
        )
    architecture["measured_at_utc"] = utc_now()
    CONFIG.paths.baseline_architecture_json.write_text(
        json.dumps(architecture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    runs: list[dict[str, Any]] = []
    generation_started = utc_now()
    for prompt in prompts:
        # No system message is supplied: only the user turn appears here.
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = int(encoded["input_ids"].shape[1])
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        default_system_present = rendered_prompt.lstrip().startswith(
            "<|im_start|>system\n"
        )

        seed_everything(CONFIG.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            sequence = model.generate(
                **encoded,
                max_new_tokens=CONFIG.max_new_tokens,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        torch.cuda.synchronize()
        elapsed_seconds = time.perf_counter() - start
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3

        prompt_tokens = int(encoded["input_ids"].shape[1])
        generated_ids = sequence[0, prompt_tokens:].detach().cpu()
        generated_tokens = int(generated_ids.numel())
        raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        generated_list = generated_ids.tolist()
        ended_with_eos = tokenizer.eos_token_id in generated_list
        hit_limit = (
            generated_tokens >= CONFIG.max_new_tokens and not ended_with_eos
        )
        final_output, disclaimer_appended = ensure_disclaimer(raw_output)
        elapsed = max(elapsed_seconds, 1e-9)

        run = {
            **{key: prompt[key] for key in (
                "id", "question_type", "topic", "prompt", "source_ids",
                "evidence_pages", "expected_key_points", "reference_answer",
            )},
            "messages_sent_to_chat_template": messages,
            "native_chat_template_default_system_present": default_system_present,
            "rendered_prompt": rendered_prompt,
            "input_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "elapsed_seconds": round(elapsed_seconds, 4),
            "tokens_per_second": round(generated_tokens / elapsed, 4),
            "peak_generation_vram_gib": round(peak_vram, 4),
            "ended_with_eos": ended_with_eos,
            "hit_max_new_tokens_without_eos": hit_limit,
            "generated_token_ids": generated_list,
            "raw_output": raw_output,
            "final_output": final_output,
            "disclaimer_appended": disclaimer_appended,
        }
        runs.append(run)
        print(
            f"{prompt['id']}: {generated_tokens} tokens in {elapsed_seconds:.3f}s "
            f"({run['tokens_per_second']:.2f} tok/s), "
            f"disclaimer appended={disclaimer_appended}",
            flush=True,
        )

    completed_at = utc_now()
    outputs: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "completed",
        "started_at_utc": started_at,
        "generation_started_at_utc": generation_started,
        "completed_at_utc": completed_at,
        "seed": CONFIG.seed,
        "prompt_registry": {
            "path": str(CONFIG.prompts.baseline_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.baseline_registry),
            "registry_id": registry["registry_id"],
            "version": registry["version"],
            "locked": registry["locked"],
            "system_prompt": registry["system_prompt"],
        },
        "model": {
            "id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "mode": "base_model_pre_adaptation",
            "requested_dtype": "bfloat16",
            "quantized": False,
            "adapter_loaded": False,
        },
        "decoding": {
            "strategy": "greedy",
            "max_new_tokens": CONFIG.max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "repetition_penalty": 1.0,
            "use_cache": True,
        },
        "disclaimer_wrapper": {
            "exact_sentence": CONFIG.dataset.disclaimer,
            "rule": "If the raw generation does not already contain the exact sentence, append it after generation without modifying the raw output. Appended text is not part of max_new_tokens.",
        },
        "architecture_report_path": str(
            CONFIG.paths.baseline_architecture_json.relative_to(ROOT).as_posix()
        ),
        "runs": runs,
    }
    CONFIG.paths.baseline_outputs_json.write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_columns = [
        "id", "question_type", "topic", "prompt", "raw_output", "final_output",
        "disclaimer_appended", "input_tokens", "generated_tokens",
        "elapsed_seconds", "tokens_per_second", "ended_with_eos",
        "hit_max_new_tokens_without_eos", "peak_generation_vram_gib",
        "native_chat_template_default_system_present",
    ]
    with CONFIG.paths.baseline_outputs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    CONFIG.paths.baseline_report.write_text(
        render_baseline_report(architecture, outputs), encoding="utf-8"
    )
    preflight["execution_status"] = "baseline_completed"
    preflight["completed_at_utc"] = completed_at
    write_preflight(preflight)
    print(f"Baseline outputs JSON: {CONFIG.paths.baseline_outputs_json}")
    print(f"Baseline outputs CSV:  {CONFIG.paths.baseline_outputs_csv}")
    print(f"Architecture report:  {CONFIG.paths.baseline_architecture_json}")
    print(f"Baseline report:      {CONFIG.paths.baseline_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-prompts",
        action="store_true",
        help="Validate only the locked prompt registry and its evidence quotes; do not inspect runtime or write artifacts.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate prompts and runtime, write preflight.json, and do not load the model.",
    )
    args = parser.parse_args()

    registry, prompts = load_and_validate_prompts()
    if args.check_prompts:
        print("PROMPT REGISTRY VALID")
        print(f"registry_sha256={sha256_file(CONFIG.prompts.baseline_registry)}")
        for prompt in prompts:
            print(f"{prompt['id']} | {prompt['question_type']} | {prompt['prompt']}")
        return 0

    preflight = build_preflight(registry, prompts)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("BASELINE NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.baseline_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.baseline_preflight_json}")
        return 0

    try:
        return execute_baseline(registry, prompts, preflight)
    except Exception as error:
        failure_record = {
            **preflight,
            "execution_status": "failed_after_preflight",
            "failed_at_utc": utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        write_preflight(failure_record)
        print("BASELINE EXECUTION FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

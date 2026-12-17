#!/usr/bin/env python3
"""Compare Adapter B with the saved bfloat16 baseline on the same three prompts.

This is the Part B3 evaluation stage. It never invents missing baseline or
adapter outputs. Preflight checks all prerequisites before loading the model:
completed baseline outputs, a completed training run/saved adapter, the locked
three-prompt registry, required packages, and GPU memory.

On success it generates the three adapter responses under the same settings as
the baseline, saves them, and writes objective side-by-side metrics plus a
structured qualitative review template. The qualitative correctness /
terminology / completeness / hallucination judgments are deliberately left for
the reviewer; they are not inferred from token counts or surface similarity.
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
from run_baseline import ensure_disclaimer, load_and_validate_prompts  # noqa: E402


REQUIRED_MODULES = ("torch", "transformers", "peft", "accelerate")
ALNUM_RE = re.compile(r"[a-z0-9]+")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text: str) -> list[str]:
    return ALNUM_RE.findall(text.lower())


def jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def package_versions() -> dict[str, str | None]:
    import importlib.metadata as metadata

    answers: dict[str, str | None] = {}
    for name in REQUIRED_MODULES:
        try:
            answers[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            answers[name] = None
    return answers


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
        result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    records: list[dict[str, Any]] = []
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


def adapter_files_exist() -> bool:
    return any(
        (CONFIG.paths.adapter / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def validate_baseline_outputs(
    registry: dict[str, Any], prompts: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    path = CONFIG.paths.baseline_outputs_json
    if not path.is_file():
        return None, [f"Baseline outputs are missing: {path.relative_to(ROOT).as_posix()}."]
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, [f"Could not read baseline outputs: {error}"]
    if baseline.get("status") != "completed":
        errors.append("Baseline outputs do not have status='completed'.")
    registry_hash = baseline.get("prompt_registry", {}).get("sha256")
    if registry_hash != sha256_file(CONFIG.prompts.baseline_registry):
        errors.append(
            "The baseline was generated with a different baseline_prompts.json hash; "
            "rerun the baseline before comparing."
        )
    baseline_model = baseline.get("model", {})
    if baseline_model.get("id") != CONFIG.model.target_id:
        errors.append("Baseline model id does not match CONFIG.model.target_id.")
    if baseline_model.get("revision") != CONFIG.model.target_revision:
        errors.append("Baseline model revision does not match the pinned target revision.")
    if baseline_model.get("mode") != "base_model_pre_adaptation":
        errors.append("Baseline is not marked as the base/pre-adaptation run.")
    decoding = baseline.get("decoding", {})
    expected_decoding = {
        "strategy": "greedy",
        "max_new_tokens": CONFIG.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "repetition_penalty": 1.0,
        "use_cache": True,
    }
    for key, expected in expected_decoding.items():
        if decoding.get(key) != expected:
            errors.append(
                f"Baseline decoding[{key!r}] is {decoding.get(key)!r}, expected {expected!r}."
            )
    baseline_runs = baseline.get("runs")
    if not isinstance(baseline_runs, list) or len(baseline_runs) != len(prompts):
        errors.append("Baseline must contain exactly three runs.")
    else:
        baseline_by_id = {run.get("id"): run for run in baseline_runs}
        if list(baseline_by_id) != [prompt["id"] for prompt in prompts]:
            errors.append("Baseline prompt IDs/order do not match the locked registry.")
        for prompt in prompts:
            run = baseline_by_id.get(prompt["id"])
            if run is None:
                continue
            if run.get("prompt") != prompt["prompt"]:
                errors.append(f"{prompt['id']}: baseline prompt text differs from the locked registry.")
            if not isinstance(run.get("raw_output"), str) or not run["raw_output"].strip():
                errors.append(f"{prompt['id']}: baseline raw_output is empty or not a string.")
            final = run.get("final_output", "")
            if not isinstance(final, str) or not final.endswith(CONFIG.dataset.disclaimer):
                errors.append(f"{prompt['id']}: baseline final_output lacks the mandatory disclaimer.")
    if not CONFIG.paths.baseline_architecture_json.is_file():
        errors.append("Baseline architecture.json is missing.")
    return baseline, errors


def validate_adapter_artifacts() -> list[str]:
    errors: list[str] = []
    adapter_dir = CONFIG.paths.adapter
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        errors.append("Trained adapter_config.json is missing from artifacts/adapter_b/.")
    else:
        try:
            adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
            if adapter_config.get("r") != CONFIG.adapter.r:
                errors.append("Saved adapter r does not match Adapter B (r=16).")
            if adapter_config.get("lora_alpha") != CONFIG.adapter.lora_alpha:
                errors.append("Saved adapter lora_alpha does not match Adapter B (32).")
            saved_targets = adapter_config.get("target_modules")
            if isinstance(saved_targets, str):
                saved_targets = [saved_targets]
            if set(saved_targets or []) != set(CONFIG.adapter.target_modules):
                errors.append("Saved adapter target_modules do not match Adapter B.")
            base_name = str(adapter_config.get("base_model_name_or_path", ""))
            if CONFIG.model.target_id not in base_name:
                errors.append("Saved adapter base_model_name_or_path does not match the target model.")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Could not read saved adapter_config.json: {error}")
    if not adapter_files_exist():
        errors.append("Saved adapter weights (adapter_model.safetensors or .bin) are missing.")
    summary_path = CONFIG.paths.training_summary_json
    if not summary_path.is_file():
        errors.append("Training summary is missing; run the Phase 5 training first.")
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != "completed":
                errors.append("Training summary does not report status='completed'.")
            if summary.get("adapter", {}).get("name") != "B":
                errors.append("Training summary is not for Adapter B.")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Could not read training summary: {error}")
    return errors


def build_preflight(
    registry: dict[str, Any], prompts: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    modules = {
        name: bool(importlib.util.find_spec(name)) for name in REQUIRED_MODULES
    }
    blockers: list[str] = []
    for name, available in modules.items():
        if not available:
            blockers.append(f"Required Python module '{name}' is not installed in this interpreter.")
    baseline, baseline_errors = validate_baseline_outputs(registry, prompts)
    blockers.extend(baseline_errors)
    blockers.extend(validate_adapter_artifacts())

    torch_runtime: dict[str, Any] | None = None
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
            blockers.append("PyTorch reports CUDA is not available; bfloat16 adapter evaluation requires a GPU.")
    gpus = gpu_facts()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    elif max(gpu["memory_total_gib"] for gpu in gpus) < 6.0:
        blockers.append(
            "Detected GPU has less than the conservative 6 GiB estimate for the bfloat16 "
            "1.5B target with adapter; use the planned T4/A100 runtime."
        )
    preflight = {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_adapter_evaluation" if not blockers else "blocked_before_model_load",
        "blockers": blockers,
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "modules_available": modules,
            "package_versions": package_versions(),
            "torch_runtime": torch_runtime,
            "nvidia_smi_gpus": gpus,
        },
        "prompt_registry": {
            "path": str(CONFIG.prompts.baseline_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.baseline_registry),
            "locked": registry["locked"],
            "system_prompt": registry["system_prompt"],
            "prompts": [
                {
                    "id": prompt["id"],
                    "question_type": prompt["question_type"],
                    "source_ids": prompt["source_ids"],
                    "evidence_pages": prompt["evidence_pages"],
                }
                for prompt in prompts
            ],
        },
        "prerequisites": {
            "baseline_outputs_present": CONFIG.paths.baseline_outputs_json.is_file(),
            "baseline_architecture_present": CONFIG.paths.baseline_architecture_json.is_file(),
            "adapter_config_present": (CONFIG.paths.adapter / "adapter_config.json").is_file(),
            "adapter_weights_present": adapter_files_exist(),
            "training_summary_present": CONFIG.paths.training_summary_json.is_file(),
            "baseline_validation_errors": baseline_errors,
        },
        "planned_evaluation": {
            "mode": "base_model_plus_adapter_b_in_bfloat16",
            "baseline_mode": "base_model_only_in_bfloat16",
            "max_new_tokens": CONFIG.max_new_tokens,
            "decoding": "greedy, do_sample=False, num_beams=1, repetition_penalty=1.0",
            "system_prompt_supplied": False,
            "seed": CONFIG.seed,
            "prompt_count": len(prompts),
        },
    }
    return preflight, baseline


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.evaluation_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.adapter_eval_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def render_report(comparison: dict[str, Any]) -> str:
    lines = [
        "# Adapter B versus baseline — three-prompt evaluation",
        "",
        f"Generated at `{comparison['completed_at_utc']}`.",
        "",
        "## Status",
        "",
        "- Generation and automatic comparison: **complete**.",
        "- Qualitative review: **pending manual scoring**; see "
        "`artifacts/evaluation/qualitative_review_template.json`.",
        "- Same three locked prompts for both models; same greedy decoding settings.",
        "",
        "## Conditions",
        "",
        f"- Baseline: `{comparison['conditions']['baseline']}`.",
        f"- Adapter run: `{comparison['conditions']['adapter']}`.",
        "- Both runs use the target tokenizer and the same locked prompts. Only the "
        "fine-tuned LoRA adapter differs between the two generation conditions.",
        "- No user-supplied system prompt is used. The tokenizer's native Qwen chat "
        "template inserts its own default system line when no system role is passed.",
        f"- `max_new_tokens={comparison['conditions']['max_new_tokens']}`, greedy, seed "
        f"{comparison['conditions']['seed']}.",
        "- Raw generations are saved before compliance wrapping. The exact mandatory "
        "disclaimer is appended afterwards only when absent.",
        "",
        "## Objective comparison",
        "",
        "| ID | Type | Baseline tokens | Adapter tokens | Delta | Baseline raw had disclaimer | Adapter raw had disclaimer | Adapter disclaimer appended | Raw token overlap |",
        "|---|---|---:|---:|---:|---|---|---|---:|",
    ]
    for item in comparison["items"]:
        a = item["automatic_metrics"]
        lines.append(
            f"| {item['id']} | {item['question_type']} | {a['baseline_generated_tokens']} | "
            f"{a['adapter_generated_tokens']} | {a['generated_token_delta']:+d} | "
            f"{a['baseline_raw_contains_disclaimer']} | {a['adapter_raw_contains_disclaimer']} | "
            f"{a['adapter_disclaimer_appended']} | {a['raw_output_token_jaccard']:.3f} |"
        )
    lines.extend(
        [
            "",
            "These are **surface/operational measurements only**. Token count, speed, "
            "disclaimer emission, and word overlap are not measures of clinical accuracy.",
            "",
            "## Prompt-by-prompt review material",
            "",
        ]
    )
    for item in comparison["items"]:
        lines.extend(
            [
                f"### {item['id']} — {item['question_type']} — {item['topic']}",
                "",
                "**Prompt (sent unchanged to both models):**",
                "",
                "> " + item["prompt"],
                "",
                "**Grading reference (from the locked registry; not shown to the model):**",
                "",
                item["reference_answer"],
                "",
                "**Expected key points:**",
                "",
            ]
        )
        lines.extend(f"- {point}" for point in item["expected_key_points"])
        lines.extend(
            [
                "",
                f"**Baseline raw output** — {item['baseline']['generated_tokens']} tokens; "
                f"{item['baseline']['elapsed_seconds']:.3f} s; "
                f"hit limit without EOS: {item['baseline']['hit_max_new_tokens_without_eos']}:",
                "",
            ]
        )
        lines.extend("    " + line for line in item["baseline"]["raw_output"].splitlines())
        lines.extend(["", "**Adapter B raw output** — "
                      f"{item['adapter']['generated_tokens']} tokens; "
                      f"{item['adapter']['elapsed_seconds']:.3f} s; "
                      f"hit limit without EOS: {item['adapter']['hit_max_new_tokens_without_eos']}:", ""])
        lines.extend("    " + line for line in item["adapter"]["raw_output"].splitlines())
        lines.extend(
            [
                "",
                f"**Baseline final output (with required disclaimer):**",
                "",
            ]
        )
        lines.extend("    " + line for line in item["baseline"]["final_output"].splitlines())
        lines.extend(["", "**Adapter B final output (with required disclaimer):**", ""])
        lines.extend("    " + line for line in item["adapter"]["final_output"].splitlines())
        lines.extend(["", "**Reviewer judgment for this prompt:** record correctness, terminology, "
                      "completeness, and any hallucinations in the review template. Do not "
                      "infer these from length or overlap.", ""])
    lines.extend(
        [
            "## Required qualitative review",
            "",
            "Complete `artifacts/evaluation/qualitative_review_template.json` after reading "
            "the raw outputs above against the supplied reference and cited source pages.",
            "",
            "For both baseline and adapter judge:",
            "",
            "- **Correctness (0–3):** 0 incorrect, 1 major errors, 2 mostly correct with minor error, 3 accurate against grading reference.",
            "- **Terminology (0–3):** 0 inaccurate/non-clinical, 1 many errors, 2 mostly correct with minor imprecision, 3 precise and appropriate.",
            "- **Completeness (0–3):** 0 misses answer, 1 many key points missing, 2 most key points covered, 3 all important key points covered.",
            "- **Hallucinations:** list unsupported claims, fabricated doses, invented contraindications, or outside-corpus assertions; state `none observed` if none.",
            "- Add concise evidence-based notes and state which response is preferred per prompt.",
            "",
            "The mandatory disclaimer is not evidence of correctness. A response that merely "
            "repeats the question, gives an incomplete answer, or reaches the output cap should "
            "be scored down and that limitation documented.",
            "",
            "This report contains measured outputs only; no qualitative score is asserted "
            "before reviewer inspection.",
            "",
        ]
    )
    return "\n".join(lines)


def execute_evaluation(
    registry: dict[str, Any], prompts: list[dict[str, Any]], baseline: dict[str, Any]
) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    CONFIG.paths.evaluation_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    seed_everything(CONFIG.seed)
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.model.tokenizer_id,
        revision=CONFIG.model.target_revision,
        trust_remote_code=CONFIG.model.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise RuntimeError("Tokenizer must define pad/eos IDs")

    base = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    base_parameter_count = sum(parameter.numel() for parameter in base.parameters())
    model = PeftModel.from_pretrained(base, str(CONFIG.paths.adapter), is_trainable=False)
    model.eval()
    parameter_devices = sorted({str(parameter.device) for parameter in model.parameters()})
    if not parameter_devices or not all(device.startswith("cuda") for device in parameter_devices):
        raise RuntimeError(f"Not all evaluation parameters are on CUDA: {parameter_devices}")
    dtype_counts: dict[str, int] = {}
    for parameter in model.parameters():
        key = str(parameter.dtype)
        dtype_counts[key] = dtype_counts.get(key, 0) + parameter.numel()
    if not any("bfloat16" in key and int(count) > 0 for key, count in dtype_counts.items()):
        raise RuntimeError(f"Expected bfloat16 base parameters; observed dtypes {dtype_counts}")

    runs: list[dict[str, Any]] = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_tokens = int(encoded["input_ids"].shape[1])
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        default_system_present = rendered.lstrip().startswith("<|im_start|>system\n")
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
        elapsed = max(time.perf_counter() - start, 1e-9)
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3
        prompt_tokens = int(encoded["input_ids"].shape[1])
        generated_ids = sequence[0, prompt_tokens:].detach().cpu()
        generated_list = generated_ids.tolist()
        raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        generated_tokens = int(generated_ids.numel())
        ended_with_eos = tokenizer.eos_token_id in generated_list
        hit_limit = generated_tokens >= CONFIG.max_new_tokens and not ended_with_eos
        final_output, disclaimer_appended = ensure_disclaimer(raw_output)
        run = {
            **{key: prompt[key] for key in (
                "id", "question_type", "topic", "prompt", "source_ids", "evidence_pages",
                "expected_key_points", "reference_answer",
            )},
            "messages_sent_to_chat_template": messages,
            "native_chat_template_default_system_present": default_system_present,
            "rendered_prompt": rendered,
            "input_tokens": input_tokens,
            "generated_tokens": generated_tokens,
            "elapsed_seconds": round(elapsed, 4),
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
        print(f"{prompt['id']}: {generated_tokens} tokens in {elapsed:.3f}s", flush=True)

    completed_at = utc_now()
    adapter_outputs = {
        "schema_version": "1.0",
        "status": "completed",
        "started_at_utc": started_at,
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
            "mode": "base_model_plus_adapter_b",
            "base_dtype": "bfloat16",
            "base_parameter_count": int(base_parameter_count),
            "adapter_name": "B",
            "adapter_path": str(CONFIG.paths.adapter.relative_to(ROOT).as_posix()),
            "adapter_trainable_at_inference": False,
            "parameter_devices": parameter_devices,
            "parameter_dtype_counts": dtype_counts,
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
            "rule": "If raw output does not already contain exact sentence, append after generation without changing raw output. Appended text is not part of max_new_tokens.",
        },
        "runs": runs,
    }
    CONFIG.paths.adapter_outputs_json.write_text(
        json.dumps(adapter_outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    csv_fields = [
        "id", "question_type", "topic", "prompt", "raw_output", "final_output",
        "disclaimer_appended", "input_tokens", "generated_tokens", "elapsed_seconds",
        "tokens_per_second", "ended_with_eos", "hit_max_new_tokens_without_eos",
        "peak_generation_vram_gib", "native_chat_template_default_system_present",
    ]
    with CONFIG.paths.adapter_outputs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    baseline_by_id = {run["id"]: run for run in baseline["runs"]}
    comparison_items = []
    review_rows = []
    for adapter_run in runs:
        baseline_run = baseline_by_id[adapter_run["id"]]
        baseline_raw = baseline_run["raw_output"]
        adapter_raw = adapter_run["raw_output"]
        metrics = {
            "baseline_generated_tokens": int(baseline_run["generated_tokens"]),
            "adapter_generated_tokens": int(adapter_run["generated_tokens"]),
            "generated_token_delta": int(adapter_run["generated_tokens"]) - int(baseline_run["generated_tokens"]),
            "baseline_elapsed_seconds": baseline_run["elapsed_seconds"],
            "adapter_elapsed_seconds": adapter_run["elapsed_seconds"],
            "baseline_raw_word_count": len(words(baseline_raw)),
            "adapter_raw_word_count": len(words(adapter_raw)),
            "baseline_raw_contains_disclaimer": CONFIG.dataset.disclaimer in baseline_raw,
            "adapter_raw_contains_disclaimer": CONFIG.dataset.disclaimer in adapter_raw,
            "baseline_disclaimer_appended": bool(baseline_run["disclaimer_appended"]),
            "adapter_disclaimer_appended": bool(adapter_run["disclaimer_appended"]),
            "baseline_hit_max_new_tokens_without_eos": bool(baseline_run["hit_max_new_tokens_without_eos"]),
            "adapter_hit_max_new_tokens_without_eos": bool(adapter_run["hit_max_new_tokens_without_eos"]),
            "raw_output_token_jaccard": round(jaccard(words(baseline_raw), words(adapter_raw)), 4),
            "raw_output_token_overlap_diagnostic_only": True,
        }
        comparison_items.append(
            {
                "id": adapter_run["id"],
                "question_type": adapter_run["question_type"],
                "topic": adapter_run["topic"],
                "prompt": adapter_run["prompt"],
                "source_ids": adapter_run["source_ids"],
                "evidence_pages": adapter_run["evidence_pages"],
                "expected_key_points": adapter_run["expected_key_points"],
                "reference_answer": adapter_run["reference_answer"],
                "baseline": {
                    **{key: baseline_run[key] for key in (
                        "raw_output", "final_output", "generated_tokens", "elapsed_seconds",
                        "tokens_per_second", "ended_with_eos", "hit_max_new_tokens_without_eos",
                        "disclaimer_appended",
                    )}
                },
                "adapter": {
                    **{key: adapter_run[key] for key in (
                        "raw_output", "final_output", "generated_tokens", "elapsed_seconds",
                        "tokens_per_second", "ended_with_eos", "hit_max_new_tokens_without_eos",
                        "disclaimer_appended",
                    )},
                    "native_chat_template_default_system_present": adapter_run[
                        "native_chat_template_default_system_present"
                    ],
                },
                "automatic_metrics": metrics,
            }
        )
        review_rows.append(
            {
                "id": adapter_run["id"],
                "question_type": adapter_run["question_type"],
                "prompt": adapter_run["prompt"],
                "reference_answer_and_key_points": {
                    "reference_answer": adapter_run["reference_answer"],
                    "expected_key_points": adapter_run["expected_key_points"],
                },
                "baseline_response": {
                    "raw_output": baseline_run["raw_output"],
                    "final_output": baseline_run["final_output"],
                    "correctness_0_3": None,
                    "terminology_0_3": None,
                    "completeness_0_3": None,
                    "hallucinations": "",
                    "evidence_notes": "",
                },
                "adapter_response": {
                    "raw_output": adapter_run["raw_output"],
                    "final_output": adapter_run["final_output"],
                    "correctness_0_3": None,
                    "terminology_0_3": None,
                    "completeness_0_3": None,
                    "hallucinations": "",
                    "evidence_notes": "",
                },
                "preferred_response": None,
                "comparison_inference": "",
            }
        )
    comparison = {
        "schema_version": "1.0",
        "status": "automatic_comparison_complete_pending_manual_review",
        "completed_at_utc": completed_at,
        "conditions": {
            "baseline": "base target in bfloat16, pre-adaptation, greedy decoding, no experiment system prompt",
            "adapter": "same base target in bfloat16 with Adapter B attached in inference mode, greedy decoding, no experiment system prompt",
            "max_new_tokens": CONFIG.max_new_tokens,
            "seed": CONFIG.seed,
            "note": "Evaluation uses the bfloat16 base plus LoRA adapter to match the baseline precision and isolate the adaptation effect. Training used 4-bit NF4 compute; this separate inference setup is stated explicitly.",
        },
        "items": comparison_items,
    }
    CONFIG.paths.comparison_metrics_json.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    flat_fields = [
        "id", "question_type", "baseline_generated_tokens", "adapter_generated_tokens",
        "generated_token_delta", "baseline_elapsed_seconds", "adapter_elapsed_seconds",
        "baseline_raw_word_count", "adapter_raw_word_count", "baseline_raw_contains_disclaimer",
        "adapter_raw_contains_disclaimer", "baseline_disclaimer_appended",
        "adapter_disclaimer_appended", "baseline_hit_max_new_tokens_without_eos",
        "adapter_hit_max_new_tokens_without_eos", "raw_output_token_jaccard",
    ]
    with CONFIG.paths.comparison_metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flat_fields, extrasaction="ignore")
        writer.writeheader()
        for item in comparison_items:
            writer.writerow({"id": item["id"], "question_type": item["question_type"], **item["automatic_metrics"]})

    review = {
        "schema_version": "1.0",
        "status": "pending_manual_review",
        "instructions": (
            "For each item read the baseline and adapter raw/final outputs against the "
            "reference answer and cited source pages. Fill correctness_0_3, terminology_0_3, "
            "and completeness_0_3 for both; list hallucinations; add evidence notes; set "
            "preferred_response to baseline, adapter, or tie; write a short comparison_inference."
        ),
        "scales": {
            "correctness_0_3": "0 incorrect; 1 major errors; 2 mostly correct with minor error; 3 accurate against reference",
            "terminology_0_3": "0 inaccurate/nonclinical; 1 many errors; 2 mostly precise with minor imprecision; 3 precise/appropriate",
            "completeness_0_3": "0 misses answer; 1 many key points missing; 2 most covered; 3 all important key points covered",
            "hallucinations": "Free text listing unsupported or fabricated claims; 'none observed' if none.",
        },
        "review_rows": review_rows,
        "overall_comparison_inference": "",
        "reviewer": "",
        "reviewed_at_utc": "",
    }
    CONFIG.paths.qualitative_review_template_json.write_text(
        json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.adapter_evaluation_report.write_text(
        render_report(comparison), encoding="utf-8"
    )
    print(f"Adapter outputs JSON: {CONFIG.paths.adapter_outputs_json}")
    print(f"Comparison metrics: {CONFIG.paths.comparison_metrics_json}")
    print(f"Qualitative review template: {CONFIG.paths.qualitative_review_template_json}")
    print(f"Comparison report: {CONFIG.paths.adapter_evaluation_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-prompts",
        action="store_true",
        help="Validate only the locked baseline prompt registry and its evidence quotes.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Record prerequisite/runtime status and stop before loading any model.",
    )
    args = parser.parse_args()

    registry, prompts = load_and_validate_prompts()
    if args.check_prompts:
        print("THREE LOCKED EVALUATION PROMPTS VALID")
        for prompt in prompts:
            print(f"{prompt['id']} | {prompt['question_type']} | {prompt['prompt']}")
        return 0

    preflight, baseline = build_preflight(registry, prompts)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("ADAPTER EVALUATION NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.adapter_eval_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.adapter_eval_preflight_json}")
        return 0
    try:
        code = execute_evaluation(registry, prompts, baseline)
        preflight["execution_status"] = "adapter_evaluation_completed_pending_manual_review"
        preflight["completed_at_utc"] = utc_now()
        write_preflight(preflight)
        return code
    except Exception as error:
        failure = {
            **preflight,
            "execution_status": "failed_after_preflight",
            "failed_at_utc": utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        write_preflight(failure)
        print("ADAPTER EVALUATION FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

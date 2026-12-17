#!/usr/bin/env python3
"""Run the Part C1 decoding comparison on the three locked prompts.

Seven configurations are timed on the base target in bfloat16:
  greedy, beam search (4 beams), top-k (50), top-p (0.9),
  and temperature scaling at 0.3, 0.7, 1.2.

All runs use the locked baseline prompts, no experiment-supplied system
message, greedy/beam deterministic settings where configured, and
max_new_tokens=150. Outputs and timing are saved. The required 100-word
deployment recommendation is left as a template for the author to complete
from the observed table; this script never invents that evidence.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as metadata
import importlib.util
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402
from reproducibility import seed_everything  # noqa: E402
from run_baseline import (  # noqa: E402
    ensure_disclaimer,
    load_and_validate_prompts,
    measured_architecture,
)


REQUIRED_MODULES = ("torch", "transformers", "accelerate")
EXPECTED_NAMES = (
    "greedy",
    "beam_search",
    "top_k",
    "top_p",
    "temperature_low_0p3",
    "temperature_medium_0p7",
    "temperature_high_1p2",
)
ALNUM_RE = re.compile(r"[a-z0-9]+")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def words(text: str) -> list[str]:
    return ALNUM_RE.findall(text.lower())


def validate_decoding_config() -> list[dict[str, Any]]:
    configs = [asdict(item) for item in CONFIG.decoding]
    names = tuple(item["name"] for item in configs)
    errors: list[str] = []
    if names != EXPECTED_NAMES:
        errors.append(f"decoding strategy names/order must be {EXPECTED_NAMES}, found {names}")
    expected_settings = {
        "greedy": (False, 1, 0, 1.0, 1.0),
        "beam_search": (False, 4, 0, 1.0, 1.0),
        "top_k": (True, 1, 50, 1.0, 1.0),
        "top_p": (True, 1, 0, 0.9, 1.0),
        "temperature_low_0p3": (True, 1, 0, 1.0, 0.3),
        "temperature_medium_0p7": (True, 1, 0, 1.0, 0.7),
        "temperature_high_1p2": (True, 1, 0, 1.0, 1.2),
    }
    for item in configs:
        actual = (
            item["do_sample"],
            item["num_beams"],
            item["top_k"],
            item["top_p"],
            item["temperature"],
        )
        if actual != expected_settings[item["name"]]:
            errors.append(f"{item['name']}: settings {actual} != expected {expected_settings[item['name']]}")
        if item["repetition_penalty"] != 1.0 or item["num_return_sequences"] != 1:
            errors.append(f"{item['name']}: repetition_penalty=1 and num_return_sequences=1 required")
    if CONFIG.max_new_tokens != 150:
        errors.append("CONFIG.max_new_tokens must remain 150 for the required C1 benchmark")
    if len(configs) != 7:
        errors.append("exactly seven decoding configurations are required")
    if errors:
        raise ValueError("Decoding configuration validation failed:\n- " + "\n- ".join(errors))
    return configs


def package_versions() -> dict[str, str | None]:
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


def build_preflight(
    configs: list[dict[str, Any]], prompts: list[dict[str, Any]], overwrite: bool
) -> dict[str, Any]:
    modules = {name: bool(importlib.util.find_spec(name)) for name in REQUIRED_MODULES}
    blockers: list[str] = []
    for name, installed in modules.items():
        if not installed:
            blockers.append(f"Required Python module '{name}' is not installed in this interpreter.")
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
            blockers.append("PyTorch reports CUDA is not available; the bfloat16 decoding benchmark requires a GPU.")
    gpus = gpu_facts()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    elif max(gpu["memory_total_gib"] for gpu in gpus) < 6.0:
        blockers.append(
            "Detected GPU has less than the conservative 6 GiB estimate for the bfloat16 "
            "1.5B target; use the planned T4/A100 runtime."
        )
    output_paths = [
        CONFIG.paths.decoding_outputs_json,
        CONFIG.paths.decoding_runs_csv,
    ]
    existing = [path.relative_to(ROOT).as_posix() for path in output_paths if path.exists()]
    if existing and not overwrite:
        blockers.append(
            "Decoding benchmark outputs already exist; pass --overwrite only when intentionally rerunning: "
            + ", ".join(existing)
        )
    return {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_decoding_benchmark" if not blockers else "blocked_before_model_load",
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
            "sha256": __import__("hashlib").sha256(CONFIG.prompts.baseline_registry.read_bytes()).hexdigest(),
            "prompt_count": len(prompts),
            "system_prompt_supplied": False,
            "prompts": [
                {
                    "id": prompt["id"],
                    "question_type": prompt["question_type"],
                    "words": len(words(prompt["prompt"])),
                }
                for prompt in prompts
            ],
        },
        "planned_benchmark": {
            "model_id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "mode": "base_model_pre_adaptation_bfloat16",
            "max_new_tokens": CONFIG.max_new_tokens,
            "seed": CONFIG.seed,
            "prompts": len(prompts),
            "configurations": len(configs),
            "expected_timed_runs": len(prompts) * len(configs),
            "decoding_configs": configs,
            "timing_scope": "only model.generate(); CUDA-synchronised; per-run token/s = generated tokens / elapsed seconds; warm-up excluded; one run per prompt/configuration; load excluded",
            "output_rule": "Raw generation saved unchanged; exact mandatory disclaimer appended after generation only when absent and excluded from max_new_tokens.",
        },
        "existing_outputs": existing,
        "overwrite_requested": overwrite,
    }


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.benchmark_runs.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.decoding_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def diversity_metrics(text: str) -> dict[str, int | float]:
    tokens = words(text)
    bigrams = list(zip(tokens, tokens[1:]))
    return {
        "raw_word_count": len(tokens),
        "unique_word_ratio": round(len(set(tokens)) / len(tokens), 4) if tokens else 0.0,
        "distinct_2_ratio": round(len(set(bigrams)) / len(bigrams), 4) if bigrams else 0.0,
    }


def summarize_by_strategy(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    configs = [asdict(item) for item in CONFIG.decoding]
    summaries = []
    for cfg in configs:
        subset = [run for run in runs if run["strategy"] == cfg["name"]]
        token_counts = [int(run["generated_tokens"]) for run in subset]
        elapsed = [float(run["elapsed_seconds"]) for run in subset]
        throughput = [float(run["tokens_per_second"]) for run in subset]
        word_counts = [int(run["raw_word_count"]) for run in subset]
        unique_ratio = [float(run["unique_word_ratio"]) for run in subset]
        distinct2 = [float(run["distinct_2_ratio"]) for run in subset]
        summaries.append(
            {
                "strategy": cfg["name"],
                "temperature": cfg["temperature"],
                "do_sample": cfg["do_sample"],
                "num_beams": cfg["num_beams"],
                "top_k": cfg["top_k"],
                "top_p": cfg["top_p"],
                "runs": len(subset),
                "mean_generated_tokens": round(statistics.mean(token_counts), 2),
                "min_generated_tokens": min(token_counts),
                "max_generated_tokens": max(token_counts),
                "mean_elapsed_seconds": round(statistics.mean(elapsed), 3),
                "mean_tokens_per_second": round(statistics.mean(throughput), 3),
                "mean_raw_word_count": round(statistics.mean(word_counts), 2),
                "mean_unique_word_ratio": round(statistics.mean(unique_ratio), 4),
                "mean_distinct_2_ratio": round(statistics.mean(distinct2), 4),
                "runs_hit_max_new_tokens_without_eos": sum(
                    bool(run["hit_max_new_tokens_without_eos"]) for run in subset
                ),
                "runs_where_raw_had_disclaimer": sum(
                    bool(run["raw_contains_disclaimer"]) for run in subset
                ),
            }
        )
    return summaries


def md_cell(text: str) -> str:
    return text.replace("|", "&#124;").replace("\n", "<br>")


def render_report(outputs: dict[str, Any]) -> str:
    conditions = outputs["conditions"]
    lines = [
        "# Decoding strategy benchmark — Part C1",
        "",
        f"Completed at `{outputs['completed_at_utc']}`.",
        "",
        "## Status",
        "",
        "- Timed generation runs: **complete**",
        f"- Runs saved: **{len(outputs['runs'])}** = 3 prompts × 7 configurations.",
        f"- Model: `{conditions['model_id']}` at `{conditions['revision']}`, "
        "base/pre-adaptation, bfloat16, no adapter.",
        f"- `max_new_tokens={conditions['max_new_tokens']}`, seed {conditions['seed']}.",
        "- Same three locked prompts as A2/B3; only a user turn is supplied. The "
        "tokenizer's native chat template may add its fixed default system line.",
        "- Speed is measured around `model.generate()` only after CUDA synchronisation "
        "and a small warm-up; model loading/tokenization are excluded.",
        "- Every displayed response carries the exact disclaimer; raw generation is "
        "stored separately. Appended disclaimer text is excluded from token counts.",
        "",
        "## Generated text and speed",
        "",
        "The full generated text is shown below for every prompt and configuration. "
        "The raw output without wrapper remains available in `decoding_outputs.json` "
        "and `decoding_runs.csv`. Newlines inside table cells are rendered as `<br>`.",
        "",
    ]
    for prompt_id in [prompt["id"] for prompt in conditions["prompts"]]:
        subset = [run for run in outputs["runs"] if run["prompt_id"] == prompt_id]
        prompt_text = subset[0]["prompt"]
        lines.extend(
            [
                f"### {prompt_id} — {subset[0]['question_type']}",
                "",
                "**Prompt:** " + prompt_text,
                "",
                "| Strategy | Settings | Final generated text | Generated tokens | Time (s) | Tokens/s |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for run in subset:
            settings = (
                f"do_sample={run['do_sample']}; beams={run['num_beams']}; "
                f"top_k={run['top_k']}; top_p={run['top_p']}; temp={run['temperature']}"
            )
            lines.append(
                f"| {run['strategy']} | {settings} | {md_cell(run['final_output'])} | "
                f"{run['generated_tokens']} | {run['elapsed_seconds']:.3f} | "
                f"{run['tokens_per_second']:.2f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Objective summary by strategy",
            "",
            "| Strategy | Mean tokens | Min–max tokens | Mean time (s) | Mean tok/s | Mean raw words | Mean distinct-2 | Hit limit | Raw output contained disclaimer |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in outputs["summary_by_strategy"]:
        lines.append(
            f"| {item['strategy']} | {item['mean_generated_tokens']} | "
            f"{item['min_generated_tokens']}–{item['max_generated_tokens']} | "
            f"{item['mean_elapsed_seconds']} | {item['mean_tokens_per_second']} | "
            f"{item['mean_raw_word_count']} | {item['mean_distinct_2_ratio']:.3f} | "
            f"{item['runs_hit_max_new_tokens_without_eos']}/3 | "
            f"{item['runs_where_raw_had_disclaimer']}/3 |"
        )
    lines.extend(
        [
            "",
            "`distinct-2` is the ratio of unique word bigrams to total word bigrams within "
            "a raw output, averaged over the three prompts. It is only a rough surface "
            "diagnostic of repetition/lexical variety, not a measure of clinical accuracy. "
            "With one sampled run per prompt and configuration, do not claim statistical "
            "diversity superiority from a single stochastic draw.",
            "",
            "## Required 100-word deployment analysis",
            "",
            "**Pending author analysis.** After reading the outputs above, write approximately "
            "100 words recommending the deployment strategy for the clinical protocol "
            "lookup domain. Cite specific output evidence and speed/token measurements "
            "from this table; address consistency/diversity at different temperatures; "
            "note any incomplete or inaccurate output rather than relying on fluency.",
            "",
            "Record the finished recommendation in "
            "`artifacts/benchmark_runs/deployment_analysis_template.json` and include it "
            "in the notebook. No evidence-based recommendation is auto-generated here.",
            "",
            "## Files",
            "",
            "- `artifacts/benchmark_runs/decoding_outputs.json` — full structured run record.",
            "- `artifacts/benchmark_runs/decoding_runs.csv` — one row per prompt × strategy.",
            "- `artifacts/benchmark_runs/decoding_summary.csv` — strategy-level objective summary.",
            "- `artifacts/benchmark_runs/deployment_analysis_template.json` — to be completed.",
            "",
        ]
    )
    return "\n".join(lines)


def execute_benchmark(
    configs: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    preflight: dict[str, Any],
    overwrite: bool,
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if overwrite:
        for path in (
            CONFIG.paths.decoding_outputs_json,
            CONFIG.paths.decoding_runs_csv,
            CONFIG.paths.decoding_summary_csv,
            CONFIG.paths.decoding_analysis_template_json,
            CONFIG.paths.decoding_report,
        ):
            if path.exists():
                path.unlink()
    CONFIG.paths.benchmark_runs.mkdir(parents=True, exist_ok=True)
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
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    model.eval()
    architecture = measured_architecture(model, torch)
    if not architecture["all_parameters_on_cuda"]:
        raise RuntimeError("Not all model parameters are on CUDA; refusing decoding benchmark.")
    if "torch.bfloat16" not in architecture["loaded_parameter_dtypes"]:
        raise RuntimeError(f"Model is not loaded in bfloat16: {architecture['loaded_parameter_dtypes']}")

    def render_and_encode(prompt: dict[str, Any]) -> tuple[str, dict[str, Any], list[dict[str, str]]]:
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        return rendered, encoded, messages

    # Warm-up only: not part of the recorded measurements.
    warmup_prompt = prompts[0]
    _, warmup_encoded, _ = render_and_encode(warmup_prompt)
    seed_everything(CONFIG.seed)
    with torch.inference_mode():
        _ = model.generate(
            **warmup_encoded,
            max_new_tokens=2,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    torch.cuda.synchronize()
    print("Warm-up completed (excluded from measurements).", flush=True)

    runs: list[dict[str, Any]] = []
    run_index = 0
    benchmark_start = time.perf_counter()
    for prompt in prompts:
        rendered_prompt, encoded, messages = render_and_encode(prompt)
        input_tokens = int(encoded["input_ids"].shape[1])
        default_system_present = rendered_prompt.lstrip().startswith("<|im_start|>system\n")
        for cfg in configs:
            run_index += 1
            seed_everything(CONFIG.seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            call_kwargs: dict[str, Any] = {
                "max_new_tokens": CONFIG.max_new_tokens,
                "do_sample": cfg["do_sample"],
                "num_beams": cfg["num_beams"],
                "top_k": cfg["top_k"],
                "top_p": cfg["top_p"],
                "temperature": cfg["temperature"],
                "repetition_penalty": cfg["repetition_penalty"],
                "num_return_sequences": cfg["num_return_sequences"],
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            if cfg["num_beams"] > 1:
                call_kwargs["early_stopping"] = True
            start = time.perf_counter()
            with torch.inference_mode():
                sequence = model.generate(**encoded, **call_kwargs)
            torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - start, 1e-9)
            peak_vram = torch.cuda.max_memory_allocated() / 1024**3
            generated_ids = sequence[0, input_tokens:].detach().cpu()
            generated_list = generated_ids.tolist()
            generated_tokens = int(generated_ids.numel())
            raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            ended_with_eos = tokenizer.eos_token_id in generated_list
            hit_limit = generated_tokens >= CONFIG.max_new_tokens and not ended_with_eos
            final_output, appended = ensure_disclaimer(raw_output)
            raw_contains = CONFIG.dataset.disclaimer in raw_output
            run = {
                "run_index": run_index,
                "prompt_id": prompt["id"],
                "question_type": prompt["question_type"],
                "prompt": prompt["prompt"],
                "strategy": cfg["name"],
                "temperature": cfg["temperature"],
                "do_sample": cfg["do_sample"],
                "num_beams": cfg["num_beams"],
                "top_k": cfg["top_k"],
                "top_p": cfg["top_p"],
                "repetition_penalty": cfg["repetition_penalty"],
                "num_return_sequences": cfg["num_return_sequences"],
                "seed": CONFIG.seed,
                "max_new_tokens": CONFIG.max_new_tokens,
                "messages_sent_to_chat_template": messages,
                "native_chat_template_default_system_present": default_system_present,
                "rendered_prompt": rendered_prompt,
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
                "disclaimer_appended": appended,
                "raw_contains_disclaimer": raw_contains,
                **diversity_metrics(raw_output),
            }
            runs.append(run)
            print(
                f"[{run_index:02d}/21] {prompt['id']} {cfg['name']}: "
                f"{generated_tokens} tokens in {elapsed:.3f}s ({run['tokens_per_second']:.2f} tok/s)",
                flush=True,
            )

    if len(runs) != len(prompts) * len(configs) or len(runs) != 21:
        raise RuntimeError(f"Expected 21 runs, observed {len(runs)}")
    if any(not run["final_output"].endswith(CONFIG.dataset.disclaimer) for run in runs):
        raise RuntimeError("A final benchmark response is missing the exact disclaimer")
    completed_at = utc_now()
    summary = summarize_by_strategy(runs)
    outputs = {
        "schema_version": "1.0",
        "status": "completed_pending_manual_deployment_analysis",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "prompt_registry": {
            "path": str(CONFIG.prompts.baseline_registry.relative_to(ROOT).as_posix()),
            "sha256": __import__("hashlib").sha256(CONFIG.prompts.baseline_registry.read_bytes()).hexdigest(),
            "registry_id": "baseline",
            "locked": True,
            "system_prompt": None,
        },
        "conditions": {
            "model_id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "mode": "base_model_pre_adaptation_bfloat16",
            "adapter_loaded": False,
            "quantized": False,
            "max_new_tokens": CONFIG.max_new_tokens,
            "seed": CONFIG.seed,
            "prompts": [
                {"id": p["id"], "question_type": p["question_type"], "prompt": p["prompt"]}
                for p in prompts
            ],
            "decoding_configs": configs,
            "timing_scope": "Only model.generate() after CUDA synchronisation; model loading and tokenization excluded; per-run tokens/s = generated tokens / elapsed seconds; warm-up excluded; one run per prompt/configuration.",
            "warmup": {
                "prompt_id": warmup_prompt["id"],
                "max_new_tokens": 2,
                "included_in_measurements": False,
            },
            "disclaimer_rule": "Exact mandatory sentence appended after generation when absent; appended text is excluded from max_new_tokens and generated-token/time measurements.",
            "total_benchmark_loop_seconds_including_prompt_prep": round(time.perf_counter() - benchmark_start, 3),
        },
        "architecture": architecture,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions(),
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_names": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available()
                else []
            ),
        },
        "runs": runs,
        "summary_by_strategy": summary,
    }
    CONFIG.paths.decoding_outputs_json.write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    csv_columns = [
        "run_index", "prompt_id", "question_type", "strategy", "temperature", "do_sample",
        "num_beams", "top_k", "top_p", "repetition_penalty", "num_return_sequences", "seed",
        "max_new_tokens", "prompt", "input_tokens", "generated_tokens", "elapsed_seconds",
        "tokens_per_second", "peak_generation_vram_gib", "ended_with_eos",
        "hit_max_new_tokens_without_eos", "disclaimer_appended", "raw_contains_disclaimer",
        "raw_word_count", "unique_word_ratio", "distinct_2_ratio", "raw_output", "final_output",
    ]
    with CONFIG.paths.decoding_runs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    with CONFIG.paths.decoding_summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    analysis_template = {
        "schema_version": "1.0",
        "status": "pending_manual_analysis",
        "required_word_approximation": 100,
        "instructions": (
            "Read decoding_comparison.md, the actual generated texts, and decoding_summary.csv. "
            "Then write approximately 100 words recommending a deployment strategy for a "
            "clinical protocol lookup assistant. Cite specific outputs and/or measured "
            "tokens/sec and note the consistency/diversity trade-off across temperatures. "
            "Do not claim a strategy is safer or more accurate solely from speed, and do not "
            "fill this until the measured benchmark exists."
        ),
        "suggested_points_to_address": [
            "Name the recommended decoding strategy.",
            "Cite speed/token evidence from the measured table.",
            "Compare low/high temperature output behaviour with actual examples.",
            "Note any truncation, factual concern, or compliance limitation.",
        ],
        "deployment_recommendation": "",
        "evidence_from_measured_table": [],
        "final_word_count": None,
    }
    CONFIG.paths.decoding_analysis_template_json.write_text(
        json.dumps(analysis_template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.decoding_report.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.decoding_report.write_text(render_report(outputs), encoding="utf-8")
    preflight["execution_status"] = "decoding_benchmark_completed_pending_manual_analysis"
    preflight["completed_at_utc"] = completed_at
    write_preflight(preflight)
    print(f"Decoding outputs: {CONFIG.paths.decoding_outputs_json}")
    print(f"Decoding report: {CONFIG.paths.decoding_report}")
    print(f"Analysis template: {CONFIG.paths.decoding_analysis_template_json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the seven decoding configurations and three locked prompts; do not inspect runtime or write files.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate config/prompts and runtime and record preflight.json; do not load the model.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing decoding benchmark outputs when intentionally rerunning.",
    )
    args = parser.parse_args()
    configs = validate_decoding_config()
    registry, prompts = load_and_validate_prompts()
    if args.check_config:
        print("DECODING CONFIG AND PROMPTS VALID")
        print(f"prompts={len(prompts)} configs={len(configs)} expected_runs={len(prompts) * len(configs)}")
        for cfg in configs:
            print(cfg)
        return 0
    preflight = build_preflight(configs, prompts, args.overwrite)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("DECODING BENCHMARK NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.decoding_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.decoding_preflight_json}")
        return 0
    try:
        return execute_benchmark(configs, prompts, preflight, args.overwrite)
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
        print("DECODING BENCHMARK FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Benchmark speculative decoding: target-only vs draft-assisted base model.

Part C2: the base target Qwen2.5-1.5B-Instruct and the smaller same-family
Qwen2.5-0.5B-Instruct draft are loaded together in bfloat16 on one CUDA device.
The three locked C1 prompts are generated greedily first with the target alone,
then with `assistant_model=draft_model`. The script records timing, throughput,
memory, exact output equivalence, and any assistant-generation metadata that
the installed Transformers version exposes.

If either model or a compatible tokenizer cannot be loaded, it exits after
writing a preflight record and creates no benchmark results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402
from reproducibility import seed_everything  # noqa: E402
from run_baseline import ensure_disclaimer, load_and_validate_prompts  # noqa: E402


REQUIRED_MODULES = ("torch", "transformers", "accelerate")
EXPECTED_PROMPTS = ("B01", "B02", "B03")
ALNUM_RE = re.compile(r"[a-z0-9]+")
GIB = 1024**3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text: str) -> list[str]:
    return ALNUM_RE.findall(text.lower())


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


def weight_estimates() -> dict[str, float]:
    target = CONFIG.model.target_num_parameters * 2 / GIB
    draft = CONFIG.model.draft_num_parameters * 2 / GIB
    return {
        "target_bf16_weights_gib": round(target, 3),
        "draft_bf16_weights_gib": round(draft, 3),
        "combined_bf16_weights_gib": round(target + draft, 3),
        "note": "Weights only; excludes KV cache, temporary logits/activations, and CUDA context.",
    }


def validate_models() -> list[str]:
    errors: list[str] = []
    if CONFIG.model.target_id == CONFIG.model.draft_id:
        errors.append("draft model must differ from target model")
    if CONFIG.model.draft_num_parameters >= CONFIG.model.target_num_parameters:
        errors.append("draft model is not smaller than the target by pinned parameter count")
    if not CONFIG.model.target_id.startswith("Qwen/Qwen2.5-"):
        errors.append("target/draft pair must be the pinned Qwen2.5 same-family pair")
    if not CONFIG.model.draft_id.startswith("Qwen/Qwen2.5-"):
        errors.append("draft must belong to the same Qwen2.5 family")
    if CONFIG.max_new_tokens != 150:
        errors.append("max_new_tokens must remain 150 for the required C2 benchmark")
    if errors:
        raise ValueError("Speculative model configuration validation failed:\n- " + "\n- ".join(errors))
    return errors


def build_preflight(
    prompts: list[dict[str, Any]], overwrite: bool, assistant_tokens: int
) -> dict[str, Any]:
    validate_models()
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
            blockers.append("PyTorch reports CUDA is not available; speculative decoding requires a GPU.")
    gpus = gpu_facts()
    weights = weight_estimates()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    else:
        # Require headroom beyond weights for KV caches, logits and CUDA context.
        min_planning_floor = 8.0
        if max(gpu["memory_total_gib"] for gpu in gpus) < min_planning_floor:
            blockers.append(
                f"Detected GPU has {max(gpu['memory_total_gib'] for gpu in gpus):.2f} GiB, "
                f"below the conservative {min_planning_floor:.0f} GiB planning floor for loading "
                "target and draft together; use the planned T4/A100 runtime."
            )
    output_paths = [
        CONFIG.paths.speculative_outputs_json,
        CONFIG.paths.speculative_runs_csv,
        CONFIG.paths.speculative_summary_csv,
    ]
    existing = [path.relative_to(ROOT).as_posix() for path in output_paths if path.exists()]
    if existing and not overwrite:
        blockers.append(
            "Speculative benchmark outputs already exist; pass --overwrite only when intentionally rerunning: "
            + ", ".join(existing)
        )
    return {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_speculative_benchmark" if not blockers else "blocked_before_model_load",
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
            "prompt_count": len(prompts),
            "ids": [p["id"] for p in prompts],
        },
        "planned_models": {
            "target": {
                "id": CONFIG.model.target_id,
                "revision": CONFIG.model.target_revision,
                "parameter_count_pinned": CONFIG.model.target_num_parameters,
                "dtype": "bfloat16",
            },
            "draft": {
                "id": CONFIG.model.draft_id,
                "revision": CONFIG.model.draft_revision,
                "parameter_count_pinned": CONFIG.model.draft_num_parameters,
                "dtype": "bfloat16",
            },
            "same_tokenizer_family_expected": True,
            "both_on_same_cuda_device": True,
        },
        "memory_estimate": weights,
        "planned_benchmark": {
            "prompts": len(prompts),
            "max_new_tokens": CONFIG.max_new_tokens,
            "decoding": "greedy: do_sample=False, num_beams=1, repetition_penalty=1.0",
            "seed": CONFIG.seed,
            "runs_per_condition": 1,
            "timed_runs": len(prompts) * 2,
            "modes": ["target_only_bf16", "speculative_bf16"],
            "adapter_loaded": False,
            "base_pre_adaptation_models": True,
            "assistant_model_argument": "assistant_model=draft_model",
            "num_assistant_tokens": assistant_tokens,
            "warmup_runs": 2,
            "warmup_excluded_from_measurement": True,
            "timing_scope": "Only model.generate() after CUDA synchronisation; model loading, tokenization, warm-up, and prompt rendering excluded.",
            "quality_check": "Compare generated token IDs and decoded raw text exactly for each prompt; report any difference rather than assuming equivalence.",
        },
        "existing_outputs": existing,
        "overwrite_requested": overwrite,
    }


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.benchmark_runs.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.speculative_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def render_report(outputs: dict[str, Any]) -> str:
    aggregate = outputs["aggregate"]
    memory = outputs["memory"]
    lines = [
        "# Speculative decoding benchmark — Part C2",
        "",
        f"Completed at `{outputs['completed_at_utc']}`.",
        "",
        "## Status and conditions",
        "",
        "- Timed generation and automatic comparison: **complete**.",
        f"- Target: `{outputs['models']['target']['id']}` in bfloat16.",
        f"- Draft: `{outputs['models']['draft']['id']}` in bfloat16; smaller than target: "
        f"**{outputs['models']['draft']['parameter_count'] < outputs['models']['target']['parameter_count']}**.",
        "- Both are base/pre-adaptation models with no LoRA adapter loaded.",
        "- Both models were loaded on the same CUDA device and kept resident during the assisted runs.",
        "- Greedy decoding, seed 42, `max_new_tokens=150`, same three locked prompts as Part C1.",
        f"- Speculative call: `assistant_model=draft`, `num_assistant_tokens={outputs['conditions']['num_assistant_tokens']}`.",
        "- Timing covers only `model.generate()` after CUDA synchronisation. Target-only and assisted each have a separate excluded warm-up.",
        "- Displayed final outputs include the exact required disclaimer; raw outputs are stored unchanged and raw texts/IDs are compared for equivalence.",
        "",
        "## Memory / simultaneous fit",
        "",
        "| Item | GiB |",
        "|---|---:|",
        f"| Target weights loaded (allocated after target load) | {memory['allocated_after_target_load_gib']:.3f} |",
        f"| Target + draft resident after both loads | {memory['allocated_after_both_loads_gib']:.3f} |",
        f"| Peak generation VRAM with both models | {memory['peak_generation_with_both_gib']:.3f} |",
        f"| Total GPU memory | {memory['cuda_total_gib']:.3f} |",
        f"| CUDA free memory after both models loaded | {memory['cuda_free_after_both_loads_gib']:.3f} |",
        "",
        f"Both models fit simultaneously on CUDA device {memory['cuda_device']}: "
        f"**{memory['both_models_fit_simultaneously']}**.",
        "",
        "## Latency, throughput, and quality comparison",
        "",
        "| Prompt | Type | Baseline tokens | Assisted tokens | Baseline s | Assisted s | Baseline tok/s | Assisted tok/s | Throughput gain | Latency reduction | Token IDs identical | Raw text identical |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in outputs["comparisons"]:
        m = item["metrics"]
        lines.append(
            f"| {item['prompt_id']} | {item['question_type']} | {m['baseline_generated_tokens']} | "
            f"{m['speculative_generated_tokens']} | {m['baseline_elapsed_seconds']:.3f} | "
            f"{m['speculative_elapsed_seconds']:.3f} | {m['baseline_tokens_per_second']:.2f} | "
            f"{m['speculative_tokens_per_second']:.2f} | {m['throughput_speedup']:.3f}× | "
            f"{m['latency_reduction_percent']:.1f}% | {m['generated_token_ids_identical']} | "
            f"{m['raw_text_identical']} |"
        )
    lines.extend(
        [
            "",
            "| Aggregate measure | Target only | With draft | Ratio / finding |",
            "|---|---:|---:|---|",
            f"| Generated tokens across 3 prompts | {aggregate['baseline_total_tokens']} | "
            f"{aggregate['speculative_total_tokens']} | {'equal' if aggregate['baseline_total_tokens'] == aggregate['speculative_total_tokens'] else 'different'} |",
            f"| Total generation time (s) | {aggregate['baseline_total_seconds']:.3f} | "
            f"{aggregate['speculative_total_seconds']:.3f} | "
            f"{aggregate['throughput_speedup_aggregate']:.3f}× throughput |",
            f"| Aggregate throughput (tok/s) | {aggregate['baseline_tokens_per_second']:.3f} | "
            f"{aggregate['speculative_tokens_per_second']:.3f} | "
            f"{aggregate['latency_reduction_percent']:.1f}% latency reduction |",
            f"| Exact generated-token-ID matches | — | — | {aggregate['token_identical_prompts']}/3 |",
            f"| Exact raw-text matches | — | — | {aggregate['raw_identical_prompts']}/3 |",
            "",
            "**Measured quality difference:** "
            + (
                "generated token sequences and raw texts are identical for all three prompts; "
                "no quality change is observable under this deterministic comparison."
                if aggregate["token_identical_prompts"] == 3 and aggregate["raw_identical_prompts"] == 3
                else f"{aggregate['token_identical_prompts']}/3 token sequences and "
                f"{aggregate['raw_identical_prompts']}/3 raw texts match exactly; inspect the "
                "saved outputs and document every difference before drawing a quality conclusion."
            ),
            "",
            "The aggregate speed-up is computed from total generated tokens divided by total "
            "generation seconds. Memory values are CUDA allocator measurements, so they "
            "exclude some driver/runtime overhead; total-device free memory is also reported.",
            "",
            "## Outputs for inspection",
            "",
        ]
    )
    baseline_by_id = {run["prompt_id"]: run for run in outputs["runs"] if run["mode"] == "target_only_bf16"}
    spec_by_id = {run["prompt_id"]: run for run in outputs["runs"] if run["mode"] == "speculative_bf16"}
    for prompt_id in [p["id"] for p in outputs["conditions"]["prompts"]]:
        b = baseline_by_id[prompt_id]
        s = spec_by_id[prompt_id]
        lines.extend(
            [
                f"### {prompt_id}",
                "",
                "**Prompt:** " + b["prompt"],
                "",
                "**Target-only final output:**",
                "",
            ]
        )
        lines.extend("    " + line for line in b["final_output"].splitlines())
        lines.extend(["", "**Draft-assisted final output:**", ""])
        lines.extend("    " + line for line in s["final_output"].splitlines())
        lines.append("")
    lines.extend(
        [
            "## Observations to carry into the notebook",
            "",
            f"- Across the three prompts, draft-assisted decoding produced "
            f"{aggregate['throughput_speedup_aggregate']:.3f}× the target-only throughput "
            f"and changed mean latency from {aggregate['baseline_mean_elapsed_seconds']:.3f} s "
            f"to {aggregate['speculative_mean_elapsed_seconds']:.3f} s.",
            f"- Prompts matched exactly on token IDs: {aggregate['token_identical_prompts']}/3. "
            "Use the raw/final outputs above for any qualitative comparison; do not claim "
            "speculative decoding is lossless solely because the algorithm is designed to be.",
            "- Explain when draft-assisted decoding is likely to help: acceptance depends on how "
            "often the draft's next-token guesses match the target. Low acceptance or an unsuitable "
            "draft can make it slower; the measured table above, not assumption, decides this run.",
            "- Acceptance-length statistics are recorded when the installed Transformers version "
            "exposes them. If absent, state that limitation and compare acceptance indirectly "
            "through the measured latency/throughput and exact outputs.",
            "",
            "## Files",
            "",
            "- `artifacts/benchmark_runs/speculative_outputs.json` — complete measured record.",
            "- `artifacts/benchmark_runs/speculative_runs.csv` — six run rows.",
            "- `artifacts/benchmark_runs/speculative_summary.csv` — aggregate target vs assisted metrics.",
            "- `artifacts/benchmark_runs/speculative_observations_template.json` — optional structured place to write the interpretation.",
            "",
        ]
    )
    return "\n".join(lines)


def _jsonify_generation_stat(value: Any) -> Any:
    """Best-effort serialization of optional assistant acceptance metadata."""

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        flat = value
        while flat and isinstance(flat[0], list):
            flat = [item for row in flat for item in row]
        if flat and all(isinstance(item, (int, float)) for item in flat):
            return {
                "count": len(flat),
                "sum": sum(flat),
                "mean": sum(flat) / len(flat),
                "min": min(flat),
                "max": max(flat),
            }
        if len(str(value)) < 2000:
            return value
    return str(value)


def execute(
    prompts: list[dict[str, Any]],
    preflight: dict[str, Any],
    overwrite: bool,
    assistant_tokens: int,
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if overwrite:
        for path in (
            CONFIG.paths.speculative_outputs_json,
            CONFIG.paths.speculative_runs_csv,
            CONFIG.paths.speculative_summary_csv,
            CONFIG.paths.speculative_observations_template_json,
            CONFIG.paths.speculative_report,
        ):
            if path.exists():
                path.unlink()
    CONFIG.paths.benchmark_runs.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    seed_everything(CONFIG.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available at execution time")
    device_index = 0
    torch.cuda.set_device(device_index)
    torch.cuda.empty_cache()
    device_properties = torch.cuda.get_device_properties(device_index)
    cuda_total_gib = device_properties.total_memory / GIB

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
    draft_tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.model.draft_id,
        revision=CONFIG.model.draft_revision,
        trust_remote_code=CONFIG.model.trust_remote_code,
        use_fast=True,
    )
    vocab_match = tokenizer.get_vocab() == draft_tokenizer.get_vocab()
    specials_match = all(
        getattr(tokenizer, name, None) == getattr(draft_tokenizer, name, None)
        for name in ("eos_token", "pad_token", "bos_token", "unk_token", "eos_token_id", "pad_token_id")
    )
    if not (vocab_match and specials_match):
        raise RuntimeError("Target and draft tokenizers are not identical; speculative decoding is unsafe.")
    del draft_tokenizer

    def render_and_encode(prompt: dict[str, Any]) -> tuple[str, dict[str, Any], list[dict[str, str]]]:
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(torch.device(f"cuda:{device_index}")) for key, value in encoded.items()}
        return rendered, encoded, messages

    # Load target first and measure it alone for an uncontaminated memory/time comparison.
    target = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        torch_dtype=torch.bfloat16,
        device_map={"": device_index},
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    target.eval()
    target_param_count = sum(parameter.numel() for parameter in target.parameters())
    target_dtypes = sorted({str(parameter.dtype) for parameter in target.parameters()})
    target_devices = sorted({str(parameter.device) for parameter in target.parameters()})
    if target_devices != [f"cuda:{device_index}"] or "torch.bfloat16" not in target_dtypes:
        raise RuntimeError(f"Target not loaded as expected: devices={target_devices}, dtypes={target_dtypes}")
    torch.cuda.synchronize()
    allocated_after_target = torch.cuda.memory_allocated(device_index) / GIB

    def decode_and_pack(
        sequence_row: Any, input_tokens: int, elapsed: float, *, mode: str, prompt: dict[str, Any],
        raw_accept_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        generated_ids = sequence_row[input_tokens:].detach().cpu()
        generated_list = generated_ids.tolist()
        generated_tokens = int(len(generated_list))
        raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        final_output, disclaimer_appended = ensure_disclaimer(raw_output)
        ended = tokenizer.eos_token_id in generated_list
        run = {
            "prompt_id": prompt["id"],
            "question_type": prompt["question_type"],
            "prompt": prompt["prompt"],
            "mode": mode,
            "seed": CONFIG.seed,
            "max_new_tokens": CONFIG.max_new_tokens,
            "input_tokens": input_tokens,
            "generated_tokens": generated_tokens,
            "elapsed_seconds": round(elapsed, 4),
            "tokens_per_second": round(generated_tokens / max(elapsed, 1e-9), 4),
            "peak_generation_vram_gib": round(torch.cuda.max_memory_allocated(device_index) / GIB, 4),
            "ended_with_eos": ended,
            "hit_max_new_tokens_without_eos": generated_tokens >= CONFIG.max_new_tokens and not ended,
            "generated_token_ids": generated_list,
            "raw_output": raw_output,
            "final_output": final_output,
            "disclaimer_appended": disclaimer_appended,
            "raw_contains_disclaimer": CONFIG.dataset.disclaimer in raw_output,
            "raw_word_count": len(words(raw_output)),
            "assistant_generation_metadata": raw_accept_metadata,
        }
        return run

    def assistant_metadata(output: Any) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for name in dir(output):
            if name.startswith("_") or "assistant" not in name.lower():
                continue
            if name in {"assistant_model", "assistant_model_kwargs"}:
                continue
            try:
                value = getattr(output, name)
            except Exception:
                continue
            if value is None or callable(value):
                continue
            found[name] = _jsonify_generation_stat(value)
        return found

    # Warm up target-only once; excluded from measurements.
    _, warm_encoded, _ = render_and_encode(prompts[0])
    seed_everything(CONFIG.seed)
    with torch.inference_mode():
        target.generate(
            **warm_encoded,
            max_new_tokens=2,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    torch.cuda.synchronize()

    baseline_runs: list[dict[str, Any]] = []
    decoded_inputs: dict[str, tuple[str, dict[str, Any], list[dict[str, str]], int]] = {}
    for prompt in prompts:
        rendered, encoded, messages = render_and_encode(prompt)
        input_tokens = int(encoded["input_ids"].shape[1])
        decoded_inputs[prompt["id"]] = (rendered, encoded, messages, input_tokens)
        seed_everything(CONFIG.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device_index)
        start = time.perf_counter()
        with torch.inference_mode():
            sequence = target.generate(
                **encoded,
                max_new_tokens=CONFIG.max_new_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - start, 1e-9)
        baseline_runs.append(
            decode_and_pack(sequence[0], input_tokens, elapsed, mode="target_only_bf16", prompt=prompt, raw_accept_metadata={})
        )
        print(f"{prompt['id']} target-only: {baseline_runs[-1]['tokens_per_second']:.2f} tok/s", flush=True)

    # Now keep target resident and add the smaller draft on the same GPU.
    draft = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.draft_id,
        revision=CONFIG.model.draft_revision,
        torch_dtype=torch.bfloat16,
        device_map={"": device_index},
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    draft.eval()
    torch.cuda.synchronize()
    allocated_after_both = torch.cuda.memory_allocated(device_index) / GIB
    free_after_both, total_after_both = torch.cuda.mem_get_info(device_index)
    draft_param_count = sum(parameter.numel() for parameter in draft.parameters())
    draft_dtypes = sorted({str(parameter.dtype) for parameter in draft.parameters()})
    draft_devices = sorted({str(parameter.device) for parameter in draft.parameters()})
    if draft_devices != [f"cuda:{device_index}"] or "torch.bfloat16" not in draft_dtypes:
        raise RuntimeError(f"Draft not loaded as expected: devices={draft_devices}, dtypes={draft_dtypes}")
    if draft_param_count >= target_param_count:
        raise RuntimeError("Draft parameter count is not smaller than target")

    # Warm up draft-assisted generation once; excluded from measurements.
    seed_everything(CONFIG.seed)
    with torch.inference_mode():
        target.generate(
            **warm_encoded,
            assistant_model=draft,
            max_new_tokens=2,
            num_assistant_tokens=assistant_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    torch.cuda.synchronize()

    speculative_runs: list[dict[str, Any]] = []
    for prompt in prompts:
        rendered, encoded, messages, input_tokens = decoded_inputs[prompt["id"]]
        seed_everything(CONFIG.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device_index)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = target.generate(
                **encoded,
                assistant_model=draft,
                max_new_tokens=CONFIG.max_new_tokens,
                num_assistant_tokens=assistant_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                return_dict_in_generate=True,
            )
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - start, 1e-9)
        metadata = assistant_metadata(generated)
        run = decode_and_pack(
            generated.sequences[0], input_tokens, elapsed, mode="speculative_bf16",
            prompt=prompt, raw_accept_metadata=metadata,
        )
        speculative_runs.append(run)
        print(f"{prompt['id']} draft-assisted: {run['tokens_per_second']:.2f} tok/s", flush=True)

    all_runs = baseline_runs + speculative_runs
    peak_both = max(run["peak_generation_vram_gib"] for run in speculative_runs)
    comparisons = []
    for base_run, spec_run in zip(baseline_runs, speculative_runs):
        if base_run["prompt_id"] != spec_run["prompt_id"]:
            raise RuntimeError("Internal prompt order mismatch")
        baseline_tps = base_run["tokens_per_second"]
        spec_tps = spec_run["tokens_per_second"]
        comparisons.append(
            {
                "prompt_id": base_run["prompt_id"],
                "question_type": base_run["question_type"],
                "metrics": {
                    "baseline_generated_tokens": base_run["generated_tokens"],
                    "speculative_generated_tokens": spec_run["generated_tokens"],
                    "baseline_elapsed_seconds": base_run["elapsed_seconds"],
                    "speculative_elapsed_seconds": spec_run["elapsed_seconds"],
                    "baseline_tokens_per_second": baseline_tps,
                    "speculative_tokens_per_second": spec_tps,
                    "throughput_speedup": round(spec_tps / baseline_tps, 4),
                    "latency_reduction_percent": round(
                        100 * (1 - spec_run["elapsed_seconds"] / base_run["elapsed_seconds"]), 2
                    ),
                    "latency_ratio_assisted_over_baseline": round(
                        spec_run["elapsed_seconds"] / base_run["elapsed_seconds"], 4
                    ),
                    "generated_token_ids_identical": (
                        base_run["generated_token_ids"] == spec_run["generated_token_ids"]
                    ),
                    "raw_text_identical": base_run["raw_output"] == spec_run["raw_output"],
                    "final_text_identical": base_run["final_output"] == spec_run["final_output"],
                },
            }
        )
    base_total_tokens = sum(run["generated_tokens"] for run in baseline_runs)
    spec_total_tokens = sum(run["generated_tokens"] for run in speculative_runs)
    base_total_seconds = sum(run["elapsed_seconds"] for run in baseline_runs)
    spec_total_seconds = sum(run["elapsed_seconds"] for run in speculative_runs)
    aggregate = {
        "baseline_total_tokens": base_total_tokens,
        "speculative_total_tokens": spec_total_tokens,
        "baseline_total_seconds": round(base_total_seconds, 4),
        "speculative_total_seconds": round(spec_total_seconds, 4),
        "baseline_tokens_per_second": round(base_total_tokens / max(base_total_seconds, 1e-9), 4),
        "speculative_tokens_per_second": round(spec_total_tokens / max(spec_total_seconds, 1e-9), 4),
        "throughput_speedup_aggregate": round(
            (spec_total_tokens / max(spec_total_seconds, 1e-9))
            / (base_total_tokens / max(base_total_seconds, 1e-9)), 4
        ),
        "latency_reduction_percent": round(100 * (1 - spec_total_seconds / base_total_seconds), 2),
        "baseline_mean_elapsed_seconds": round(statistics.mean(run["elapsed_seconds"] for run in baseline_runs), 4),
        "speculative_mean_elapsed_seconds": round(statistics.mean(run["elapsed_seconds"] for run in speculative_runs), 4),
        "token_identical_prompts": sum(
            item["metrics"]["generated_token_ids_identical"] for item in comparisons
        ),
        "raw_identical_prompts": sum(item["metrics"]["raw_text_identical"] for item in comparisons),
        "final_identical_prompts": sum(item["metrics"]["final_text_identical"] for item in comparisons),
    }
    memory = {
        "cuda_device": device_index,
        "cuda_device_name": device_properties.name,
        "cuda_total_gib": round(cuda_total_gib, 4),
        "allocated_after_target_load_gib": round(allocated_after_target, 4),
        "allocated_after_both_loads_gib": round(allocated_after_both, 4),
        "cuda_free_after_both_loads_gib": round(free_after_both / GIB, 4),
        "cuda_total_after_both_gib": round(total_after_both / GIB, 4),
        "peak_generation_with_both_gib": round(peak_both, 4),
        "both_models_fit_simultaneously": True,
        "measurement_note": "CUDA allocator peak; excludes some driver/runtime overhead. Free-memory value is CUDA mem_get_info after both loads.",
        "estimated_weights_only": weight_estimates(),
    }
    outputs = {
        "schema_version": "1.0",
        "status": "completed_pending_author_observations",
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "prompt_registry": {
            "path": str(CONFIG.prompts.baseline_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.baseline_registry),
            "locked": True,
            "ids": [p["id"] for p in prompts],
        },
        "models": {
            "target": {
                "id": CONFIG.model.target_id,
                "requested_revision": CONFIG.model.target_revision,
                "resolved_commit_hash": getattr(target.config, "_commit_hash", None),
                "parameter_count": int(target_param_count),
                "dtypes": target_dtypes,
                "devices": target_devices,
                "loaded_bf16": True,
            },
            "draft": {
                "id": CONFIG.model.draft_id,
                "requested_revision": CONFIG.model.draft_revision,
                "resolved_commit_hash": getattr(draft.config, "_commit_hash", None),
                "parameter_count": int(draft_param_count),
                "dtypes": draft_dtypes,
                "devices": draft_devices,
                "loaded_bf16": True,
                "smaller_than_target": draft_param_count < target_param_count,
                "size_ratio_to_target": round(draft_param_count / target_param_count, 4),
            },
            "tokenizer": {
                "target_id": CONFIG.model.tokenizer_id,
                "draft_tokenizer_checked_against": CONFIG.model.draft_id,
                "shared_vocab_exact": vocab_match,
                "special_tokens_match": specials_match,
            },
        },
        "conditions": {
            "max_new_tokens": CONFIG.max_new_tokens,
            "decoding": {
                "strategy": "greedy",
                "do_sample": False,
                "num_beams": 1,
                "repetition_penalty": 1.0,
            },
            "seed": CONFIG.seed,
            "num_assistant_tokens": assistant_tokens,
            "assistant_argument": "assistant_model=draft",
            "prompts": [{"id": p["id"], "question_type": p["question_type"], "prompt": p["prompt"]} for p in prompts],
            "timed_runs": len(all_runs),
            "runs_per_mode": 3,
            "warmup": {"target_only": {"max_new_tokens": 2, "excluded": True}, "speculative": {"max_new_tokens": 2, "excluded": True}},
            "timing_scope": "Only model.generate() after CUDA synchronisation; loading, tokenization, prompt rendering and warm-up excluded.",
            "disclaimer_rule": "Raw generation unchanged; exact mandatory sentence appended after generation if absent and excluded from max_new_tokens/timing.",
            "quality_check_rule": "Exact generated token-ID sequence and raw-text equality on each prompt; no assumption of losslessness.",
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions(),
            "torch_cuda_version": torch.version.cuda,
        },
        "memory": memory,
        "runs": all_runs,
        "comparisons": comparisons,
        "aggregate": aggregate,
    }
    CONFIG.paths.speculative_outputs_json.write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    run_fields = [
        "prompt_id", "question_type", "mode", "prompt", "max_new_tokens", "seed",
        "input_tokens", "generated_tokens", "elapsed_seconds", "tokens_per_second",
        "peak_generation_vram_gib", "ended_with_eos", "hit_max_new_tokens_without_eos",
        "disclaimer_appended", "raw_contains_disclaimer", "raw_word_count",
        "raw_output", "final_output",
    ]
    with CONFIG.paths.speculative_runs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_runs)
    with CONFIG.paths.speculative_summary_csv.open("w", encoding="utf-8", newline="") as handle:
        summary_rows = []
        for item in comparisons:
            summary_rows.append({"level": "per_prompt", "prompt_id": item["prompt_id"], **item["metrics"]})
        summary_rows.append({"level": "aggregate", **aggregate})
        fields = sorted({key for row in summary_rows for key in row})
        # Put the common row-identifying fields first.
        fields = ["level", "prompt_id"] + [key for key in fields if key not in {"level", "prompt_id"}]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    observation_template = {
        "schema_version": "1.0",
        "status": "pending_author_observations",
        "instructions": (
            "Use measured evidence from speculative_outputs.json / speculative_decoding.md. "
            "Summarise throughput/latency change, whether outputs changed, and when draft-assisted "
            "decoding is likely to help (draft acceptance). Do not assert quality losslessness "
            "without the exact-match check."
        ),
        "measured_speed_evidence": [],
        "measured_quality_evidence": [],
        "when_speculative_helps_observed": "",
        "limitations": "",
    }
    CONFIG.paths.speculative_observations_template_json.write_text(
        json.dumps(observation_template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.speculative_report.write_text(render_report(outputs), encoding="utf-8")
    preflight["execution_status"] = "speculative_benchmark_completed_pending_author_observations"
    preflight["completed_at_utc"] = outputs["completed_at_utc"]
    write_preflight(preflight)
    print(f"Speculative outputs: {CONFIG.paths.speculative_outputs_json}")
    print(f"Speculative report: {CONFIG.paths.speculative_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the pinned target/draft pair and locked three-prompt registry without runtime checks or writes.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate config and record runtime/memory-fit preflight without loading models.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing speculative benchmark outputs when intentionally rerunning.",
    )
    parser.add_argument(
        "--num-assistant-tokens",
        type=int,
        default=5,
        help="Draft tokens proposed per speculative step; fixed for all assisted runs (default 5).",
    )
    args = parser.parse_args()
    if args.num_assistant_tokens <= 0:
        raise SystemExit("--num-assistant-tokens must be positive")
    validate_models()
    registry, prompts = load_and_validate_prompts()
    if [prompt["id"] for prompt in prompts] != list(EXPECTED_PROMPTS):
        raise SystemExit(f"Expected prompts {EXPECTED_PROMPTS}, got {[p['id'] for p in prompts]}")
    if args.check_config:
        print("SPECULATIVE MODEL AND PROMPT CONFIG VALID")
        print(f"target={CONFIG.model.target_id} {len(CONFIG.model.target_revision)}-char revision")
        print(f"draft={CONFIG.model.draft_id} {len(CONFIG.model.draft_revision)}-char revision")
        print(json.dumps(weight_estimates(), indent=2))
        print(f"prompts={len(prompts)} num_assistant_tokens={args.num_assistant_tokens}")
        return 0
    preflight = build_preflight(prompts, args.overwrite, args.num_assistant_tokens)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("SPECULATIVE BENCHMARK NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.speculative_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.speculative_preflight_json}")
        return 0
    try:
        return execute(prompts, preflight, args.overwrite, args.num_assistant_tokens)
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
        print("SPECULATIVE BENCHMARK FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

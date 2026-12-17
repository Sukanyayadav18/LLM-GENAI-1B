#!/usr/bin/env python3
"""Part C3: NF4 quantization, production throughput, and cost per 1M tokens.

The brief's C1/C2 use the three B3 prompts, while C3 explicitly requires the
best C1 decoding strategy on "the same 10 domain prompts". To honour that
literal C3 requirement, this script uses a locked ten-prompt production registry
built from the ten held-out evaluation instructions. It times a fresh matched
bfloat16 base baseline on those ten prompts, the base loaded in 4-bit NF4, and
4-bit base plus speculative decoding. With --include-adapter-extension it also
measures 4-bit + Adapter B with and without draft assistance.

Required C1 outputs and an explicit --strategy selection are prerequisites.
Nothing is fabricated when those or the ML/GPU runtime are absent.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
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
from run_baseline import ensure_disclaimer, load_and_validate_prompts  # noqa: E402


REQUIRED_MODULES = ("torch", "transformers", "accelerate", "bitsandbytes")
OPTIONAL_MODULES = ("peft",)
ALNUM_RE = re.compile(r"[a-z0-9]+")
GIB = 1024**3
BASE_LABEL = "bf16_base_target_only"
NF4_LABEL = "nf4_base_target_only"
NF4_SPEC_LABEL = "nf4_base_plus_speculative"
NF4_ADAPTER_LABEL = "nf4_adapter_b_target_only"
NF4_ADAPTER_SPEC_LABEL = "nf4_adapter_b_plus_speculative"
REQUIRED_COST_LABELS = (BASE_LABEL, NF4_LABEL, NF4_SPEC_LABEL)
OPTIONAL_LABELS = (NF4_ADAPTER_LABEL, NF4_ADAPTER_SPEC_LABEL)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text: str) -> list[str]:
    return ALNUM_RE.findall(text.lower())


def jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if (a | b) else 0.0


def cost_per_million_inr(throughput_tokens_per_second: float, hourly_rate_inr: float) -> float:
    """Assignment's exact cost formula: (1e6 / tok/s) / 3600 * hourly rate."""

    if throughput_tokens_per_second <= 0:
        raise ValueError("Throughput must be positive")
    return (1_000_000 / throughput_tokens_per_second) / 3600 * hourly_rate_inr


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    answers: dict[str, str | None] = {}
    for name in names:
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


def load_production_prompts() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = CONFIG.prompts.production_registry
    if not path.is_file():
        raise ValueError(f"Production prompt registry is missing: {path}")
    registry = json.loads(path.read_text(encoding="utf-8"))
    prompts = registry.get("prompts", [])
    errors: list[str] = []
    if registry.get("locked") is not True or registry.get("registry_id") != "production_cost_10":
        errors.append("production registry must be locked and have registry_id='production_cost_10'")
    if len(prompts) != CONFIG.prompts.production_count or len(prompts) != 10:
        errors.append(f"expected 10 production prompts, found {len(prompts)}")
    eval_rows = [json.loads(line) for line in CONFIG.paths.eval_dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["id"]: row for row in eval_rows}
    ids = [prompt.get("id") for prompt in prompts]
    if len(set(ids)) != len(ids) or set(ids) != set(by_id):
        errors.append("production prompt IDs must be each held-out evaluation row exactly once")
    for prompt in prompts:
        source = by_id.get(prompt.get("id"))
        if source is None:
            continue
        if prompt.get("prompt") != source["instruction"]:
            errors.append(f"{prompt.get('id')}: prompt differs from held-out eval instruction")
        if prompt.get("dataset_split") != "eval":
            errors.append(f"{prompt.get('id')}: production prompt is not marked as held-out eval")
    if errors:
        raise ValueError("Production prompt validation failed:\n- " + "\n- ".join(errors))
    return registry, prompts


def decoding_config_dict(name: str) -> dict[str, Any]:
    for item in CONFIG.decoding:
        if item.name == name:
            return asdict(item)
    raise ValueError(f"Unknown decoding strategy: {name}")


def validate_c1_selection(strategy: str | None) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    info: dict[str, Any] = {
        "strategy": strategy,
        "c1_outputs_path": str(CONFIG.paths.decoding_outputs_json.relative_to(ROOT).as_posix()),
        "c1_outputs_sha256": None,
        "selection_source": "explicit --strategy argument after reviewing measured C1 results",
    }
    if strategy is None:
        errors.append(
            "No best decoding strategy selected. Review realized C1 benchmark results, then pass "
            "--strategy <name>; no default is assumed."
        )
    else:
        try:
            config = decoding_config_dict(strategy)
            info["decoding_config"] = config
            if config["num_beams"] > 1:
                errors.append(
                    f"Selected strategy {strategy!r} uses {config['num_beams']} beams; Transformers "
                    "assistant_model assisted generation is not supported with beam search. "
                    "Select a single-beam measured strategy or document another speculative method."
                )
        except ValueError as error:
            errors.append(str(error))
    path = CONFIG.paths.decoding_outputs_json
    if not path.is_file():
        errors.append(
            "Part C1 measured decoding outputs are missing. Run scripts/benchmark_decoding.py first "
            "so the production decoding strategy comes from actual measurements."
        )
        return errors, info
    try:
        outputs = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"Could not read Part C1 decoding outputs: {error}")
        return errors, info
    info["c1_outputs_sha256"] = sha256_file(path)
    if not str(outputs.get("status", "")).startswith("completed"):
        errors.append("Part C1 decoding outputs do not have a completed status.")
    if outputs.get("prompt_registry", {}).get("sha256") != sha256_file(CONFIG.prompts.baseline_registry):
        errors.append("Part C1 outputs were generated with a different locked baseline prompt registry.")
    runs = outputs.get("runs", [])
    if len(runs) != 21 or outputs.get("conditions", {}).get("max_new_tokens") != CONFIG.max_new_tokens:
        errors.append("Part C1 outputs must contain 21 measured runs at max_new_tokens=150.")
    if strategy is not None:
        chosen = [run for run in runs if run.get("strategy") == strategy]
        if len(chosen) != 3 or [run.get("prompt_id") for run in chosen] != ["B01", "B02", "B03"]:
            errors.append(
                f"Part C1 has no complete three-prompt measurement for selected strategy {strategy!r}."
            )
        info["c1_measured_runs_for_strategy"] = len(chosen)
    info["c1_strategies_available"] = sorted({run.get("strategy") for run in runs if run.get("strategy")})
    return errors, info


def validate_adapter_extension() -> list[str]:
    errors: list[str] = []
    config_path = CONFIG.paths.adapter / "adapter_config.json"
    if not config_path.is_file():
        errors.append("Adapter extension requested, but artifacts/adapter_b/adapter_config.json is missing.")
    else:
        try:
            adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
            if adapter_config.get("r") != CONFIG.adapter.r or adapter_config.get("lora_alpha") != CONFIG.adapter.lora_alpha:
                errors.append("Saved adapter hyperparameters do not match Adapter B.")
            targets = adapter_config.get("target_modules", [])
            if isinstance(targets, str):
                targets = [targets]
            if set(targets) != set(CONFIG.adapter.target_modules):
                errors.append("Saved adapter target modules do not match Adapter B.")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Could not read adapter configuration: {error}")
    if not any((CONFIG.paths.adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        errors.append("Adapter extension requested, but saved adapter weights are missing.")
    if not CONFIG.paths.training_summary_json.is_file():
        errors.append("Adapter extension requested, but the completed training summary is missing.")
    else:
        try:
            summary = json.loads(CONFIG.paths.training_summary_json.read_text(encoding="utf-8"))
            if summary.get("status") != "completed" or summary.get("adapter", {}).get("name") != "B":
                errors.append("Training summary is not a completed Adapter B training run.")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Could not read training summary: {error}")
    if not CONFIG.paths.adapter_outputs_json.is_file():
        errors.append("Adapter extension requested, but completed Part B3 adapter outputs are missing.")
    else:
        try:
            b3 = json.loads(CONFIG.paths.adapter_outputs_json.read_text(encoding="utf-8"))
            if b3.get("status") != "completed":
                errors.append("Part B3 adapter outputs do not have status='completed'.")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Could not read Part B3 adapter outputs: {error}")
    return errors


def build_preflight(
    registry: dict[str, Any],
    prompts: list[dict[str, Any]],
    strategy: str | None,
    include_adapter: bool,
    overwrite: bool,
    assistant_tokens: int,
) -> dict[str, Any]:
    required_modules = REQUIRED_MODULES + (OPTIONAL_MODULES if include_adapter else ())
    modules = {name: bool(importlib.util.find_spec(name)) for name in required_modules}
    blockers: list[str] = []
    for name, installed in modules.items():
        if not installed:
            blockers.append(f"Required Python module '{name}' is not installed in this interpreter.")
    c1_errors, selection = validate_c1_selection(strategy)
    blockers.extend(c1_errors)
    if include_adapter:
        blockers.extend(validate_adapter_extension())
    if CONFIG.max_new_tokens != 150:
        blockers.append("max_new_tokens must remain 150 for the required C3 benchmark.")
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
            blockers.append("PyTorch reports CUDA is not available; the quantization benchmark requires a GPU.")
    gpus = gpu_facts()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    elif max(gpu["memory_total_gib"] for gpu in gpus) < 8.0:
        blockers.append(
            "Detected GPU has less than the conservative 8 GiB planning floor for the full "
            "bfloat16 / NF4 / NF4+speculative comparison; use the planned T4/A100 runtime."
        )
    output_paths = [
        CONFIG.paths.production_outputs_json,
        CONFIG.paths.production_runs_csv,
        CONFIG.paths.production_summary_csv,
    ]
    existing = [path.relative_to(ROOT).as_posix() for path in output_paths if path.exists()]
    if existing and not overwrite:
        blockers.append(
            "Production benchmark outputs already exist; pass --overwrite only when intentionally rerunning: "
            + ", ".join(existing)
        )
    profile = CONFIG.execution_profile
    return {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_quantization_cost_benchmark" if not blockers else "blocked_before_model_load",
        "blockers": blockers,
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "modules_available": modules,
            "package_versions": package_versions(required_modules),
            "torch_runtime": torch_runtime,
            "nvidia_smi_gpus": gpus,
        },
        "production_prompt_registry": {
            "path": str(CONFIG.prompts.production_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.production_registry),
            "registry_id": registry["registry_id"],
            "locked": registry["locked"],
            "prompt_count": len(prompts),
            "ids": [prompt["id"] for prompt in prompts],
            "source_note": registry["source"]["selection"],
            "reason": "C3 explicitly requires 'the same 10 domain prompts', while C1/C2 use the three B3 prompts. All C3 configurations use these fixed ten held-out instructions.",
        },
        "decoding_strategy_selection": selection,
        "planned_configurations": {
            "required": list(REQUIRED_COST_LABELS),
            "optional_adapter_extension_included": include_adapter,
            "optional": list(OPTIONAL_LABELS) if include_adapter else [],
        },
        "planned_measurement": {
            "prompt_count": len(prompts),
            "max_new_tokens": CONFIG.max_new_tokens,
            "seed": CONFIG.seed,
            "selected_decoding_config": selection.get("decoding_config"),
            "num_assistant_tokens": assistant_tokens,
            "quantization": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
                "torch_dtype": "bfloat16",
            },
            "baseline_measured_fresh_on_same_10_prompts": True,
            "timing_scope": "Only model.generate() after CUDA synchronisation; loading, tokenization and warm-ups excluded.",
            "cost_formula": "cost_per_1M_tokens = (1_000_000 / throughput_tok_per_s) / 3600 * hourly_rate",
            "primary_profile": asdict(profile),
            "note": "Every configuration uses the same 10 locked prompts and selected decoding strategy. A fresh matched bfloat16 baseline is measured for fair cost comparison; it is not the three-prompt Part A baseline artifact.",
        },
        "existing_outputs": existing,
        "overwrite_requested": overwrite,
    }


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.benchmark_runs.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.quantization_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def generation_kwargs(cfg: dict[str, Any], draft: Any | None, assistant_tokens: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": CONFIG.max_new_tokens,
        "do_sample": cfg["do_sample"],
        "num_beams": cfg["num_beams"],
        "top_k": cfg["top_k"],
        "top_p": cfg["top_p"],
        "temperature": cfg["temperature"],
        "repetition_penalty": cfg["repetition_penalty"],
        "num_return_sequences": cfg["num_return_sequences"],
        "pad_token_id": cfg["_pad_id"],
        "eos_token_id": cfg["_eos_id"],
        "use_cache": True,
    }
    if cfg["num_beams"] > 1:
        kwargs["early_stopping"] = True
    if draft is not None:
        kwargs["assistant_model"] = draft
        kwargs["num_assistant_tokens"] = assistant_tokens
        kwargs["return_dict_in_generate"] = True
    return kwargs


def _jsonify_generation_stat(value: Any) -> Any:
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
            return {"count": len(flat), "sum": sum(flat), "mean": sum(flat) / len(flat), "min": min(flat), "max": max(flat)}
    return str(value)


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


def quality_comparison(
    reference_label: str, candidate_label: str, runs: list[dict[str, Any]], description: str
) -> dict[str, Any]:
    ref = {run["prompt_id"]: run for run in runs if run["configuration"] == reference_label}
    cand = {run["prompt_id"]: run for run in runs if run["configuration"] == candidate_label}
    ids = sorted(ref)
    per_prompt = []
    for prompt_id in ids:
        r, c = ref[prompt_id], cand[prompt_id]
        per_prompt.append(
            {
                "prompt_id": prompt_id,
                "generated_token_ids_identical": r["generated_token_ids"] == c["generated_token_ids"],
                "raw_text_identical": r["raw_output"] == c["raw_output"],
                "raw_word_jaccard": round(jaccard(words(r["raw_output"]), words(c["raw_output"])), 4),
            }
        )
    return {
        "name": f"{candidate_label}_vs_{reference_label}",
        "reference_configuration": reference_label,
        "candidate_configuration": candidate_label,
        "description": description,
        "token_ids_identical_prompts": sum(item["generated_token_ids_identical"] for item in per_prompt),
        "raw_text_identical_prompts": sum(item["raw_text_identical"] for item in per_prompt),
        "mean_raw_word_jaccard": round(statistics.mean(item["raw_word_jaccard"] for item in per_prompt), 4),
        "prompts_compared": len(per_prompt),
        "interpretation": "Surface equivalence only. Different wording is not automatically worse or better; clinical correctness requires manual review.",
        "per_prompt": per_prompt,
    }


def render_report(outputs: dict[str, Any]) -> str:
    summaries = {row["configuration"]: row for row in outputs["summary"]}
    lines = [
        "# 4-bit NF4 quantization and production cost — Part C3",
        "",
        f"Completed at `{outputs['completed_at_utc']}`.",
        "",
        "## Scope and fairness note",
        "",
        "- C1/C2 use the three locked B3 prompts. C3 explicitly says to benchmark on **the same 10 domain prompts** using the best C1 decoding strategy.",
        "- To honour that C3 wording, all C3 rows use the locked `production_cost_10` registry: all ten held-out evaluation instructions, which were not used for training and cover all seven source documents.",
        "- The bfloat16 baseline row is measured fresh on these same ten prompts with the selected strategy. It is a matched production-cost baseline, not the separate three-prompt Part A artifact.",
        f"- Selected decoding strategy: **{outputs['conditions']['strategy']}**, explicitly chosen after C1 measurement.",
        "- No model quality is inferred from speed, memory, or word overlap. Manual review is required for any quality trade-off claim.",
        "",
        "## Conditions",
        "",
        f"- Target: `{outputs['models']['target_id']}` at revision `{outputs['models']['target_revision']}`.",
        "- Base bfloat16 configuration has no adapter. NF4 loads the same target with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=\"nf4\", bnb_4bit_compute_dtype=torch.bfloat16)`.",
        f"- Speculative configurations use the pinned smaller `{outputs['models']['draft_id']}` in bfloat16 with `num_assistant_tokens={outputs['conditions']['num_assistant_tokens']}`.",
        f"- Greedy/sampling settings come from the selected C1 strategy; `max_new_tokens={outputs['conditions']['max_new_tokens']}`, seed {outputs['conditions']['seed']}, 10 prompts per configuration.",
        "- Only `model.generate()` after CUDA synchronisation is timed. Warm-ups are excluded. Raw generated text is unchanged; the required disclaimer is appended when absent and excluded from token/time counts.",
        "",
        "## Required production cost table",
        "",
        "| Configuration | Peak VRAM (GB) | Throughput (tok/s) | Cost / 1M tokens on T4 (₹) | Cost / 1M tokens on A100 (₹) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in REQUIRED_COST_LABELS:
        row = summaries[label]
        lines.append(
            f"| {label} | {row['peak_vram_gb_max']:.3f} | {row['throughput_tokens_per_second']:.3f} | "
            f"{row['cost_per_1m_tokens_inr_t4']:.4f} | {row['cost_per_1m_tokens_inr_a100']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Cost formula applied to the aggregate measured throughput:",
            "",
            "`Cost / 1M tokens = (1,000,000 ÷ throughput_tok_per_sec) ÷ 3600 × hourly_rate`",
            "",
            f"Hourly rates: T4 ₹{CONFIG.execution_profile.hourly_rate_inr:.2f}/hr; A100 ₹{CONFIG.execution_profile.alternative_hourly_rate_inr:.2f}/hr. Peak VRAM is the maximum CUDA allocated peak across the ten generation runs for that configuration; throughput is total generated tokens divided by total generation seconds.",
            "",
            "### Measured changes versus bfloat16",
            "",
            "| Configuration | Peak VRAM change | Throughput change | T4 cost change |",
            "|---|---:|---:|---:|",
        ]
    )
    for label in REQUIRED_COST_LABELS[1:]:
        row = summaries[label]
        lines.append(
            f"| {label} | {row['peak_vram_change_percent_vs_bf16']:+.2f}% | "
            f"{row['throughput_change_percent_vs_bf16']:+.2f}% | {row['cost_t4_change_percent_vs_bf16']:+.2f}% |"
        )
    if outputs["conditions"]["include_adapter_extension"]:
        lines.extend(
            [
                "",
                "## Optional extension — Adapter B on 4-bit",
                "",
                "| Configuration | Peak VRAM (GB) | Throughput (tok/s) | Cost / 1M tokens on T4 (₹) | Cost / 1M tokens on A100 (₹) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label in OPTIONAL_LABELS:
            row = summaries[label]
            lines.append(
                f"| {label} | {row['peak_vram_gb_max']:.3f} | {row['throughput_tokens_per_second']:.3f} | "
                f"{row['cost_per_1m_tokens_inr_t4']:.4f} | {row['cost_per_1m_tokens_inr_a100']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Objective quality/surface evidence",
            "",
            "| Comparison | Description | Token-ID identical | Raw text identical | Mean raw word Jaccard |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for item in outputs["quality_comparisons"]:
        lines.append(
            f"| {item['candidate_configuration']} vs {item['reference_configuration']} | {item['description']} | "
            f"{item['token_ids_identical_prompts']}/{item['prompts_compared']} | "
            f"{item['raw_text_identical_prompts']}/{item['prompts_compared']} | {item['mean_raw_word_jaccard']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Exact matches indicate unchanged generated tokens/text on those prompts, not proof of clinical accuracy. Quantization may change wording; adapter outputs are expected to change relative to the base. Any quality trade-off must be judged by reading the saved responses against their source evidence, not from these surface metrics alone.",
            "",
            "## Required deployment recommendation (2–3 sentences)",
            "",
            "**Pending manual authoring.** Read the measured cost/VRAM/throughput table and the actual responses, then write 2–3 sentences recommending the deployment configuration for this clinical protocol lookup domain. Cite measured cost and any observed quality trade-off. Record it in `artifacts/benchmark_runs/production_quality_review_template.json` and carry it into the notebook.",
            "",
            "## Artifacts",
            "",
            "- `artifacts/benchmark_runs/production_outputs.json` — complete measured runs, costs, and equivalence evidence.",
            "- `artifacts/benchmark_runs/production_runs.csv` — one row per prompt × configuration.",
            "- `artifacts/benchmark_runs/production_summary.csv` — required and optional configuration cost summaries.",
            "- `artifacts/benchmark_runs/production_quality_review_template.json` — raw responses plus blank manual quality fields and recommendation.",
            "",
        ]
    )
    return "\n".join(lines)


def execute(
    registry: dict[str, Any],
    prompts: list[dict[str, Any]],
    preflight: dict[str, Any],
    strategy: str,
    include_adapter: bool,
    overwrite: bool,
    assistant_tokens: int,
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    selected_cfg_dict = decoding_config_dict(strategy)
    if selected_cfg_dict["num_beams"] > 1:
        raise RuntimeError("Assisted generation does not support the selected multi-beam strategy.")
    if overwrite:
        for path in (
            CONFIG.paths.production_outputs_json,
            CONFIG.paths.production_runs_csv,
            CONFIG.paths.production_summary_csv,
            CONFIG.paths.production_quality_template_json,
            CONFIG.paths.quantization_report,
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
    initial_free, total_memory = torch.cuda.mem_get_info(device_index)
    total_gib = total_memory / GIB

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
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab() or tokenizer.eos_token_id != draft_tokenizer.eos_token_id:
        raise RuntimeError("Target/draft tokenizers do not have identical vocabularies/special tokens")
    del draft_tokenizer

    cfg = dict(selected_cfg_dict)
    cfg["_pad_id"] = int(tokenizer.pad_token_id)
    cfg["_eos_id"] = int(tokenizer.eos_token_id)
    encoded_inputs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(torch.device(f"cuda:{device_index}")) for key, value in encoded.items()}
        encoded_inputs.append((prompt, encoded, int(encoded["input_ids"].shape[1])))

    def release() -> None:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def load_draft() -> Any:
        draft_obj = AutoModelForCausalLM.from_pretrained(
            CONFIG.model.draft_id,
            revision=CONFIG.model.draft_revision,
            torch_dtype=torch.bfloat16,
            device_map={"": device_index},
            low_cpu_mem_usage=True,
            trust_remote_code=CONFIG.model.trust_remote_code,
        )
        draft_obj.eval()
        return draft_obj

    def run_configuration(label: str, model: Any, draft: Any | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        # Warm-up is excluded from measurement.
        warm_prompt, warm_encoded, _ = encoded_inputs[0]
        seed_everything(CONFIG.seed)
        warm_kwargs: dict[str, Any] = {
            "max_new_tokens": 2,
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if draft is not None:
            warm_kwargs.update(
                assistant_model=draft,
                num_assistant_tokens=assistant_tokens,
                return_dict_in_generate=True,
            )
        with torch.inference_mode():
            model.generate(**warm_encoded, **warm_kwargs)
        torch.cuda.synchronize()
        produced: list[dict[str, Any]] = []
        for prompt, encoded, input_tokens in encoded_inputs:
            seed_everything(CONFIG.seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device_index)
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**encoded, **generation_kwargs(cfg, draft, assistant_tokens))
            torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - start, 1e-9)
            if draft is not None:
                sequence = generated.sequences[0]
                metadata = assistant_metadata(generated)
            else:
                sequence = generated[0]
                metadata = {}
            generated_ids = sequence[input_tokens:].detach().cpu()
            ids = generated_ids.tolist()
            generated_tokens = len(ids)
            raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            final, appended = ensure_disclaimer(raw)
            ended = tokenizer.eos_token_id in ids
            run = {
                "configuration": label,
                "prompt_id": prompt["id"],
                "question_type": prompt["question_type"],
                "prompt": prompt["prompt"],
                "strategy": strategy,
                "seed": CONFIG.seed,
                "max_new_tokens": CONFIG.max_new_tokens,
                "input_tokens": input_tokens,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": round(elapsed, 4),
                "tokens_per_second": round(generated_tokens / elapsed, 4),
                "peak_generation_vram_gib": round(torch.cuda.max_memory_allocated(device_index) / GIB, 4),
                "ended_with_eos": ended,
                "hit_max_new_tokens_without_eos": generated_tokens >= CONFIG.max_new_tokens and not ended,
                "generated_token_ids": ids,
                "raw_output": raw,
                "final_output": final,
                "disclaimer_appended": appended,
                "assistant_generation_metadata": metadata,
            }
            produced.append(run)
            print(f"{label} {prompt['id']}: {run['tokens_per_second']:.2f} tok/s", flush=True)
        return produced, {"peak_generation_vram_gib": max(run["peak_generation_vram_gib"] for run in produced)}

    all_runs: list[dict[str, Any]] = []
    memory_lifecycle: dict[str, Any] = {
        "cuda_device": device_index,
        "cuda_total_gib": round(total_gib, 4),
        "initial_free_gib": round(initial_free / GIB, 4),
    }

    # 1) Fresh matched bfloat16 base, target only.
    bf16_model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        torch_dtype=torch.bfloat16,
        device_map={"": device_index},
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    bf16_model.eval()
    memory_lifecycle["allocated_after_bf16_load_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)
    runs, _ = run_configuration(BASE_LABEL, bf16_model, None)
    all_runs.extend(runs)
    del bf16_model
    release()
    memory_lifecycle["allocated_after_bf16_unload_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)

    # 2) Exact NF4 configuration on the same base target.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    nf4_model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": device_index},
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    nf4_model.eval()
    memory_lifecycle["allocated_after_nf4_load_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)
    runs, _ = run_configuration(NF4_LABEL, nf4_model, None)
    all_runs.extend(runs)

    # 3) Keep 4-bit base resident and add draft bfloat16 for speculative decoding.
    draft_model = load_draft()
    memory_lifecycle["allocated_after_nf4_plus_draft_load_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)
    free_after, _ = torch.cuda.mem_get_info(device_index)
    memory_lifecycle["cuda_free_after_nf4_plus_draft_load_gib"] = round(free_after / GIB, 4)
    runs, _ = run_configuration(NF4_SPEC_LABEL, nf4_model, draft_model)
    all_runs.extend(runs)
    memory_lifecycle["nf4_base_and_draft_both_fit_simultaneously"] = True

    if include_adapter:
        from peft import PeftModel

        del draft_model
        release()
        memory_lifecycle["allocated_after_draft_unload_for_adapter_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)
        adapter_model = PeftModel.from_pretrained(nf4_model, str(CONFIG.paths.adapter), is_trainable=False)
        adapter_model.eval()
        nf4_model = None
        runs, _ = run_configuration(NF4_ADAPTER_LABEL, adapter_model, None)
        all_runs.extend(runs)
        draft_for_adapter = load_draft()
        memory_lifecycle["allocated_after_nf4_adapter_plus_draft_load_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)
        free_after, _ = torch.cuda.mem_get_info(device_index)
        memory_lifecycle["cuda_free_after_nf4_adapter_plus_draft_load_gib"] = round(free_after / GIB, 4)
        runs, _ = run_configuration(NF4_ADAPTER_SPEC_LABEL, adapter_model, draft_for_adapter)
        all_runs.extend(runs)
        memory_lifecycle["nf4_adapter_and_draft_both_fit_simultaneously"] = True
        del draft_for_adapter, adapter_model
    else:
        del draft_model, nf4_model
    release()
    memory_lifecycle["allocated_after_all_models_released_gib"] = round(torch.cuda.memory_allocated(device_index) / GIB, 4)

    expected_runs = len(prompts) * (len(REQUIRED_COST_LABELS) + (len(OPTIONAL_LABELS) if include_adapter else 0))
    if len(all_runs) != expected_runs:
        raise RuntimeError(f"Expected {expected_runs} timed runs, observed {len(all_runs)}")

    quality_pairs = [
        (BASE_LABEL, NF4_LABEL, "effect of NF4 quantization versus matched bfloat16 base"),
        (NF4_LABEL, NF4_SPEC_LABEL, "effect of draft assistance on the NF4 base target"),
        (BASE_LABEL, NF4_SPEC_LABEL, "overall difference of NF4 plus speculative versus bfloat16 base"),
    ]
    if include_adapter:
        quality_pairs.extend(
            [
                (NF4_LABEL, NF4_ADAPTER_LABEL, "effect of loading Adapter B on the NF4 base"),
                (NF4_ADAPTER_LABEL, NF4_ADAPTER_SPEC_LABEL, "effect of draft assistance on NF4 plus Adapter B"),
                (NF4_SPEC_LABEL, NF4_ADAPTER_SPEC_LABEL, "difference between base and Adapter B when both use NF4 plus speculation"),
            ]
        )
    quality = [
        quality_comparison(ref, cand, all_runs, description)
        for ref, cand, description in quality_pairs
    ]

    profile = CONFIG.execution_profile
    labels = list(REQUIRED_COST_LABELS) + (list(OPTIONAL_LABELS) if include_adapter else [])
    summary: list[dict[str, Any]] = []
    for label in labels:
        subset = [run for run in all_runs if run["configuration"] == label]
        total_tokens = sum(run["generated_tokens"] for run in subset)
        total_seconds = sum(run["elapsed_seconds"] for run in subset)
        throughput = total_tokens / max(total_seconds, 1e-9)
        peak_max = max(run["peak_generation_vram_gib"] for run in subset)
        peak_mean = statistics.mean(run["peak_generation_vram_gib"] for run in subset)
        cost_t4 = cost_per_million_inr(throughput, profile.hourly_rate_inr)
        cost_a100 = cost_per_million_inr(throughput, profile.alternative_hourly_rate_inr)
        summary.append(
            {
                "configuration": label,
                "runs": len(subset),
                "total_generated_tokens": total_tokens,
                "total_generation_seconds": round(total_seconds, 4),
                "throughput_tokens_per_second": round(throughput, 4),
                "mean_per_prompt_tokens_per_second": round(statistics.mean(run["tokens_per_second"] for run in subset), 4),
                "peak_vram_gb_max": round(peak_max, 4),
                "peak_vram_gb_mean": round(peak_mean, 4),
                "cost_per_1m_tokens_inr_t4": round(cost_t4, 4),
                "cost_per_1m_tokens_inr_a100": round(cost_a100, 4),
                "all_outputs_have_exact_disclaimer": all(run["final_output"].endswith(CONFIG.dataset.disclaimer) for run in subset),
            }
        )
    by_label = {row["configuration"]: row for row in summary}
    baseline_row = by_label[BASE_LABEL]
    for row in summary:
        if row["configuration"] == BASE_LABEL:
            row["peak_vram_change_percent_vs_bf16"] = 0.0
            row["throughput_change_percent_vs_bf16"] = 0.0
            row["cost_t4_change_percent_vs_bf16"] = 0.0
        else:
            row["peak_vram_change_percent_vs_bf16"] = round(
                100 * (row["peak_vram_gb_max"] / baseline_row["peak_vram_gb_max"] - 1), 2
            )
            row["throughput_change_percent_vs_bf16"] = round(
                100 * (row["throughput_tokens_per_second"] / baseline_row["throughput_tokens_per_second"] - 1), 2
            )
            row["cost_t4_change_percent_vs_bf16"] = round(
                100 * (row["cost_per_1m_tokens_inr_t4"] / baseline_row["cost_per_1m_tokens_inr_t4"] - 1), 2
            )

    completed_at = utc_now()
    outputs = {
        "schema_version": "1.0",
        "status": "completed_pending_manual_quality_review_and_recommendation",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "prompt_registry": {
            "path": str(CONFIG.prompts.production_registry.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(CONFIG.prompts.production_registry),
            "registry_id": registry["registry_id"],
            "locked": registry["locked"],
            "count": len(prompts),
            "ids": [prompt["id"] for prompt in prompts],
        },
        "strategy_selection": preflight["decoding_strategy_selection"],
        "models": {
            "target_id": CONFIG.model.target_id,
            "target_revision": CONFIG.model.target_revision,
            "draft_id": CONFIG.model.draft_id,
            "draft_revision": CONFIG.model.draft_revision,
        },
        "conditions": {
            "strategy": strategy,
            "selected_decoding_config": selected_cfg_dict,
            "include_adapter_extension": include_adapter,
            "max_new_tokens": CONFIG.max_new_tokens,
            "seed": CONFIG.seed,
            "num_assistant_tokens": assistant_tokens,
            "prompt_count": len(prompts),
            "timing_scope": "Only model.generate() after CUDA synchronisation; model loading, tokenization, warm-ups excluded.",
            "quantization": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "torch.bfloat16",
                "torch_dtype": "torch.bfloat16",
            },
            "cost_formula": "cost_per_1m_tokens_inr = (1_000_000 / throughput_tokens_per_second) / 3600 * hourly_rate_inr",
            "hourly_rate_inr_t4": profile.hourly_rate_inr,
            "hourly_rate_inr_a100": profile.alternative_hourly_rate_inr,
            "prompt_scope_note": "C3's literal 'same 10 domain prompts' requirement is met by all ten held-out evaluation instructions; C1/C2 retain the brief's three B3 prompts.",
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions(REQUIRED_MODULES + (OPTIONAL_MODULES if include_adapter else ())),
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(device_index),
        },
        "memory_lifecycle": memory_lifecycle,
        "runs": all_runs,
        "summary": summary,
        "quality_comparisons": quality,
    }
    CONFIG.paths.production_outputs_json.write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    run_fields = [
        "configuration", "prompt_id", "question_type", "prompt", "strategy", "max_new_tokens", "seed",
        "input_tokens", "generated_tokens", "elapsed_seconds", "tokens_per_second", "peak_generation_vram_gib",
        "ended_with_eos", "hit_max_new_tokens_without_eos", "disclaimer_appended", "raw_output", "final_output",
    ]
    with CONFIG.paths.production_runs_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_runs)
    with CONFIG.paths.production_summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    review_rows = []
    run_lookup = {(run["prompt_id"], run["configuration"]): run for run in all_runs}
    for prompt in prompts:
        row: dict[str, Any] = {"prompt_id": prompt["id"], "prompt": prompt["prompt"], "responses": {}}
        for label in labels:
            run = run_lookup[(prompt["id"], label)]
            row["responses"][label] = {
                "raw_output": run["raw_output"],
                "final_output": run["final_output"],
                "correctness_0_3": None,
                "terminology_0_3": None,
                "completeness_0_3": None,
                "hallucinations": "",
                "quality_notes": "",
            }
        review_rows.append(row)
    review_template = {
        "schema_version": "1.0",
        "status": "pending_manual_quality_review",
        "instructions": (
            "Compare actual responses for each prompt against the cited cleaned source pages. "
            "Score correctness, terminology, completeness (0-3) and list hallucinations for "
            "each configuration. Then write the required 2-3 sentence deployment recommendation "
            "citing measured cost/VRAM/throughput and any observed quality trade-off."
        ),
        "scales": {
            "correctness_0_3": "0 incorrect; 1 major errors; 2 mostly correct with minor error; 3 accurate",
            "terminology_0_3": "0 inaccurate; 1 many errors; 2 mostly precise; 3 precise/appropriate",
            "completeness_0_3": "0 misses answer; 1 many missing; 2 most covered; 3 all important points covered",
        },
        "review_rows": review_rows,
        "deployment_recommendation_2_to_3_sentences": "",
        "measured_cost_and_quality_evidence": [],
        "deployment_configuration": None,
        "reviewer": "",
        "reviewed_at_utc": "",
    }
    CONFIG.paths.production_quality_template_json.write_text(
        json.dumps(review_template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.quantization_report.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.quantization_report.write_text(render_report(outputs), encoding="utf-8")
    preflight["execution_status"] = "quantization_cost_benchmark_completed_pending_manual_review"
    preflight["completed_at_utc"] = completed_at
    write_preflight(preflight)
    print(f"Production outputs: {CONFIG.paths.production_outputs_json}")
    print(f"Production report: {CONFIG.paths.quantization_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=None, help="Best C1 decoding strategy name explicitly selected from measured C1 results.")
    parser.add_argument("--include-adapter-extension", action="store_true", help="Also measure NF4 + Adapter B with/without draft assistance (optional, no marks).")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing production benchmark outputs when intentionally rerunning.")
    parser.add_argument("--num-assistant-tokens", type=int, default=5, help="Draft tokens proposed per assisted step; same for all speculative configurations (default 5).")
    parser.add_argument("--check-config", action="store_true", help="Validate production prompt registry and available decoding strategy names; no runtime check or writes.")
    parser.add_argument("--preflight-only", action="store_true", help="Record prerequisites/runtime/memory preflight without loading models.")
    args = parser.parse_args()
    if args.num_assistant_tokens <= 0:
        raise SystemExit("--num-assistant-tokens must be positive")
    registry, prompts = load_production_prompts()
    if args.check_config:
        print("PRODUCTION PROMPT REGISTRY AND CONFIG VALID")
        print(f"prompts={len(prompts)} ids={[p['id'] for p in prompts]}")
        print(f"decoding_strategies={[cfg.name for cfg in CONFIG.decoding]}")
        print("required_configurations=" + ", ".join(REQUIRED_COST_LABELS))
        print("optional_configurations=" + ", ".join(OPTIONAL_LABELS))
        print("strategy must be explicitly selected after measured C1 results")
        return 0
    preflight = build_preflight(registry, prompts, args.strategy, args.include_adapter_extension, args.overwrite, args.num_assistant_tokens)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("QUANTIZATION/COST BENCHMARK NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.quantization_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.quantization_preflight_json}")
        return 0
    try:
        return execute(registry, prompts, preflight, args.strategy, args.include_adapter_extension, args.overwrite, args.num_assistant_tokens)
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
        print("QUANTIZATION/COST BENCHMARK FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

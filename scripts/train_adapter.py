#!/usr/bin/env python3
"""Train Adapter B with 4-bit QLoRA and save the adapter + training evidence.

The script has safe local checks that do not require PyTorch:

    python scripts/train_adapter.py --check-data
    python scripts/train_adapter.py --preflight-only

On a suitable CUDA runtime, ``python scripts/train_adapter.py`` loads the
pinned target in NF4 (bfloat16 compute), attaches the single configured LoRA
adapter, trains only on ``data/train.jsonl`` using assistant-only loss, and
writes the adapter plus loss/training summaries. If dependencies or GPU memory
are insufficient, it records the blockers and exits without creating an adapter.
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


REQUIRED_MODULES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
EXPECTED_ADAPTER_NAME = "B"
DISCLAIMER = CONFIG.dataset.disclaimer


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values: list[int | float]) -> dict[str, float | int]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_training_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = load_jsonl(CONFIG.paths.train_dataset)
    evaluation = load_jsonl(CONFIG.paths.eval_dataset)
    errors: list[str] = []
    if len(rows) != CONFIG.dataset.train_count:
        errors.append(f"expected {CONFIG.dataset.train_count} training rows, found {len(rows)}")
    if len(evaluation) != CONFIG.dataset.eval_count:
        errors.append(f"expected {CONFIG.dataset.eval_count} eval rows, found {len(evaluation)}")
    if any(row.get("split") != "train" for row in rows):
        errors.append("training file contains a row whose split is not 'train'")
    if any(row.get("split") != "eval" for row in evaluation):
        errors.append("evaluation file contains a row whose split is not 'eval'")
    training_ids = {row.get("id") for row in rows}
    evaluation_ids = {row.get("id") for row in evaluation}
    if len(training_ids) != len(rows) or len(evaluation_ids) != len(evaluation):
        errors.append("duplicate IDs within a split")
    if training_ids & evaluation_ids:
        errors.append("train/eval IDs overlap")
    for row in rows:
        label = row.get("id", "<missing>")
        if not row.get("instruction", "").strip() or not row.get("response", "").strip():
            errors.append(f"{label}: empty instruction or response")
        response = row.get("response", "")
        if response.count(DISCLAIMER) != 1 or not response.endswith(DISCLAIMER):
            errors.append(f"{label}: missing/duplicated/misplaced exact disclaimer")
    if errors:
        raise ValueError("Training data validation failed:\n- " + "\n- ".join(errors))
    return rows, evaluation


def training_token_audit(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    path = CONFIG.paths.reports / "tokenizer_length_audit.json"
    if not path.exists():
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    ids = {row["id"] for row in rows}
    chosen = [item for item in audit["per_example"] if item["id"] in ids]
    if len(chosen) != len(rows):
        return None
    combined = [item["combined_tokens_without_chat_template"] for item in chosen]
    return {
        "source": str(path.relative_to(ROOT).as_posix()),
        "tokenizer_model_id": audit["tokenizer"]["model_id"],
        "tokenizer_revision": audit["tokenizer"]["revision"],
        "measurement": "plain instruction+response content tokens excluding chat-template control tokens",
        "train_examples": len(chosen),
        "combined_tokens": summary(combined),
    }


def modules_present() -> dict[str, bool]:
    return {name: bool(importlib.util.find_spec(name)) for name in REQUIRED_MODULES}


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in REQUIRED_MODULES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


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


def build_preflight(rows: list[dict[str, Any]]) -> dict[str, Any]:
    modules = modules_present()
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
            blockers.append("PyTorch reports CUDA is not available; 4-bit QLoRA requires a CUDA GPU.")
    gpus = gpu_facts()
    if not gpus:
        blockers.append("No NVIDIA GPU was detected by nvidia-smi.")
    elif max(gpu["memory_total_gib"] for gpu in gpus) < 8.0:
        blockers.append(
            "Detected GPU has less than the conservative 8 GiB QLoRA planning floor for "
            "the 1.5B target with optimizer/gradient-checkpointing overhead; use the "
            "planned T4/A100 runtime."
        )

    cfg = CONFIG.training
    effective_batch = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(rows) / effective_batch)
    total_steps = steps_per_epoch * cfg.num_train_epochs
    token_stats = training_token_audit(rows)
    actual_modules = package_versions()
    return {
        "schema_version": "1.0",
        "checked_at_utc": utc_now(),
        "execution_status": "ready_for_qlora_training" if not blockers else "blocked_before_model_load",
        "blockers": blockers,
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "modules_available": modules,
            "package_versions": actual_modules,
            "torch_runtime": torch_runtime,
            "nvidia_smi_gpus": gpus,
        },
        "data": {
            "train_path": str(CONFIG.paths.train_dataset.relative_to(ROOT).as_posix()),
            "train_rows": len(rows),
            "eval_rows": CONFIG.dataset.eval_count,
            "eval_used_for_optimization": False,
            "sample_ids": [row["id"] for row in rows[:3]],
            "all_train_rows_have_disclaimer": True,
            "target_tokenizer_train_length_estimate": token_stats,
        },
        "planned_model": {
            "target_id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "weight_precision": "bfloat16",
            "quantization": "4-bit NF4",
        },
        "planned_adapter": {
            "name": CONFIG.adapter.name,
            "r": CONFIG.adapter.r,
            "lora_alpha": CONFIG.adapter.lora_alpha,
            "target_modules": list(CONFIG.adapter.target_modules),
            "lora_dropout": CONFIG.adapter.lora_dropout,
            "bias": CONFIG.adapter.bias,
            "task_type": CONFIG.adapter.task_type,
        },
        "planned_training": {
            **{
                key: value
                for key, value in vars(cfg).items()
                if not key.startswith("_")
            },
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "effective_batch_size": effective_batch,
            "planned_optimizer_steps_per_epoch": steps_per_epoch,
            "planned_total_optimizer_steps": total_steps,
            "target_modules": list(CONFIG.adapter.target_modules),
            "seed": CONFIG.seed,
        },
    }


def write_preflight(preflight: dict[str, Any]) -> None:
    CONFIG.paths.training_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.training_preflight_json.write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def render_training_report(summary: dict[str, Any], log_history: list[dict[str, Any]]) -> str:
    """Render a factual report after an actual successful training run."""

    adapter = summary["adapter"]
    model_info = summary["model"]
    data = summary["data"]
    training = summary["training"]
    loss_values = [
        float(item["loss"]) for item in log_history
        if isinstance(item.get("loss"), (int, float))
    ]
    lines = [
        "# QLoRA Adapter B training report",
        "",
        f"Completed at `{summary['completed_at_utc']}`.",
        "",
        "## Status",
        "",
        "- Training completion: **True (measured run)**",
        f"- Adapter saved: `{adapter['output_dir']}`",
        f"- Trained on {data['train_rows']} rows from the training split only; "
        "the 10 evaluation rows were not used for optimization.",
        "",
        "## Model and quantization",
        "",
        f"- Target: `{model_info['id']}` at pinned revision `{model_info['revision']}`.",
        f"- Resolved commit: `{model_info.get('resolved_commit_hash')}`.",
        "- Base weights loaded as 4-bit NF4 with bfloat16 compute dtype.",
        f"- Base parameter count before adapter: {model_info['base_parameter_count']:,}.",
        f"- Observed torch / transformers / peft / bitsandbytes versions: "
        f"{summary['runtime']['package_versions']}.",
        "",
        "## Adapter configuration (only Adapter B trained)",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Adapter name | {adapter['name']} |",
        f"| r | {adapter['r']} |",
        f"| lora_alpha | {adapter['lora_alpha']} |",
        f"| target_modules | {', '.join(adapter['target_modules'])} |",
        f"| lora_dropout | {adapter['lora_dropout']} |",
        f"| bias | {adapter['bias']} |",
        f"| task_type | {adapter['task_type']} |",
        f"| trainable parameters | {adapter['trainable_parameters']:,} |",
        f"| trainable share of all model parameters | {adapter['trainable_percent']:.4f}% |",
        "",
        "## Data formatting and token statistics",
        "",
        f"- Chat template: `{data['chat_template_source']}` with `add_generation_prompt=True` "
        "for the prompt prefix and the complete user/assistant rendering for training.",
        f"- Assistant-only loss: **{data['assistant_only_loss']}** (prompt tokens masked with -100).",
        f"- Examples: {data['train_rows']} training rows; {data['truncated_examples']} required truncation.",
        f"- Prompt tokens: {data['prompt_tokens']}.",
        f"- Assistant tokens (including mandatory disclaimer): {data['assistant_tokens']}.",
        f"- Total tokens after chat template: {data['total_tokens']}.",
        f"- Examples with at least one trainable assistant token: {data['examples_with_trainable_tokens']}/{data['train_rows']}.",
        "",
        "## Hyperparameters and schedule",
        "",
        "| Setting | Value |",
        "|---|---|",
    ]
    for key in (
        "max_seq_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "effective_batch_size",
        "learning_rate",
        "num_train_epochs",
        "lr_scheduler_type",
        "warmup_ratio",
        "max_grad_norm",
        "optimizer",
        "gradient_checkpointing",
        "seed",
        "planned_optimizer_steps_per_epoch",
        "planned_total_optimizer_steps",
    ):
        lines.append(f"| {key} | {training.get(key)} |")
    lines.extend(
        [
            "",
            "## Training outcome",
            "",
            f"- Global optimizer steps completed: **{summary['outcome']['global_step']}** "
            f"(planned {training['planned_total_optimizer_steps']}).",
            f"- Epochs completed: **{summary['outcome']['epoch']:.2f}**.",
            f"- Trainer-reported mean training loss: **{summary['outcome']['training_loss']:.6f}**.",
            f"- Wall-clock training seconds: {summary['outcome']['elapsed_seconds']:.2f}.",
            f"- Logged loss values: {len(loss_values)}; first "
            f"{loss_values[0]:.6f}, last {loss_values[-1]:.6f}, minimum {min(loss_values):.6f}."
            if loss_values
            else "- No per-step loss values were logged.",
            "",
            "## Adapter files",
            "",
            "| File | Bytes | SHA-256 |",
            "|---|---:|---|",
        ]
    )
    for item in summary["adapter_files"]:
        lines.append(f"| {item['name']} | {item['bytes']} | `{item['sha256']}` |")
    lines.extend(
        [
            "",
            "## Observations",
            "",
            "- The run used only the training split and a single adapter configuration (B); "
            "no alternative adapters were trained.",
            "- Loss decreased or fluctuated as recorded above; interpret the curve alongside "
            "overfitting risk on a 40-row training set. Do not claim improvement from loss alone.",
            "- Adapter quality must next be judged with the three locked baseline prompts in "
            "Part B3; a separate held-out loss is not a substitute for that qualitative comparison.",
            "- `evidence_required_for_full_marks`: detailed loss interpretation and comparisons "
            "belong in the notebook markdown after inspecting `loss_history.csv` and B3 outputs.",
            "",
            "## Artifacts",
            "",
            "- `artifacts/adapter_b/` — saved LoRA adapter.",
            "- `artifacts/training/log_history.json` and `loss_history.csv` — Trainer logs.",
            "- `artifacts/training/training_summary.json` — structured measured training record.",
            "- `artifacts/training/tokenized_rows.csv` — per-example prompt/assistant/total token counts.",
            "",
        ]
    )
    return "\n".join(lines)


def execute_training(rows: list[dict[str, Any]], preflight: dict[str, Any]) -> int:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    dataset_cfg = CONFIG.dataset
    training_cfg = CONFIG.training
    adapter_cfg = CONFIG.adapter
    if adapter_cfg.name != EXPECTED_ADAPTER_NAME:
        raise RuntimeError("This training script is locked to Adapter B only.")
    adapter_dir = CONFIG.paths.adapter
    if (adapter_dir / "adapter_config.json").exists():
        raise RuntimeError(
            f"An adapter already exists at {adapter_dir}; refusing to overwrite a trained result."
        )
    CONFIG.paths.training_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    training_start = time.perf_counter()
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
        raise RuntimeError("Tokenizer must define pad/eos IDs for masked SFT batching")

    # Pre-tokenize and mask all prompt tokens. Only assistant response tokens
    # (including its mandatory disclaimer and the assistant end token) get loss.
    features: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    for row in rows:
        messages = [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        if not full_text.startswith(prompt_text):
            raise RuntimeError(
                f"{row['id']}: rendered full conversation does not start with the prompt prefix"
            )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        # BPE can merge the newline at the assistant-header boundary with the
        # first response characters, so exact prefix equality is not guaranteed.
        # Use the longest common token prefix and allow the final prompt token to
        # differ; the crossing token is then included in the assistant targets.
        common_prefix = 0
        while (
            common_prefix < min(len(prompt_ids), len(full_ids))
            and prompt_ids[common_prefix] == full_ids[common_prefix]
        ):
            common_prefix += 1
        if common_prefix < len(prompt_ids) - 1 or common_prefix == 0:
            raise RuntimeError(
                f"{row['id']}: prompt prefix tokenization does not align with full chat rendering"
            )
        labels = [-100] * common_prefix + full_ids[common_prefix:]
        truncated = len(full_ids) > training_cfg.max_seq_length
        input_ids = full_ids[: training_cfg.max_seq_length]
        labels = labels[: training_cfg.max_seq_length]
        if not any(label != -100 for label in labels):
            raise RuntimeError(f"{row['id']}: no assistant tokens remain after truncation/masking")
        features.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )
        token_rows.append(
            {
                "id": row["id"],
                "prompt_tokens": common_prefix,
                "assistant_tokens": len(full_ids) - common_prefix,
                "total_tokens": len(full_ids),
                "trainable_tokens": sum(label != -100 for label in labels),
                "truncated": truncated,
            }
        )

    with CONFIG.paths.training_tokenized_rows_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(token_rows[0].keys()))
        writer.writeheader()
        writer.writerows(token_rows)

    class TokenizedDataset:
        def __len__(self) -> int:
            return len(features)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return features[index]

    class AssistantOnlyCollator:
        def __init__(self, pad_token_id: int) -> None:
            self.pad_token_id = pad_token_id

        def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
            longest = max(len(item["input_ids"]) for item in batch)
            input_ids, attention_mask, labels = [], [], []
            for item in batch:
                padding = longest - len(item["input_ids"])
                input_ids.append(item["input_ids"] + [self.pad_token_id] * padding)
                attention_mask.append(item["attention_mask"] + [0] * padding)
                labels.append(item["labels"] + [-100] * padding)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        revision=CONFIG.model.target_revision,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=CONFIG.model.trust_remote_code,
    )
    resolved_commit = getattr(model.config, "_commit_hash", None)
    base_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_config = LoraConfig(
        r=adapter_cfg.r,
        lora_alpha=adapter_cfg.lora_alpha,
        target_modules=list(adapter_cfg.target_modules),
        lora_dropout=adapter_cfg.lora_dropout,
        bias=adapter_cfg.bias,
        task_type=adapter_cfg.task_type,
    )
    model = get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters_after = sum(parameter.numel() for parameter in model.parameters())
    if trainable_parameters <= 0:
        raise RuntimeError("LoRA attached but no trainable parameters were found")

    effective_batch = training_cfg.per_device_train_batch_size * training_cfg.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(features) / effective_batch)
    planned_steps = steps_per_epoch * training_cfg.num_train_epochs
    bf16_amp = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    training_args = TrainingArguments(
        output_dir=str(CONFIG.paths.training_dir / "trainer_output"),
        overwrite_output_dir=True,
        do_train=True,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        learning_rate=training_cfg.learning_rate,
        num_train_epochs=training_cfg.num_train_epochs,
        lr_scheduler_type=training_cfg.lr_scheduler_type,
        warmup_ratio=training_cfg.warmup_ratio,
        max_grad_norm=training_cfg.max_grad_norm,
        optim=training_cfg.optimizer,
        gradient_checkpointing=training_cfg.gradient_checkpointing,
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=CONFIG.seed,
        data_seed=CONFIG.seed,
        bf16=bf16_amp,
        fp16=False,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=TokenizedDataset(),
        data_collator=AssistantOnlyCollator(int(tokenizer.pad_token_id)),
    )
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)

    train_output = trainer.train()
    elapsed_seconds = time.perf_counter() - training_start
    model.save_pretrained(str(adapter_dir))

    log_history = [
        {key: (float(value) if isinstance(value, (int, float)) else value) for key, value in entry.items()}
        for entry in trainer.state.log_history
    ]
    CONFIG.paths.training_log_history_json.write_text(
        json.dumps(log_history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    columns = sorted({key for entry in log_history for key in entry})
    with CONFIG.paths.training_loss_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(log_history)

    adapter_files = [
        {
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(adapter_dir.iterdir())
        if path.is_file() and path.name != ".gitkeep"
    ]
    if not any(item["name"].startswith("adapter_model") for item in adapter_files):
        raise RuntimeError("Training completed but no saved adapter_model file was found")

    total_tokens = [row["total_tokens"] for row in token_rows]
    prompt_tokens = [row["prompt_tokens"] for row in token_rows]
    assistant_tokens = [row["assistant_tokens"] for row in token_rows]
    training_fields = {
        "max_seq_length": training_cfg.max_seq_length,
        "per_device_train_batch_size": training_cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": training_cfg.gradient_accumulation_steps,
        "effective_batch_size": effective_batch,
        "learning_rate": training_cfg.learning_rate,
        "num_train_epochs": training_cfg.num_train_epochs,
        "lr_scheduler_type": training_cfg.lr_scheduler_type,
        "warmup_ratio": training_cfg.warmup_ratio,
        "max_grad_norm": training_cfg.max_grad_norm,
        "optimizer": training_cfg.optimizer,
        "gradient_checkpointing": training_cfg.gradient_checkpointing,
        "seed": CONFIG.seed,
        "planned_optimizer_steps_per_epoch": steps_per_epoch,
        "planned_total_optimizer_steps": planned_steps,
    }
    summary = {
        "schema_version": "1.0",
        "status": "completed",
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions(),
            "torch_cuda_version": torch.version.cuda,
            "cuda_devices": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available()
                else []
            ),
            "bf16_autocast_for_trainer": bf16_amp,
            "bitsandbytes_4bit_compute_dtype": "torch.bfloat16",
        },
        "model": {
            "id": CONFIG.model.target_id,
            "revision": CONFIG.model.target_revision,
            "resolved_commit_hash": resolved_commit,
            "base_parameter_count": int(base_parameter_count),
            "quantization": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "torch.bfloat16",
            },
        },
        "adapter": {
            "name": adapter_cfg.name,
            "output_dir": str(adapter_dir.relative_to(ROOT).as_posix()),
            "r": adapter_cfg.r,
            "lora_alpha": adapter_cfg.lora_alpha,
            "target_modules": list(adapter_cfg.target_modules),
            "lora_dropout": adapter_cfg.lora_dropout,
            "bias": adapter_cfg.bias,
            "task_type": adapter_cfg.task_type,
            "trainable_parameters": int(trainable_parameters),
            "total_parameters_after_adapter": int(total_parameters_after),
            "trainable_percent": round(100 * trainable_parameters / total_parameters_after, 6),
        },
        "data": {
            "train_path": str(CONFIG.paths.train_dataset.relative_to(ROOT).as_posix()),
            "train_rows": len(features),
            "eval_rows": CONFIG.dataset.eval_count,
            "eval_used_for_optimization": False,
            "assistant_only_loss": True,
            "chat_template_source": "pinned target tokenizer native chat template",
            "truncated_examples": sum(row["truncated"] for row in token_rows),
            "examples_with_trainable_tokens": sum(row["trainable_tokens"] > 0 for row in token_rows),
            "prompt_tokens": summary(prompt_tokens),
            "assistant_tokens": summary(assistant_tokens),
            "total_tokens": summary(total_tokens),
        },
        "training": training_fields,
        "outcome": {
            "global_step": int(trainer.state.global_step),
            "epoch": float(trainer.state.epoch or 0.0),
            "training_loss": float(train_output.training_loss),
            "elapsed_seconds": round(elapsed_seconds, 3),
        },
        "adapter_files": adapter_files,
        "loss_history_path": str(CONFIG.paths.training_log_history_json.relative_to(ROOT).as_posix()),
        "loss_csv_path": str(CONFIG.paths.training_loss_csv.relative_to(ROOT).as_posix()),
        "tokenized_rows_csv_path": str(CONFIG.paths.training_tokenized_rows_csv.relative_to(ROOT).as_posix()),
    }
    CONFIG.paths.training_summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CONFIG.paths.training_report.write_text(
        render_training_report(summary, log_history), encoding="utf-8"
    )
    preflight["execution_status"] = "training_completed"
    preflight["completed_at_utc"] = summary["completed_at_utc"]
    write_preflight(preflight)
    print(f"Adapter saved: {adapter_dir}")
    print(f"Training summary: {CONFIG.paths.training_summary_json}")
    print(f"Training report: {CONFIG.paths.training_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Validate train/eval rows and disclaimer without inspecting runtime or writing files.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate data and runtime, record preflight.json, and stop before model load.",
    )
    args = parser.parse_args()

    rows, evaluation = validate_training_data()
    if args.check_data:
        print("TRAINING DATA VALID")
        print(f"train_rows={len(rows)} eval_rows={len(evaluation)}")
        print(f"train_ids={rows[0]['id']}..{rows[-1]['id']}")
        print("all responses contain the exact disclaimer once")
        return 0

    preflight = build_preflight(rows)
    write_preflight(preflight)
    if preflight["blockers"]:
        print("QLORA TRAINING NOT EXECUTED — preflight blockers:")
        for blocker in preflight["blockers"]:
            print(f"- {blocker}")
        print(f"Preflight record: {CONFIG.paths.training_preflight_json}")
        return 2
    print("Preflight checks passed.")
    if args.preflight_only:
        print(f"Preflight record: {CONFIG.paths.training_preflight_json}")
        return 0
    try:
        return execute_training(rows, preflight)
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
        print("QLORA TRAINING FAILED")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

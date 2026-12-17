#!/usr/bin/env python3
"""Create the Phase 0 scaffold, verify seeding, and record the environment.

This script deliberately does not import torch/transformers/etc. directly.
It discovers those packages through importlib.metadata so it can report an
incomplete ML runtime without failing the Phase 0 scaffold check.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata as metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402
from reproducibility import seed_everything  # noqa: E402


RELEVANT_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "trl",
    "huggingface-hub",
    "safetensors",
    "pypdf",
    "PyMuPDF",
    "langdetect",
    "lingua-language-detector",
    "datasketch",
    "numpy",
    "pandas",
    "scikit-learn",
    "jupyterlab",
    "nbconvert",
    "ipykernel",
    "psutil",
)

CRITICAL_MODEL_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
)


def package_record(name: str) -> dict[str, Any]:
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        return {"installed": False, "version": None}
    return {"installed": True, "version": version}


def package_records() -> dict[str, dict[str, Any]]:
    return {name: package_record(name) for name in RELEVANT_PACKAGES}


def memory_record() -> dict[str, Any]:
    """Read available/total RAM without requiring psutil."""

    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return {
            "total_gib": round(vm.total / 1024**3, 2),
            "available_gib": round(vm.available / 1024**3, 2),
            "source": "psutil",
        }
    except ImportError:
        pass

    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        try:
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            if ok:
                return {
                    "total_gib": round(status.ullTotalPhys / 1024**3, 2),
                    "available_gib": round(status.ullAvailPhys / 1024**3, 2),
                    "source": "Windows GlobalMemoryStatusEx",
                }
        except (AttributeError, OSError):
            pass

    return {"total_gib": None, "available_gib": None, "source": None}


def disk_record(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "total_gib": round(usage.total / 1024**3, 2),
        "free_gib": round(usage.free / 1024**3, 2),
        "used_gib": round(usage.used / 1024**3, 2),
    }


def _as_number(text: str) -> int | float | str:
    try:
        value = float(text)
    except ValueError:
        return text.strip()
    return int(value) if value.is_integer() else value


def gpu_records() -> list[dict[str, Any]]:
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
            command,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []

    records: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 6:
            continue
        index, name, total_mib, free_mib, driver, compute_cap = fields
        total_mib_value = float(total_mib)
        free_mib_value = float(free_mib)
        records.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_mib": _as_number(total_mib),
                "memory_free_mib": _as_number(free_mib),
                "memory_total_gib": round(total_mib_value / 1024, 2),
                "memory_free_gib": round(free_mib_value / 1024, 2),
                "driver_version": driver,
                "compute_capability": compute_cap,
            }
        )
    return records


def nvcc_record() -> dict[str, Any] | None:
    executable = shutil.which("nvcc")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return {"path": executable, "version_text": result.stdout.strip()}


def runtime_record() -> dict[str, Any]:
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "compiler": platform.python_compiler(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu_count": os.cpu_count(),
        "memory": memory_record(),
        "disk": disk_record(CONFIG.paths.root),
        "gpus": gpu_records(),
        "nvcc": nvcc_record(),
    }


def seeding_check(seed: int) -> dict[str, Any]:
    """Run the RNGs twice from the same seed and compare their first draws."""

    result: dict[str, Any] = {"seed": seed, "python_random": None, "numpy": None, "torch": None}
    report_first = seed_everything(seed)
    first_python = random.random()
    first_numpy = None
    if report_first.numpy:
        import numpy as np

        first_numpy = float(np.random.rand())

    first_torch = None
    if report_first.torch:
        import torch

        first_torch = float(torch.rand(()).item())

    report_second = seed_everything(seed)
    second_python = random.random()
    second_numpy = None
    if report_second.numpy:
        import numpy as np

        second_numpy = float(np.random.rand())
    second_torch = None
    if report_second.torch:
        import torch

        second_torch = float(torch.rand(()).item())

    result["python_random"] = first_python == second_python
    if first_numpy is not None:
        result["numpy"] = first_numpy == second_numpy
    if first_torch is not None:
        result["torch"] = first_torch == second_torch
    result["seed_everything_report"] = report_first.to_dict()
    result["all_available_rngs_repeatable"] = (
        result["python_random"] is True
        and result["numpy"] is not False
        and result["torch"] is not False
    )
    return result


def environment_assessment(report: dict[str, Any]) -> dict[str, Any]:
    packages = report["packages"]
    missing = [name for name, info in packages.items() if not info["installed"]]
    critical_missing = [
        name for name in CRITICAL_MODEL_PACKAGES if not packages[name]["installed"]
    ]

    planned_gib = CONFIG.execution_profile.vram_gib
    gpus = report["runtime"]["gpus"]
    if gpus:
        local_gib = max(float(gpu["memory_total_gib"]) for gpu in gpus)
        local_gpu_meets_profile: bool | None = local_gib >= planned_gib
    else:
        local_gib = None
        local_gpu_meets_profile = None

    target_weight_gib = CONFIG.model.target_num_parameters * 2 / 1024**3
    draft_weight_gib = CONFIG.model.draft_num_parameters * 2 / 1024**3

    warnings: list[str] = []
    if missing:
        warnings.append(
            "Runtime packages not installed in this interpreter: " + ", ".join(missing)
        )
    if local_gpu_meets_profile is False:
        warnings.append(
            f"Detected GPU has {local_gib:.2f} GiB; the planned T4 profile assumes "
            f"{planned_gib:.2f} GiB. Run model-dependent phases on the planned "
            "T4/A100 runtime rather than on this local GPU."
        )
    if local_gpu_meets_profile is None:
        warnings.append(
            f"No CUDA GPU was detected; the planned {CONFIG.execution_profile.gpu_label} "
            "runtime must be provisioned before model-dependent phases."
        )
    if not all(info["installed"] for info in packages.values()):
        warnings.append(
            "The current environment record is for the local scaffold interpreter; "
            "rerun scripts/environment_check.py in the selected GPU runtime before Phase 2-3."
        )

    structure_ok = report["checks"]["directories_present"] and not report["checks"][
        "config_errors"
    ]
    environment_ok = bool(
        structure_ok and report["checks"]["seeding"]["all_available_rngs_repeatable"]
    )

    return {
        "missing_packages": missing,
        "critical_model_packages_missing": critical_missing,
        "dependencies_ready_for_model_phases": not critical_missing,
        "local_gpu_vram_gib": local_gib,
        "planned_profile_vram_gib": planned_gib,
        "local_gpu_meets_planned_profile": local_gpu_meets_profile,
        "estimated_bf16_weight_memory_gib": {
            "target": round(target_weight_gib, 3),
            "draft": round(draft_weight_gib, 3),
            "target_plus_draft": round(target_weight_gib + draft_weight_gib, 3),
            "note": "Weights only; excludes KV cache, activations, logits, and CUDA context.",
        },
        "model_execution_ready_locally": bool(
            not critical_missing and local_gpu_meets_profile is True
        ),
        "warnings": warnings,
        "_environment_check_complete": environment_ok,
    }


def build_report() -> dict[str, Any]:
    CONFIG.paths.ensure_directories()

    # These empty markers keep the three large-artifact directories in git.
    for directory in (
        CONFIG.paths.raw_pdfs,
        CONFIG.paths.raw_text,
        CONFIG.paths.adapter,
    ):
        marker = directory / ".gitkeep"
        if not marker.exists():
            marker.touch()

    config_errors = CONFIG.validation_errors()
    missing_dirs = [
        str(path) for path in CONFIG.paths.directories() if not path.is_dir()
    ]
    seeding = seeding_check(CONFIG.seed)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": {
            "name": CONFIG.project_name,
            "variant": CONFIG.variant,
            "domain": CONFIG.domain,
        },
        "config": CONFIG.to_dict(),
        "config_file": str(Path(__file__).resolve().parents[1] / "config.py"),
        "runtime": runtime_record(),
        "packages": package_records(),
        "checks": {
            "config_errors": config_errors,
            "directories_present": not missing_dirs,
            "missing_directories": missing_dirs,
            "seeding": seeding,
        },
    }
    assessment = environment_assessment(report)
    report["runtime_assessment"] = assessment
    report["checks"]["environment_check_complete"] = assessment.pop(
        "_environment_check_complete"
    )
    return report


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    runtime = report["runtime"]
    assessment = report["runtime_assessment"]
    checks = report["checks"]
    lines: list[str] = [
        "# Phase 0 environment record",
        "",
        f"Generated at `{report['generated_at_utc']}` by `scripts/environment_check.py`.",
        "",
        "## Status",
        "",
        f"- Environment check complete: **{checks['environment_check_complete']}**",
        f"- Model dependencies ready in this interpreter: "
        f"**{assessment['dependencies_ready_for_model_phases']}**",
        f"- Model execution ready locally: **{assessment['model_execution_ready_locally']}**",
        "",
        "## Frozen experiment choices",
        "",
        f"- Project: `{cfg['project_name']}`",
        f"- Variant: `{cfg['variant']}` — {cfg['domain']}",
        f"- Seed: `{cfg['seed']}`",
        f"- Planned execution profile: `{cfg['execution_profile']['name']}` "
        f"({cfg['execution_profile']['gpu_label']}, "
        f"{cfg['execution_profile']['vram_gib']} GiB, "
        f"INR {cfg['execution_profile']['hourly_rate_inr']:.2f}/hr)",
        f"- Target: `{cfg['model']['target_id']}` @ `{cfg['model']['target_revision']}`",
        f"- Draft: `{cfg['model']['draft_id']}` @ `{cfg['model']['draft_revision']}`",
        f"- Tokenizer: `{cfg['model']['tokenizer_id']}`",
        f"- Adapter: {cfg['adapter']['name']} — r={cfg['adapter']['r']}, "
        f"alpha={cfg['adapter']['lora_alpha']}, "
        f"targets={', '.join(cfg['adapter']['target_modules'])}",
        f"- Dataset target: {cfg['dataset']['expected_pairs']} pairs "
        f"({cfg['dataset']['train_count']} train / {cfg['dataset']['eval_count']} eval)",
        f"- C1 decoding configurations: {len(cfg['decoding'])}",
        "",
        "## Detected runtime",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Python | {runtime['python']['version']} ({runtime['python']['implementation']}) |",
        f"| Platform | {runtime['platform']['system']} {runtime['platform']['release']} "
        f"({runtime['platform']['machine']}) |",
        f"| Logical CPUs | {runtime['cpu_count']} |",
        f"| RAM total / available | {runtime['memory']['total_gib']} / "
        f"{runtime['memory']['available_gib']} GiB |",
        f"| Disk total / free | {runtime['disk']['total_gib']} / {runtime['disk']['free_gib']} GiB |",
    ]
    if runtime["gpus"]:
        for gpu in runtime["gpus"]:
            lines.append(
                f"| GPU {gpu['index']} | {gpu['name']}, "
                f"{gpu['memory_total_mib']} MiB total, "
                f"{gpu['memory_free_mib']} MiB free, "
                f"driver {gpu['driver_version']}, CC {gpu['compute_capability']} |"
            )
    else:
        lines.append("| GPU | None detected |")
    lines.extend(
        [
            f"| nvcc | {'detected' if runtime['nvcc'] else 'not found on PATH'} |",
            "",
            "## Package availability",
            "",
            "Versions are recorded from the interpreter that ran the check. "
            "`not installed` is a setup gap, not a failed config check.",
            "",
            "| Package | Status |",
            "|---|---|",
        ]
    )
    for name, info in report["packages"].items():
        status = info["version"] if info["installed"] else "not installed"
        lines.append(f"| {name} | {status} |")
    lines.extend(
        [
            "",
            "## Seeding check",
            "",
            f"- Python `random` repeatable: **{checks['seeding']['python_random']}**",
            f"- NumPy repeatable: **{checks['seeding']['numpy']}**",
            f"- PyTorch repeatable: **{checks['seeding']['torch']}**",
            f"- All available RNGs repeatable: "
            f"**{checks['seeding']['all_available_rngs_repeatable']}**",
            "",
            "## Hardware assessment",
            "",
            f"- BF16 weight estimate (weights only): target "
            f"{assessment['estimated_bf16_weight_memory_gib']['target']} GiB, draft "
            f"{assessment['estimated_bf16_weight_memory_gib']['draft']} GiB, together "
            f"{assessment['estimated_bf16_weight_memory_gib']['target_plus_draft']} GiB.",
            f"- Local GPU meets planned {assessment['planned_profile_vram_gib']} GiB profile: "
            f"**{assessment['local_gpu_meets_planned_profile']}**.",
            "",
            "## Warnings",
            "",
        ]
    )
    if assessment["warnings"]:
        lines.extend(f"- {warning}" for warning in assessment["warnings"])
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Next action",
            "",
            "Provision the planned T4/A100 runtime, install `requirements.txt` there, "
            "rerun `python scripts/environment_check.py`, and confirm dependencies and GPU "
            "ready flags before starting model-dependent work.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=CONFIG.paths.reports,
        help="Directory in which to write environment.json and environment.md.",
    )
    args = parser.parse_args()

    report = build_report()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "environment.json"
    markdown_path = args.report_dir / "environment.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    assessment = report["runtime_assessment"]
    print(f"Environment check complete: {report['checks']['environment_check_complete']}")
    print(f"Config errors: {report['checks']['config_errors'] or 'none'}")
    print(f"Model dependencies ready here: {assessment['dependencies_ready_for_model_phases']}")
    print(f"Model execution ready locally: {assessment['model_execution_ready_locally']}")
    for warning in assessment["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Environment JSON: {json_path}")
    print(f"Environment Markdown: {markdown_path}")
    return 0 if report["checks"]["environment_check_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

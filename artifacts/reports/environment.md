# Phase 0 environment record

Generated at `2026-12-17T21:18:26+00:00` by `scripts/environment_check.py`.

## Status

- Environment check complete: **True**
- Model dependencies ready in this interpreter: **False**
- Model execution ready locally: **False**

## Frozen experiment choices

- Project: `Assignment1B-V4-ClinicalProtocolLookup`
- Variant: `V4` — Clinical Protocol Lookup
- Seed: `42`
- Planned execution profile: `t4_16gb` (NVIDIA T4, 15.0 GiB, INR 3.50/hr)
- Target: `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Draft: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`
- Tokenizer: `Qwen/Qwen2.5-1.5B-Instruct`
- Adapter: B — r=16, alpha=32, targets=q_proj, v_proj
- Dataset target: 50 pairs (40 train / 10 eval)
- C1 decoding configurations: 7

## Detected runtime

| Item | Value |
|---|---|
| Python | 3.12.14 (CPython) |
| Platform | Windows 11 (AMD64) |
| Logical CPUs | 8 |
| RAM total / available | 15.84 / 3.37 GiB |
| Disk total / free | 453.27 / 267.65 GiB |
| GPU 0 | NVIDIA GeForce GTX 1650, 4096 MiB total, 3935 MiB free, driver 610.91, CC 7.5 |
| nvcc | not found on PATH |

## Package availability

Versions are recorded from the interpreter that ran the check. `not installed` is a setup gap, not a failed config check.

| Package | Status |
|---|---|
| torch | not installed |
| transformers | not installed |
| peft | not installed |
| bitsandbytes | not installed |
| accelerate | not installed |
| datasets | not installed |
| trl | not installed |
| huggingface-hub | not installed |
| safetensors | not installed |
| pypdf | 6.21.4 |
| PyMuPDF | not installed |
| langdetect | not installed |
| lingua-language-detector | not installed |
| datasketch | not installed |
| numpy | 2.3.5 |
| pandas | 3.0.1 |
| scikit-learn | not installed |
| jupyterlab | not installed |
| nbconvert | not installed |
| ipykernel | not installed |
| psutil | not installed |

## Seeding check

- Python `random` repeatable: **True**
- NumPy repeatable: **True**
- PyTorch repeatable: **None**
- All available RNGs repeatable: **True**

## Hardware assessment

- BF16 weight estimate (weights only): target 2.875 GiB, draft 0.92 GiB, together 3.796 GiB.
- Local GPU meets planned 15.0 GiB profile: **False**.

## Warnings

- Runtime packages not installed in this interpreter: torch, transformers, peft, bitsandbytes, accelerate, datasets, trl, huggingface-hub, safetensors, PyMuPDF, langdetect, lingua-language-detector, datasketch, scikit-learn, jupyterlab, nbconvert, ipykernel, psutil
- Detected GPU has 4.00 GiB; the planned T4 profile assumes 15.00 GiB. Run model-dependent phases on the planned T4/A100 runtime rather than on this local GPU.
- The current environment record is for the local scaffold interpreter; rerun scripts/environment_check.py in the selected GPU runtime before Phase 2-3.

## Next action

Provision the planned T4/A100 runtime, install `requirements.txt` there, rerun `python scripts/environment_check.py`, and confirm dependencies and GPU ready flags before starting model-dependent work.

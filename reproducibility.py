"""Small, dependency-tolerant seeding helpers for the experiment."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SeedingReport:
    seed: int
    python_random: bool
    numpy: bool
    torch: bool
    torch_cuda: bool
    transformers: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int) -> SeedingReport:
    """Seed RNGs and request deterministic kernels where available.

    ``PYTHONHASHSEED`` affects hash randomization only when it is present at
    interpreter start-up. The script sets it for child processes, but the
    caller should also launch a fresh process with it already set when hash
    randomization must be controlled. ``CUBLAS_WORKSPACE_CONFIG`` must be set
    before CUDA is initialized; this helper sets it early.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    random.seed(seed)
    numpy_ok = False
    torch_ok = False
    cuda_ok = False
    transformers_ok = False

    try:
        import numpy as np

        np.random.seed(seed)
        numpy_ok = True
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, TypeError):
            pass
        torch_ok = True
    except ImportError:
        pass

    if torch_ok:
        try:
            from transformers import set_seed as transformers_set_seed

            transformers_set_seed(seed)
            transformers_ok = True
        except ImportError:
            pass

    return SeedingReport(
        seed=seed,
        python_random=True,
        numpy=numpy_ok,
        torch=torch_ok,
        torch_cuda=cuda_ok,
        transformers=transformers_ok,
    )

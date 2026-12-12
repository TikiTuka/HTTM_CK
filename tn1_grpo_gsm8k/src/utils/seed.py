"""Deterministic seed initialization across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random
from typing import Any


def set_seed(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """Initialize random seeds across available backends and return a status summary."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got: {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    status: dict[str, Any] = {
        "seed": seed,
        "deterministic": deterministic,
        "python_random": True,
        "numpy": False,
        "torch": False,
        "torch_cuda": False,
    }

    try:
        import numpy as np

        np.random.seed(seed)
        status["numpy"] = True
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        status["torch"] = True
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            status["torch_cuda"] = True
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch, "use_deterministic_algorithms"):
                torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass

    return status

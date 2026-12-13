"""Hardware, package version, and Git state collection for reproducibility."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import os
import platform
import subprocess
import sys
from typing import Any

from src.utils.paths import get_repo_root


TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "PyYAML",
    "numpy",
    "pandas",
    "scipy",
    "pytest",
)


def get_package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Return installed versions for tracked packages, or None if not installed."""
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def get_git_info() -> dict[str, Any]:
    """Return current Git commit hash and dirty state, handling non-git directories gracefully."""
    repo_root = get_repo_root()
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode != 0:
            return {"is_git_repo": False, "commit": None, "is_dirty": None}

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "is_git_repo": True,
            "commit": head.stdout.strip(),
            "is_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except OSError:
        return {"is_git_repo": False, "commit": None, "is_dirty": None}


def get_hardware_info() -> dict[str, Any]:
    """Collect CPU, RAM, and CUDA GPU hardware information when available."""
    hw: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpus": [],
    }

    try:
        import psutil

        hw["ram_total_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torch

        hw["cuda_available"] = bool(torch.cuda.is_available())
        hw["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            gpus = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            hw["gpus"] = gpus
    except ImportError:
        pass

    return hw


def collect_environment_info() -> dict[str, Any]:
    """Collect a complete environment snapshot for run logging and auditing."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "hardware": get_hardware_info(),
        "packages": get_package_versions(),
        "git": get_git_info(),
    }

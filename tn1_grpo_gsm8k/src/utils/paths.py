"""Repository-relative path resolution and Google Colab Drive helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


OUTPUT_PATH_KEYS = (
    "outputs_dir",
    "logs_dir",
    "checkpoints_dir",
    "evaluations_dir",
    "figures_dir",
)


def get_repo_root() -> Path:
    """Return the repository root directory computed relative to this file."""
    return Path(__file__).resolve().parents[2]


def is_colab_environment() -> bool:
    """Return True when running inside Google Colab."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return False
    return True


def mount_colab_drive(mount_path: str | Path = "/content/drive", force_remount: bool = False) -> Path:
    """Mount Google Drive in Colab and return the mount path."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Google Colab 'google.colab.drive' is unavailable outside a Colab runtime."
        ) from exc

    mount_str = str(mount_path)
    drive.mount(mount_str, force_remount=force_remount)
    return Path(mount_str)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist, returning the Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a relative path against base_dir (defaults to repository root)."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    root = get_repo_root() if base_dir is None else Path(base_dir)
    return (root / candidate).resolve()


def _parse_bool_env(value: str | None) -> bool | None:
    """Parse an optional boolean environment variable."""
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def resolve_project_paths(
    cfg: dict[str, Any],
    use_colab_drive: bool | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve all configured data, output, and report directories.

    When Colab Drive mode is enabled (via argument, `USE_COLAB_DRIVE` env var, or
    `paths.use_colab_drive`), output subdirectories are anchored under
    `paths.colab_output_root`.
    """
    paths_cfg = cfg["paths"]
    root = get_repo_root() if repo_root is None else Path(repo_root).resolve()

    env_colab = _parse_bool_env(os.environ.get("USE_COLAB_DRIVE"))
    colab_active = (
        use_colab_drive
        if use_colab_drive is not None
        else (env_colab if env_colab is not None else bool(paths_cfg["use_colab_drive"]))
    )

    resolved: dict[str, Path] = {
        "repo_root": root,
        "data_dir": resolve_path(paths_cfg["data_dir"], root),
        "raw_data_dir": resolve_path(paths_cfg["raw_data_dir"], root),
        "processed_data_dir": resolve_path(paths_cfg["processed_data_dir"], root),
        "manifests_dir": resolve_path(paths_cfg["manifests_dir"], root),
        "reports_dir": resolve_path(paths_cfg["reports_dir"], root),
        "drive_mount_path": Path(paths_cfg["drive_mount_path"]),
        "colab_output_root": Path(paths_cfg["colab_output_root"]),
    }

    processed_files = cfg.get("dataset", {}).get("processed_files", {})
    if "train" in processed_files:
        resolved["processed_train_file"] = resolve_path(processed_files["train"], root)
    if "validation" in processed_files:
        resolved["processed_validation_file"] = resolve_path(processed_files["validation"], root)
    if "test" in processed_files:
        resolved["processed_test_file"] = resolve_path(processed_files["test"], root)

    suites = cfg.get("evaluation", {}).get("suites", {})
    val_processed = suites.get("gsm8k_validation", {}).get("processed_path")
    if val_processed:
        resolved["gsm8k_validation_path"] = resolve_path(val_processed, root)
    test_processed = suites.get("gsm8k_test", {}).get("processed_path")
    if test_processed:
        resolved["gsm8k_test_path"] = resolve_path(test_processed, root)

    if colab_active:
        colab_root = Path(paths_cfg["colab_output_root"])
        resolved["outputs_dir"] = colab_root
        resolved["logs_dir"] = colab_root / "logs"
        resolved["checkpoints_dir"] = colab_root / "checkpoints"
        resolved["evaluations_dir"] = colab_root / "evaluations"
        resolved["figures_dir"] = colab_root / "figures"
    else:
        for key in OUTPUT_PATH_KEYS:
            resolved[key] = resolve_path(paths_cfg[key], root)

    return resolved

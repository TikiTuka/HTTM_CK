"""Run directory creation and reproducibility metadata persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.utils.config import save_config
from src.utils.environment import collect_environment_info


def create_run_dir(
    base_dir: str | Path,
    run_name: str,
    timestamp: str | None = None,
) -> Path:
    """Create a timestamped run directory under base_dir."""
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = run_name.replace(" ", "_")
    run_dir = Path(base_dir) / f"{stamp}_{safe_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a formatted JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
        handle.write("\n")
    return out_path


def save_run_metadata(
    run_dir: str | Path,
    cfg: dict[str, Any],
    env_info: dict[str, Any] | None = None,
    extra: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Save resolved config, environment snapshot, and optional extra JSON artifacts."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {
        "config": save_config(cfg, target_dir / "resolved_config.yaml"),
        "environment": save_json(
            env_info if env_info is not None else collect_environment_info(),
            target_dir / "environment.json",
        ),
    }

    if extra:
        for name, payload in extra.items():
            filename = name if name.endswith(".json") else f"{name}.json"
            saved[name] = save_json(payload, target_dir / filename)

    return saved


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str))
        handle.write("\n")

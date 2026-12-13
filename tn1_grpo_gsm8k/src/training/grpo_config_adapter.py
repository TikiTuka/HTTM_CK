"""Version-isolated adapter for TRL GRPOConfig construction and auditing."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
from pathlib import Path
from typing import Any


PREPROCESSING_ONLY_TRAINING_KEYS = frozenset({"max_prompt_length"})
NON_GRPO_CONFIG_KEYS = frozenset({"max_prompt_length", "resume_from_checkpoint"})


def _get_trl_version() -> str | None:
    """Return installed TRL package version or None if not installed."""
    try:
        return importlib.metadata.version("trl")
    except importlib.metadata.PackageNotFoundError:
        return None


def _resolve_grpo_config_class(config_cls: type[Any] | None = None) -> type[Any]:
    """Return the provided GRPOConfig class or lazily import trl.GRPOConfig."""
    if config_cls is not None:
        return config_cls
    try:
        from trl import GRPOConfig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "TRL is not installed in the current environment. "
            "Install requirements or pass a mock config_cls for offline testing."
        ) from exc
    return GRPOConfig


def _serialize_default(value: Any) -> Any:
    """Convert a default parameter value into a JSON/YAML-safe representation."""
    if value is inspect.Parameter.empty or value is dataclasses.MISSING:
        return "<required>"
    if callable(value) or isinstance(value, type):
        return repr(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_default(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_default(v) for k, v in value.items()}
    return repr(value)


def inspect_grpo_config_defaults(config_cls: type[Any] | None = None) -> dict[str, Any]:
    """Inspect actual installed GRPOConfig parameter defaults."""
    cls = _resolve_grpo_config_class(config_cls)
    defaults: dict[str, Any] = {}

    if dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            if not field.init:
                continue
            if field.default is not dataclasses.MISSING:
                defaults[field.name] = _serialize_default(field.default)
            elif field.default_factory is not dataclasses.MISSING:
                try:
                    defaults[field.name] = _serialize_default(field.default_factory())
                except Exception:
                    defaults[field.name] = "<default_factory>"
            else:
                defaults[field.name] = "<required>"
        return defaults

    sig = inspect.signature(cls.__init__)
    for name, param in sig.parameters.items():
        if name in {"self", "args", "kwargs"}:
            continue
        defaults[name] = _serialize_default(param.default)
    return defaults


def _get_supported_init_params(cls: type[Any]) -> tuple[set[str], bool]:
    """Return supported __init__ parameter names and whether **kwargs is accepted."""
    sig = inspect.signature(cls.__init__)
    params: set[str] = set()
    accepts_var_kw = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            accepts_var_kw = True
        else:
            params.add(name)
    if not params and dataclasses.is_dataclass(cls):
        params = {field.name for field in dataclasses.fields(cls) if field.init}
    return params, accepts_var_kw


def assert_trainable_config(cfg: dict[str, Any]) -> None:
    """Explicitly reject evaluation-only configurations before trainer/optimizer setup."""
    if cfg["experiment"].get("evaluation_only", False):
        raise ValueError(
            "Cannot initialize GRPOTrainer, optimizer, or GRPOConfig for an evaluation_only "
            f"configuration ('{cfg['experiment']['name']}'). Use scripts/evaluate.py instead."
        )


def build_grpo_config_kwargs(
    cfg: dict[str, Any],
    output_dir: str | Path,
    config_cls: type[Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map project YAML config into supported GRPOConfig kwargs and audit metadata.

    Important:
    - `evaluation_only` configurations must never construct `GRPOConfig` or a trainer.
    - `dataset.max_prompt_length` is strictly a data preprocessing limit and is
      never passed to `GRPOConfig`.
    - Any candidate parameter not accepted by the installed `GRPOConfig.__init__`
      is dropped and recorded in `audit_metadata["dropped_unsupported_kwargs"]`.
    """
    assert_trainable_config(cfg)

    cls = _resolve_grpo_config_class(config_cls)
    installed_defaults = inspect_grpo_config_defaults(cls)
    supported_params, accepts_var_kw = _get_supported_init_params(cls)

    training = cfg["training"]
    precision_mode = cfg["precision"]["mode"]
    seed = cfg["experiment"]["seed"]

    candidate_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": seed,
        "learning_rate": training["learning_rate"],
        "beta": training["beta"],
        "num_generations": training["num_generations"],
        "generation_batch_size": training["generation_batch_size"],
        "per_device_train_batch_size": training["per_device_train_batch_size"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "max_completion_length": training["max_completion_length"],
        "temperature": training["temperature"],
        "top_p": training.get("top_p", 1.0),
        "max_steps": training["max_steps"],
        "save_steps": training["save_steps"],
        "logging_steps": training.get("logging_steps", 5),
        "save_total_limit": training.get("save_total_limit", 5),
        "warmup_ratio": training.get("warmup_ratio", 0.05),
        "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
        "weight_decay": training.get("weight_decay", 0.0),
        "max_grad_norm": training.get("max_grad_norm", 1.0),
        "optim": training.get("optim", "paged_adamw_8bit"),
        "gradient_checkpointing": training.get("gradient_checkpointing", True),
        "report_to": training.get("report_to", "none"),
        "log_completions": training.get("log_completions", True),
        "fp16": precision_mode == "fp16",
        "bf16": precision_mode == "bf16",
    }

    trl_overrides = training.get("trl_overrides", {})
    if trl_overrides:
        candidate_kwargs.update(trl_overrides)

    # Explicitly strip any preprocessing-only or trainer.train-only keys even if supplied via overrides.
    for forbidden_key in NON_GRPO_CONFIG_KEYS:
        candidate_kwargs.pop(forbidden_key, None)

    supported_kwargs: dict[str, Any] = {}
    dropped_kwargs: dict[str, Any] = {}
    for key, value in candidate_kwargs.items():
        if key in supported_params or (accepts_var_kw and key in installed_defaults):
            supported_kwargs[key] = value
        else:
            dropped_kwargs[key] = value

    audit_metadata = {
        "trl_version": _get_trl_version(),
        "config_class": f"{cls.__module__}.{cls.__name__}",
        "installed_defaults": installed_defaults,
        "explicit_overrides": supported_kwargs,
        "dropped_unsupported_kwargs": dropped_kwargs,
        "preprocessing_only_params": {
            "max_prompt_length": cfg["dataset"]["max_prompt_length"],
        },
    }
    return supported_kwargs, audit_metadata


def create_grpo_config(
    cfg: dict[str, Any],
    output_dir: str | Path,
    config_cls: type[Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate GRPOConfig with supported kwargs and return (instance, audit_metadata)."""
    assert_trainable_config(cfg)
    cls = _resolve_grpo_config_class(config_cls)
    supported_kwargs, audit_metadata = build_grpo_config_kwargs(
        cfg=cfg,
        output_dir=output_dir,
        config_cls=cls,
    )
    instance = cls(**supported_kwargs)
    return instance, audit_metadata

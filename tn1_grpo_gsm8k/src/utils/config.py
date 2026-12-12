"""YAML configuration loading, inheritance merging, validation, and saving."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class ConfigValidationError(ValueError):
    """Raised when a configuration file is missing required fields or has invalid values."""


REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "experiment": ("name", "category", "evaluation_only", "seed", "deterministic"),
    "model": ("name", "control_model_name", "trust_remote_code", "use_cache"),
    "dataset": (
        "name",
        "subset",
        "train_split",
        "eval_split",
        "source_train_split",
        "validation_source_split",
        "validation_split_seed",
        "validation_size",
        "processed_files",
        "max_prompt_length",
        "prompt_template",
    ),
    "quantization": ("enabled", "bits", "quant_type", "use_double_quant", "compute_dtype"),
    "lora": ("enabled", "r", "lora_alpha", "lora_dropout", "target_modules", "bias", "task_type"),
    "precision": ("mode",),
    "training": (
        "algorithm",
        "learning_rate",
        "beta",
        "num_generations",
        "generation_batch_size",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "max_completion_length",
        "temperature",
        "max_steps",
        "save_steps",
        "trl_overrides",
    ),
    "rewards": (
        "accuracy_weight",
        "format_weight",
        "strict_format",
        "think_tag",
        "answer_tag",
        "modify_zero_advantage_rewards",
        "required_diagnostics",
    ),
    "evaluation": (
        "batch_size",
        "max_new_tokens",
        "save_raw_generations",
        "allow_test_for_selection",
        "extraction_modes",
        "metrics",
        "stages",
        "suites",
    ),
    "paths": (
        "data_dir",
        "raw_data_dir",
        "processed_data_dir",
        "manifests_dir",
        "outputs_dir",
        "logs_dir",
        "checkpoints_dir",
        "evaluations_dir",
        "figures_dir",
        "reports_dir",
        "use_colab_drive",
        "drive_mount_path",
        "colab_output_root",
    ),
}

VALID_PRECISION_MODES = {"fp16", "bf16", "fp32"}
VALID_QUANT_BITS = {4, 8}
REQUIRED_EVAL_SUITES = ("gsm8k_validation", "gsm8k_test", "math_500")
REQUIRED_EVAL_STAGES = ("during_training", "post_training")
REQUIRED_REWARD_DIAGNOSTICS = (
    "mean_accuracy_reward",
    "mean_format_reward",
    "mean_combined_reward",
    "group_reward_std",
    "zero_std_group_fraction",
    "valid_format_completion_rate",
)
REQUIRED_SUITE_KEYS = (
    "enabled",
    "role",
    "stage",
    "data_source",
    "source_dataset",
    "source_split",
    "processed_split",
    "processed_path",
    "max_samples",
    "metric_type",
    "num_samples_per_prompt",
    "do_sample",
    "temperature",
    "save_raw_completions",
    "extraction_modes",
)
FORBIDDEN_TRAINING_LEAK_KEYS = frozenset(
    {
        "evaluation",
        "suites",
        "gsm8k_test",
        "gsm8k_validation",
        "math_500",
        "eval_dataset",
        "do_eval",
        "eval_strategy",
    }
)


def _is_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """Return True if value is an int or float and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its top-level mapping."""
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Configuration root must be a mapping: {yaml_path}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating either input."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_raw_with_inheritance(
    path: Path,
    visited: set[Path] | None = None,
) -> dict[str, Any]:
    """Load a YAML config and recursively resolve any `inherits` chain."""
    resolved_path = path.resolve()
    seen = set() if visited is None else set(visited)
    if resolved_path in seen:
        raise ConfigValidationError(f"Cyclic config inheritance detected at: {resolved_path}")
    seen.add(resolved_path)

    raw = load_yaml(resolved_path)
    parent_ref = raw.pop("inherits", None)
    if parent_ref is None:
        return raw

    if not isinstance(parent_ref, str) or not parent_ref.strip():
        raise ConfigValidationError(f"Invalid 'inherits' value in {resolved_path}: {parent_ref!r}")

    parent_path = (resolved_path.parent / parent_ref).resolve()
    parent_cfg = _load_raw_with_inheritance(parent_path, seen)
    return deep_merge(parent_cfg, raw)


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate required sections, required keys, and parameter invariants."""
    if not isinstance(cfg, dict):
        raise ConfigValidationError("Configuration must be a dictionary.")

    for section, keys in REQUIRED_SECTIONS.items():
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ConfigValidationError(f"Missing or invalid required section: '{section}'")
        section_dict = cfg[section]
        for key in keys:
            if key not in section_dict:
                raise ConfigValidationError(f"Missing required field: '{section}.{key}'")

    experiment = cfg["experiment"]
    if not isinstance(experiment["name"], str) or not experiment["name"].strip():
        raise ConfigValidationError("'experiment.name' must be a non-empty string.")
    if not isinstance(experiment["category"], str) or not experiment["category"].strip():
        raise ConfigValidationError("'experiment.category' must be a non-empty string.")
    if not isinstance(experiment["evaluation_only"], bool):
        raise ConfigValidationError("'experiment.evaluation_only' must be a boolean.")
    if experiment["category"] == "control_evaluation" and not experiment["evaluation_only"]:
        raise ConfigValidationError(
            "'experiment.evaluation_only' must be true for 'control_evaluation' experiments."
        )
    if not _is_int(experiment["seed"]) or experiment["seed"] < 0:
        raise ConfigValidationError("'experiment.seed' must be a non-negative integer.")
    if not isinstance(experiment["deterministic"], bool):
        raise ConfigValidationError("'experiment.deterministic' must be a boolean.")

    model = cfg["model"]
    if not isinstance(model["name"], str) or not model["name"].strip():
        raise ConfigValidationError("'model.name' must be a non-empty string.")
    if not isinstance(model["control_model_name"], str) or not model["control_model_name"].strip():
        raise ConfigValidationError("'model.control_model_name' must be a non-empty string.")

    dataset = cfg["dataset"]
    if not isinstance(dataset["name"], str) or not dataset["name"].strip():
        raise ConfigValidationError("'dataset.name' must be a non-empty string.")
    if dataset["train_split"] == "test":
        raise ConfigValidationError("'dataset.train_split' must never be 'test'.")
    if dataset["source_train_split"] != "train":
        raise ConfigValidationError("'dataset.source_train_split' must be 'train'.")
    if dataset["validation_source_split"] != "train":
        raise ConfigValidationError(
            "'dataset.validation_source_split' must be 'train' (GSM8K has no official validation split)."
        )
    if not _is_int(dataset["validation_split_seed"]) or dataset["validation_split_seed"] < 0:
        raise ConfigValidationError("'dataset.validation_split_seed' must be a non-negative integer.")
    if not _is_int(dataset["validation_size"]) or dataset["validation_size"] <= 0:
        raise ConfigValidationError("'dataset.validation_size' must be a positive integer.")
    processed_files = dataset["processed_files"]
    if not isinstance(processed_files, dict):
        raise ConfigValidationError("'dataset.processed_files' must be a mapping.")
    for split_key in ("train", "validation", "test"):
        if not isinstance(processed_files.get(split_key), str) or not processed_files[split_key].strip():
            raise ConfigValidationError(
                f"'dataset.processed_files.{split_key}' must be a non-empty path string."
            )
    if not _is_int(dataset["max_prompt_length"]) or dataset["max_prompt_length"] <= 0:
        raise ConfigValidationError("'dataset.max_prompt_length' must be a positive integer.")
    if dataset.get("train_samples") is not None:
        if not _is_int(dataset["train_samples"]) or dataset["train_samples"] <= 0:
            raise ConfigValidationError("'dataset.train_samples' must be null or a positive integer.")

    quantization = cfg["quantization"]
    if not isinstance(quantization["enabled"], bool):
        raise ConfigValidationError("'quantization.enabled' must be a boolean.")
    if quantization["enabled"]:
        if not _is_int(quantization["bits"]) or quantization["bits"] not in VALID_QUANT_BITS:
            raise ConfigValidationError(
                f"'quantization.bits' must be one of {sorted(VALID_QUANT_BITS)}."
            )

    lora = cfg["lora"]
    if not isinstance(lora["enabled"], bool):
        raise ConfigValidationError("'lora.enabled' must be a boolean.")
    if lora["enabled"]:
        if not _is_int(lora["r"]) or lora["r"] <= 0:
            raise ConfigValidationError("'lora.r' must be a positive integer.")
        if not _is_int(lora["lora_alpha"]) or lora["lora_alpha"] <= 0:
            raise ConfigValidationError("'lora.lora_alpha' must be a positive integer.")
        if not _is_number(lora["lora_dropout"]) or not (0.0 <= lora["lora_dropout"] < 1.0):
            raise ConfigValidationError("'lora.lora_dropout' must be in [0.0, 1.0).")

    precision = cfg["precision"]
    if precision["mode"] not in VALID_PRECISION_MODES:
        raise ConfigValidationError(
            f"'precision.mode' must be one of {sorted(VALID_PRECISION_MODES)}."
        )

    training = cfg["training"]
    if "max_prompt_length" in training:
        raise ConfigValidationError(
            "'max_prompt_length' belongs under 'dataset', not 'training', "
            "and must not be passed to GRPOConfig."
        )
    leaked_keys = sorted(FORBIDDEN_TRAINING_LEAK_KEYS.intersection(training.keys()))
    if leaked_keys:
        raise ConfigValidationError(
            f"Evaluation settings must not leak into 'training': {leaked_keys}"
        )
    if not _is_number(training["learning_rate"]) or training["learning_rate"] <= 0:
        raise ConfigValidationError("'training.learning_rate' must be > 0.")
    if not _is_number(training["beta"]) or training["beta"] < 0:
        raise ConfigValidationError("'training.beta' must be >= 0.")
    if not _is_int(training["num_generations"]) or training["num_generations"] < 2:
        raise ConfigValidationError("'training.num_generations' must be an integer >= 2.")
    if not _is_int(training["generation_batch_size"]) or (
        training["generation_batch_size"] < training["num_generations"]
    ):
        raise ConfigValidationError(
            "'training.generation_batch_size' must be >= 'training.num_generations'."
        )
    if training["generation_batch_size"] % training["num_generations"] != 0:
        raise ConfigValidationError(
            "'training.generation_batch_size' must be divisible by 'training.num_generations'."
        )
    if not _is_int(training["per_device_train_batch_size"]) or (
        training["per_device_train_batch_size"] <= 0
    ):
        raise ConfigValidationError("'training.per_device_train_batch_size' must be > 0.")
    if not _is_int(training["gradient_accumulation_steps"]) or (
        training["gradient_accumulation_steps"] <= 0
    ):
        raise ConfigValidationError("'training.gradient_accumulation_steps' must be > 0.")
    if not _is_int(training["max_completion_length"]) or training["max_completion_length"] <= 0:
        raise ConfigValidationError("'training.max_completion_length' must be > 0.")
    if not _is_number(training["temperature"]) or training["temperature"] <= 0:
        raise ConfigValidationError("'training.temperature' must be > 0.")
    if not _is_int(training["max_steps"]) or training["max_steps"] < 0:
        raise ConfigValidationError("'training.max_steps' must be >= 0.")
    if experiment["evaluation_only"] and training["max_steps"] != 0:
        raise ConfigValidationError(
            "'training.max_steps' must be 0 when 'experiment.evaluation_only' is true."
        )
    if not _is_int(training["save_steps"]) or training["save_steps"] <= 0:
        raise ConfigValidationError("'training.save_steps' must be > 0.")
    resume_ckpt = training.get("resume_from_checkpoint")
    if resume_ckpt is not None and (not isinstance(resume_ckpt, str) or not resume_ckpt.strip()):
        raise ConfigValidationError(
            "'training.resume_from_checkpoint' must be null or a non-empty string."
        )
    if not isinstance(training["trl_overrides"], dict):
        raise ConfigValidationError("'training.trl_overrides' must be a mapping.")
    if "max_prompt_length" in training["trl_overrides"]:
        raise ConfigValidationError(
            "'max_prompt_length' must not be placed in 'training.trl_overrides'."
        )
    leaked_override_keys = sorted(
        FORBIDDEN_TRAINING_LEAK_KEYS.intersection(training["trl_overrides"].keys())
    )
    if leaked_override_keys:
        raise ConfigValidationError(
            f"Evaluation settings must not leak into 'training.trl_overrides': {leaked_override_keys}"
        )

    rewards = cfg["rewards"]
    if not _is_number(rewards["accuracy_weight"]) or rewards["accuracy_weight"] < 0:
        raise ConfigValidationError("'rewards.accuracy_weight' must be >= 0.")
    if not _is_number(rewards["format_weight"]) or rewards["format_weight"] < 0:
        raise ConfigValidationError("'rewards.format_weight' must be >= 0.")
    if training["max_steps"] > 0 and (rewards["accuracy_weight"] + rewards["format_weight"]) <= 0:
        raise ConfigValidationError(
            "At least one of 'rewards.accuracy_weight' or 'rewards.format_weight' must be > 0 "
            "when 'training.max_steps' > 0."
        )
    if not isinstance(rewards["strict_format"], bool):
        raise ConfigValidationError("'rewards.strict_format' must be a boolean.")
    if not isinstance(rewards["think_tag"], str) or not rewards["think_tag"].strip():
        raise ConfigValidationError("'rewards.think_tag' must be a non-empty string.")
    if not isinstance(rewards["answer_tag"], str) or not rewards["answer_tag"].strip():
        raise ConfigValidationError("'rewards.answer_tag' must be a non-empty string.")
    if rewards["modify_zero_advantage_rewards"] is not False:
        raise ConfigValidationError(
            "'rewards.modify_zero_advantage_rewards' must be false; never artificially alter rewards."
        )
    diagnostics = rewards["required_diagnostics"]
    if not isinstance(diagnostics, list):
        raise ConfigValidationError("'rewards.required_diagnostics' must be a list.")
    missing_diagnostics = [d for d in REQUIRED_REWARD_DIAGNOSTICS if d not in diagnostics]
    if missing_diagnostics:
        raise ConfigValidationError(
            f"'rewards.required_diagnostics' is missing mandatory metrics: {missing_diagnostics}"
        )

    evaluation = cfg["evaluation"]
    if not _is_int(evaluation["batch_size"]) or evaluation["batch_size"] <= 0:
        raise ConfigValidationError("'evaluation.batch_size' must be > 0.")
    if not _is_int(evaluation["max_new_tokens"]) or evaluation["max_new_tokens"] <= 0:
        raise ConfigValidationError("'evaluation.max_new_tokens' must be > 0.")
    if evaluation["allow_test_for_selection"] is not False:
        raise ConfigValidationError(
            "'evaluation.allow_test_for_selection' must be false to prevent test-set leakage."
        )
    if not isinstance(evaluation["extraction_modes"], list) or not evaluation["extraction_modes"]:
        raise ConfigValidationError("'evaluation.extraction_modes' must be a non-empty list.")
    if not isinstance(evaluation["metrics"], list) or not evaluation["metrics"]:
        raise ConfigValidationError("'evaluation.metrics' must be a non-empty list.")

    stages = evaluation["stages"]
    if not isinstance(stages, dict):
        raise ConfigValidationError("'evaluation.stages' must be a mapping.")
    for stage_name in REQUIRED_EVAL_STAGES:
        if stage_name not in stages or not isinstance(stages[stage_name], dict):
            raise ConfigValidationError(f"Missing required evaluation stage: '{stage_name}'")
        if not isinstance(stages[stage_name].get("allowed_suites"), list):
            raise ConfigValidationError(
                f"'evaluation.stages.{stage_name}.allowed_suites' must be a list."
            )
    during_allowed = stages["during_training"]["allowed_suites"]
    if set(during_allowed) != {"gsm8k_validation"}:
        raise ConfigValidationError(
            "'evaluation.stages.during_training.allowed_suites' must permit only ['gsm8k_validation']."
        )
    post_allowed = stages["post_training"]["allowed_suites"]
    if "gsm8k_test" not in post_allowed or "gsm8k_validation" in post_allowed:
        raise ConfigValidationError(
            "'evaluation.stages.post_training.allowed_suites' must include 'gsm8k_test' "
            "and must not treat 'gsm8k_validation' as a post-training test split."
        )

    suites = evaluation["suites"]
    if not isinstance(suites, dict):
        raise ConfigValidationError("'evaluation.suites' must be a mapping.")
    for suite_name in REQUIRED_EVAL_SUITES:
        if suite_name not in suites or not isinstance(suites[suite_name], dict):
            raise ConfigValidationError(f"Missing required evaluation suite: '{suite_name}'")
        suite = suites[suite_name]
        for key in REQUIRED_SUITE_KEYS:
            if key not in suite:
                raise ConfigValidationError(
                    f"Missing required field in evaluation suite '{suite_name}': '{key}'"
                )
        if not isinstance(suite["enabled"], bool):
            raise ConfigValidationError(f"'evaluation.suites.{suite_name}.enabled' must be a boolean.")
        if suite["max_samples"] is not None:
            if not _is_int(suite["max_samples"]) or suite["max_samples"] <= 0:
                raise ConfigValidationError(
                    f"'evaluation.suites.{suite_name}.max_samples' must be null or > 0."
                )
        if not _is_int(suite["num_samples_per_prompt"]) or suite["num_samples_per_prompt"] <= 0:
            raise ConfigValidationError(
                f"'evaluation.suites.{suite_name}.num_samples_per_prompt' must be > 0."
            )
        if not isinstance(suite["do_sample"], bool):
            raise ConfigValidationError(
                f"'evaluation.suites.{suite_name}.do_sample' must be a boolean."
            )
        if not _is_number(suite["temperature"]) or suite["temperature"] < 0:
            raise ConfigValidationError(
                f"'evaluation.suites.{suite_name}.temperature' must be >= 0."
            )
        if suite["save_raw_completions"] is not True:
            raise ConfigValidationError(
                f"'evaluation.suites.{suite_name}.save_raw_completions' must be true."
            )

    val_suite = suites["gsm8k_validation"]
    if val_suite["role"] != "validation" or val_suite["stage"] != "during_training":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_validation' must have role='validation' and stage='during_training'."
        )
    if val_suite["data_source"] != "processed_local":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_validation.data_source' must be 'processed_local' "
            "(never load split='validation' directly from Hugging Face GSM8K)."
        )
    if val_suite["source_dataset"] != "openai/gsm8k" or val_suite["source_split"] != "train":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_validation' must derive from source_dataset='openai/gsm8k' and source_split='train'."
        )
    if val_suite["processed_split"] != "validation":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_validation.processed_split' must be 'validation'."
        )
    if not isinstance(val_suite["processed_path"], str) or not val_suite["processed_path"].strip():
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_validation.processed_path' must be a non-empty local path."
        )

    test_suite = suites["gsm8k_test"]
    if test_suite["role"] != "final_test" or test_suite["stage"] != "post_training":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test' must have role='final_test' and stage='post_training'."
        )
    if test_suite["source_split"] != "test" or test_suite["processed_split"] != "test":
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test' must have source_split='test' and processed_split='test'."
        )
    if test_suite["do_sample"] is not False or test_suite["temperature"] != 0.0:
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test' must use greedy decoding (do_sample=false, temperature=0.0)."
        )
    if test_suite["num_samples_per_prompt"] != 1:
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test' must use pass@1 (num_samples_per_prompt=1)."
        )
    if "strict" not in test_suite["extraction_modes"] or "lenient" not in test_suite["extraction_modes"]:
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test.extraction_modes' must include 'strict' and 'lenient'."
        )
    if test_suite["enabled"] and test_suite["max_samples"] is not None and test_suite["max_samples"] < 1319:
        raise ConfigValidationError(
            "'evaluation.suites.gsm8k_test.max_samples' must not truncate the official 1,319 test set when enabled."
        )

    math_suite = suites["math_500"]
    if math_suite["role"] != "ood_test" or math_suite["stage"] != "post_training":
        raise ConfigValidationError(
            "'evaluation.suites.math_500' must have role='ood_test' and stage='post_training'."
        )
    if math_suite.get("verify_source_before_eval") is not True:
        raise ConfigValidationError(
            "'evaluation.suites.math_500.verify_source_before_eval' must be true."
        )
    if math_suite["do_sample"] is not False or math_suite["temperature"] != 0.0:
        raise ConfigValidationError(
            "'evaluation.suites.math_500' must use greedy decoding (do_sample=false, temperature=0.0)."
        )
    if math_suite["num_samples_per_prompt"] != 1:
        raise ConfigValidationError(
            "'evaluation.suites.math_500' must use pass@1 (num_samples_per_prompt=1)."
        )
    if math_suite["max_samples"] is not None and math_suite["max_samples"] > 500:
        raise ConfigValidationError(
            "'evaluation.suites.math_500.max_samples' must be <= 500."
        )


def get_allowed_eval_suites(cfg: dict[str, Any], stage: str) -> list[str]:
    """Return enabled evaluation suite names permitted for the given execution stage."""
    if stage not in REQUIRED_EVAL_STAGES:
        raise ConfigValidationError(
            f"Unknown evaluation stage '{stage}'. Must be one of {REQUIRED_EVAL_STAGES}."
        )
    allowed = cfg["evaluation"]["stages"][stage]["allowed_suites"]
    suites = cfg["evaluation"]["suites"]
    return [name for name in allowed if suites.get(name, {}).get("enabled", False)]


def enforce_eval_stage_guard(
    cfg: dict[str, Any],
    stage: str,
    requested_suites: list[str] | None = None,
    *,
    for_selection: bool = False,
    math_500_verified: bool = False,
) -> list[str]:
    """Enforce evaluation stage isolation, data-source safety, and test-selection rules."""
    if stage not in REQUIRED_EVAL_STAGES:
        raise ConfigValidationError(
            f"Unknown evaluation stage '{stage}'. Must be one of {REQUIRED_EVAL_STAGES}."
        )

    allowed_in_stage = cfg["evaluation"]["stages"][stage]["allowed_suites"]
    enabled_in_stage = get_allowed_eval_suites(cfg, stage)
    suites = cfg["evaluation"]["suites"]

    if requested_suites is not None:
        disallowed = [name for name in requested_suites if name not in allowed_in_stage]
        if disallowed:
            raise ConfigValidationError(
                f"Suites {disallowed} are not permitted in evaluation stage '{stage}'. "
                f"Allowed suites: {allowed_in_stage}"
            )
        selected = [name for name in requested_suites if suites.get(name, {}).get("enabled", False)]
    else:
        selected = enabled_in_stage

    if stage == "during_training":
        if "gsm8k_validation" in selected:
            val_suite = suites["gsm8k_validation"]
            if val_suite["data_source"] != "processed_local" or val_suite["source_split"] != "train":
                raise ConfigValidationError(
                    "During training, 'gsm8k_validation' must read from processed_local JSONL "
                    "derived from source_split='train'."
                )
        return selected

    # stage == "post_training"
    if for_selection:
        raise ConfigValidationError(
            "Post-training test suites ('gsm8k_test', 'math_500') must never be used for "
            "checkpoint selection, hyperparameter tuning, or reward selection."
        )
    if "math_500" in selected:
        math_suite = suites["math_500"]
        if math_suite.get("verify_source_before_eval", True) and not math_500_verified:
            raise ConfigValidationError(
                "'math_500' cannot be evaluated until its dataset source and schema are verified "
                "(pass math_500_verified=True / --math-500-verified)."
            )
    return selected


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, resolve inheritance, merge optional overrides, and validate a YAML config."""
    cfg = _load_raw_with_inheritance(Path(path))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def list_ablations(ablations_path: str | Path) -> list[str]:
    """Return available ablation preset names defined in an ablations YAML file."""
    raw = load_yaml(ablations_path)
    ablations = raw.get("ablations", {})
    if not isinstance(ablations, dict):
        raise ConfigValidationError(f"'ablations' must be a mapping in {ablations_path}")
    return list(ablations.keys())


def load_ablation_config(
    ablations_path: str | Path,
    ablation_name: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a named ablation preset merged onto its declared base_config."""
    ablation_file = Path(ablations_path).resolve()
    raw = load_yaml(ablation_file)
    base_ref = raw.get("base_config", "base.yaml")
    ablations = raw.get("ablations", {})
    if ablation_name not in ablations:
        available = ", ".join(sorted(ablations.keys()))
        raise ConfigValidationError(
            f"Unknown ablation '{ablation_name}'. Available presets: {available}"
        )

    base_path = (ablation_file.parent / base_ref).resolve()
    base_cfg = _load_raw_with_inheritance(base_path)
    merged = deep_merge(base_cfg, ablations[ablation_name])
    if overrides:
        merged = deep_merge(merged, overrides)
    validate_config(merged)
    return merged


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Persist a resolved configuration dictionary as YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, default_flow_style=False)
    return out_path

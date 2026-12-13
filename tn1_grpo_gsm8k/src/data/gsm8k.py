"""GSM8K dataset loading, deterministic splitting, parsing, and manifest generation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping

from src.prompts.r1_zero import check_prompt_length, format_prompt_from_config
from src.rewards.parsing import normalize_numeric_answer
from src.utils.paths import resolve_project_paths
from src.utils.run_io import save_json


EXPECTED_GSM8K_COUNTS = {
    "original_train": 7473,
    "validation": 200,
    "rl_train": 7273,
    "test": 1319,
}


class DataValidationError(ValueError):
    """Raised when a dataset record, delimiter, split, or prompt length violates constraints."""


def make_gsm8k_sample_id(
    repo_id: str,
    subset: str,
    source_split: str,
    source_index: int,
) -> str:
    """Build a deterministic sample identifier from stable source metadata."""
    if isinstance(source_index, bool) or not isinstance(source_index, int) or source_index < 0:
        raise DataValidationError(f"source_index must be a non-negative integer, got {source_index!r}")
    clean_repo = repo_id.strip().replace("/", "_")
    clean_subset = subset.strip()
    clean_split = source_split.strip()
    return f"{clean_repo}::{clean_subset}::{clean_split}::{source_index:05d}"


def extract_gsm8k_ground_truth(raw_answer: str) -> tuple[str, str]:
    """Extract and validate the final ground-truth answer after `####` in GSM8K."""
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise DataValidationError("GSM8K answer must be a non-empty string.")

    delimiter_count = raw_answer.count("####")
    if delimiter_count == 0:
        raise DataValidationError("GSM8K answer is missing required '####' delimiter.")
    if delimiter_count > 1:
        raise DataValidationError("GSM8K answer contains multiple '####' delimiters.")

    _, suffix = raw_answer.split("####", maxsplit=1)
    raw_extracted = suffix.strip()
    if not raw_extracted:
        raise DataValidationError("GSM8K answer has empty text after '####' delimiter.")

    normalized = normalize_numeric_answer(raw_extracted)
    if normalized is None:
        raise DataValidationError(
            f"GSM8K final answer after '####' is not a valid number: {raw_extracted!r}"
        )
    return raw_extracted, normalized


def parse_gsm8k_record(
    record: Mapping[str, Any],
    *,
    repo_id: str,
    subset: str,
    source_split: str,
    source_index: int,
    cfg: dict[str, Any],
    tokenizer: Any | None = None,
    prefill_think: bool = False,
) -> dict[str, Any]:
    """Parse and validate one raw GSM8K record without exposing solution/ground truth in prompt."""
    if not isinstance(record, Mapping):
        raise DataValidationError(f"Record at index {source_index} must be a mapping.")

    question = record.get("question")
    raw_answer = record.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise DataValidationError(f"Missing or empty 'question' at {source_split}[{source_index}].")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise DataValidationError(f"Missing or empty 'answer' at {source_split}[{source_index}].")

    ground_truth_raw, ground_truth_norm = extract_gsm8k_ground_truth(raw_answer)
    prompt = format_prompt_from_config(question, cfg, prefill_think=prefill_think)
    length_info = check_prompt_length(
        prompt,
        max_prompt_length=cfg["dataset"]["max_prompt_length"],
        tokenizer=tokenizer,
    )

    sample_id = make_gsm8k_sample_id(repo_id, subset, source_split, source_index)
    return {
        "sample_id": sample_id,
        "dataset": repo_id,
        "subset": subset,
        "source_split": source_split,
        "processed_split": source_split,
        "source_index": source_index,
        "question": question,
        "raw_answer": raw_answer,
        "ground_truth": ground_truth_raw,
        "ground_truth_normalized": ground_truth_norm,
        "prompt": prompt,
        "prompt_char_length": length_info["char_length"],
        "prompt_word_count": length_info["word_count"],
        "prompt_token_count": length_info["token_count"],
        "exceeds_max_prompt_length": length_info["exceeds_max_prompt_length"],
    }


def split_gsm8k_train_records(
    train_records: list[dict[str, Any]],
    *,
    validation_size: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split official train records into RL train and validation."""
    if isinstance(validation_size, bool) or not isinstance(validation_size, int) or validation_size <= 0:
        raise DataValidationError(f"validation_size must be a positive integer, got {validation_size!r}")
    if len(train_records) <= validation_size:
        raise DataValidationError(
            f"Cannot carve {validation_size} validation samples from {len(train_records)} train records."
        )

    rng = random.Random(seed)
    val_indices = set(rng.sample(range(len(train_records)), validation_size))

    rl_train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for idx, rec in enumerate(train_records):
        copy_rec = dict(rec)
        if idx in val_indices:
            copy_rec["processed_split"] = "validation"
            validation.append(copy_rec)
        else:
            copy_rec["processed_split"] = "train"
            rl_train.append(copy_rec)

    return rl_train, validation


def validate_split_integrity(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero duplicate IDs, zero split overlap, and proper source split provenance."""
    splits = {
        "train": train_records,
        "validation": val_records,
        "test": test_records,
    }
    id_sets: dict[str, set[str]] = {}
    for split_name, records in splits.items():
        ids = [r["sample_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise DataValidationError(f"Duplicate sample_id values detected in '{split_name}' split.")
        id_sets[split_name] = set(ids)

    if id_sets["train"] & id_sets["validation"]:
        raise DataValidationError("Overlap detected between 'train' and 'validation' sample IDs.")
    if id_sets["train"] & id_sets["test"]:
        raise DataValidationError("Overlap detected between 'train' and 'test' sample IDs.")
    if id_sets["validation"] & id_sets["test"]:
        raise DataValidationError("Overlap detected between 'validation' and 'test' sample IDs.")

    for rec in train_records:
        if rec["source_split"] != "train":
            raise DataValidationError(f"Train split contains non-train source record: {rec['sample_id']}")
    for rec in val_records:
        if rec["source_split"] != "train":
            raise DataValidationError(
                f"Validation split must derive from source_split='train', got {rec['source_split']!r}"
            )
    for rec in test_records:
        if rec["source_split"] != "test":
            raise DataValidationError(f"Test split contains non-test source record: {rec['sample_id']}")

    return {
        "duplicate_ids_found": False,
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
        "validation_sourced_exclusively_from_train": True,
        "passed": True,
    }


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """Write a sequence of records to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
    return out_path


def load_hf_gsm8k(
    repo_id: str = "openai/gsm8k",
    subset: str = "main",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Lazily load `openai/gsm8k` train/test splits and available HF metadata."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' library is required to download GSM8K. "
            "Install requirements or pass synthetic records for offline testing."
        ) from exc

    dataset_dict = load_dataset(repo_id, subset)
    if "train" not in dataset_dict or "test" not in dataset_dict:
        raise DataValidationError(
            f"Expected 'train' and 'test' splits in {repo_id}/{subset}, got {list(dataset_dict.keys())}"
        )

    train_split = dataset_dict["train"]
    test_split = dataset_dict["test"]
    info = getattr(train_split, "info", None)
    version = getattr(info, "version", None)

    source_metadata = {
        "repository": repo_id,
        "configuration": subset,
        "train_fingerprint": getattr(train_split, "_fingerprint", None) or "unavailable",
        "test_fingerprint": getattr(test_split, "_fingerprint", None) or "unavailable",
        "dataset_version": str(version) if version is not None else "unavailable",
        "license": getattr(info, "license", None) or "unavailable",
        "source_revision": getattr(info, "download_checksums", None) and "recorded_checksums" or "unavailable",
    }

    return [dict(row) for row in train_split], [dict(row) for row in test_split], source_metadata


def load_hf_tokenizer(model_name: str, *, trust_remote_code: bool = False) -> Any:
    """Lazily load only the Hugging Face tokenizer (never model weights)."""
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'transformers' library is required to load the tokenizer."
        ) from exc
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)


def _percentile(sorted_values: list[int], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] on sorted integer values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    frac = pos - lower
    return round(sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac, 2)


def _verify_prompt_and_ground_truth_integrity(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify question preservation, zero prompt answer leakage, and valid normalized ground truth."""
    for rec in records:
        question = rec["question"].strip()
        if question not in rec["prompt"]:
            raise DataValidationError(
                f"Question text missing from prompt for {rec['sample_id']} (possible silent truncation)."
            )
        if "####" in rec["prompt"] or rec["raw_answer"] in rec["prompt"]:
            raise DataValidationError(
                f"Ground-truth answer or solution leaked into prompt for {rec['sample_id']}."
            )
        if not rec.get("ground_truth_normalized"):
            raise DataValidationError(
                f"Missing normalized ground truth for {rec['sample_id']}."
            )
    return {
        "checked_records": len(records),
        "question_preserved_in_prompt": True,
        "no_answer_or_solution_in_prompt": True,
        "all_ground_truths_normalized": True,
        "passed": True,
    }


def _compute_split_stats(
    records: list[dict[str, Any]],
    *,
    top_k_longest: int = 5,
) -> dict[str, Any]:
    """Compute summary statistics and longest-prompt inspection for a processed split."""
    if not records:
        return {
            "count": 0,
            "prompt_char_min": 0,
            "prompt_char_max": 0,
            "prompt_char_mean": 0.0,
            "prompt_token_max": None,
            "prompt_token_stats": None,
            "exceeds_max_prompt_length_count": 0,
            "longest_prompts": [],
        }

    char_lengths = [r["prompt_char_length"] for r in records]
    token_counts = sorted(
        int(r["prompt_token_count"])
        for r in records
        if r["prompt_token_count"] is not None
    )
    exceeds_count = sum(1 for r in records if r["exceeds_max_prompt_length"])

    prompt_token_stats: dict[str, float | int] | None = None
    if token_counts:
        prompt_token_stats = {
            "min": token_counts[0],
            "mean": round(sum(token_counts) / len(token_counts), 2),
            "median": _percentile(token_counts, 50.0),
            "p95": _percentile(token_counts, 95.0),
            "p99": _percentile(token_counts, 99.0),
            "max": token_counts[-1],
        }

    ranked = sorted(
        records,
        key=lambda r: (
            r["prompt_token_count"] if r["prompt_token_count"] is not None else -1,
            r["prompt_char_length"],
        ),
        reverse=True,
    )[:top_k_longest]
    longest_prompts = [
        {
            "sample_id": r["sample_id"],
            "source_index": r["source_index"],
            "prompt_token_count": r["prompt_token_count"],
            "prompt_char_length": r["prompt_char_length"],
            "question_preview": r["question"][:120],
        }
        for r in ranked
    ]

    return {
        "count": len(records),
        "prompt_char_min": min(char_lengths),
        "prompt_char_max": max(char_lengths),
        "prompt_char_mean": round(sum(char_lengths) / len(char_lengths), 2),
        "prompt_token_max": token_counts[-1] if token_counts else None,
        "prompt_token_stats": prompt_token_stats,
        "exceeds_max_prompt_length_count": exceeds_count,
        "longest_prompts": longest_prompts,
    }


def prepare_gsm8k_splits(
    cfg: dict[str, Any],
    *,
    raw_train: Iterable[Mapping[str, Any]] | None = None,
    raw_test: Iterable[Mapping[str, Any]] | None = None,
    source_metadata: dict[str, Any] | None = None,
    repo_root: str | Path | None = None,
    tokenizer: Any | None = None,
    tokenizer_name: str | None = None,
    prefill_think: bool = False,
    on_prompt_exceed: str = "error",
) -> dict[str, Any]:
    """Prepare processed GSM8K train/validation/test JSONL files and manifests."""
    if on_prompt_exceed not in {"error", "filter"}:
        raise ValueError(f"on_prompt_exceed must be 'error' or 'filter', got {on_prompt_exceed!r}")

    dataset_cfg = cfg["dataset"]
    repo_id = dataset_cfg["name"]
    subset = dataset_cfg["subset"]
    val_size = dataset_cfg["validation_size"]
    split_seed = dataset_cfg["validation_split_seed"]

    if raw_train is None or raw_test is None:
        loaded_train, loaded_test, loaded_meta = load_hf_gsm8k(repo_id=repo_id, subset=subset)
        raw_train_list = loaded_train
        raw_test_list = loaded_test
        meta = source_metadata if source_metadata is not None else loaded_meta
    else:
        raw_train_list = [dict(r) for r in raw_train]
        raw_test_list = [dict(r) for r in raw_test]
        meta = (
            source_metadata
            if source_metadata is not None
            else {
                "repository": repo_id,
                "configuration": subset,
                "train_fingerprint": "unavailable",
                "test_fingerprint": "unavailable",
                "dataset_version": "unavailable",
                "license": "unavailable",
                "source_revision": "unavailable",
            }
        )

    parsed_train_all = [
        parse_gsm8k_record(
            row,
            repo_id=repo_id,
            subset=subset,
            source_split="train",
            source_index=idx,
            cfg=cfg,
            tokenizer=tokenizer,
            prefill_think=prefill_think,
        )
        for idx, row in enumerate(raw_train_list)
    ]
    parsed_test_all = [
        parse_gsm8k_record(
            row,
            repo_id=repo_id,
            subset=subset,
            source_split="test",
            source_index=idx,
            cfg=cfg,
            tokenizer=tokenizer,
            prefill_think=prefill_think,
        )
        for idx, row in enumerate(raw_test_list)
    ]

    rl_train, validation = split_gsm8k_train_records(
        parsed_train_all,
        validation_size=val_size,
        seed=split_seed,
    )

    filtered_over_limit: list[str] = []
    val_over_limit: list[str] = []
    test_over_limit: list[str] = []
    if tokenizer is not None:
        over_rl_train = [r for r in rl_train if r["exceeds_max_prompt_length"]]
        over_val = [r for r in validation if r["exceeds_max_prompt_length"]]
        over_test = [r for r in parsed_test_all if r["exceeds_max_prompt_length"]]
        val_over_limit = [r["sample_id"] for r in over_val]
        test_over_limit = [r["sample_id"] for r in over_test]

        if on_prompt_exceed == "error" and (over_rl_train or over_val or over_test):
            raise DataValidationError(
                f"Prompts exceed max_prompt_length={dataset_cfg['max_prompt_length']}: "
                f"train={len(over_rl_train)}, validation={len(over_val)}, test={len(over_test)}"
            )
        if on_prompt_exceed == "filter":
            # Filter ONLY rl_train; never mutate validation or the official test split.
            filtered_over_limit = [r["sample_id"] for r in over_rl_train]
            rl_train = [r for r in rl_train if not r["exceeds_max_prompt_length"]]

    integrity = validate_split_integrity(rl_train, validation, parsed_test_all)
    prompt_and_gt_checks = {
        "train": _verify_prompt_and_ground_truth_integrity(rl_train),
        "validation": _verify_prompt_and_ground_truth_integrity(validation),
        "test": _verify_prompt_and_ground_truth_integrity(parsed_test_all),
    }

    paths = resolve_project_paths(cfg, repo_root=repo_root)
    train_path = write_jsonl(rl_train, paths["processed_train_file"])
    val_path = write_jsonl(validation, paths["processed_validation_file"])
    test_path = write_jsonl(parsed_test_all, paths["processed_test_file"])

    resolved_tokenizer_name = (
        tokenizer_name
        if tokenizer_name is not None
        else ("custom_tokenizer" if tokenizer is not None else "not_loaded")
    )

    timestamp_utc = datetime.now(timezone.utc).isoformat()
    manifest = {
        "dataset_repository": repo_id,
        "configuration": subset,
        "source_metadata": meta,
        "preparation_timestamp_utc": timestamp_utc,
        "random_seed": split_seed,
        "split_strategy": (
            f"random.Random({split_seed}).sample(range(len(train)), {val_size}) "
            "from official train split; official test split untouched"
        ),
        "original_split_counts": {
            "train": len(raw_train_list),
            "test": len(raw_test_list),
        },
        "final_split_counts": {
            "train": len(rl_train),
            "validation": len(validation),
            "test": len(parsed_test_all),
        },
        "expected_reference_counts": EXPECTED_GSM8K_COUNTS,
        "sample_id_strategy": "{repo_id_underscore}::{subset}::{source_split}::{source_index:05d}",
        "field_mapping": {
            "question": "question",
            "answer": "raw_answer",
            "final_answer_after_delimiter": "ground_truth",
            "normalized_answer": "ground_truth_normalized",
            "model_prompt": "prompt",
        },
        "prompt_template": dataset_cfg["prompt_template"],
        "tokenizer_name": resolved_tokenizer_name,
        "max_prompt_length": dataset_cfg["max_prompt_length"],
        "prefill_think": prefill_think,
        "filtered_over_limit_sample_ids": filtered_over_limit,
        "validation_over_limit_sample_ids": val_over_limit,
        "test_over_limit_sample_ids": test_over_limit,
        "split_integrity_checks": integrity,
        "ground_truth_and_prompt_checks": prompt_and_gt_checks,
        "output_files": {
            "train": str(train_path),
            "validation": str(val_path),
            "test": str(test_path),
        },
    }

    statistics = {
        "preparation_timestamp_utc": timestamp_utc,
        "tokenizer_name": resolved_tokenizer_name,
        "max_prompt_length": dataset_cfg["max_prompt_length"],
        "filtered_over_limit_sample_ids": filtered_over_limit,
        "validation_over_limit_sample_ids": val_over_limit,
        "test_over_limit_sample_ids": test_over_limit,
        "splits": {
            "train": _compute_split_stats(rl_train),
            "validation": _compute_split_stats(validation),
            "test": _compute_split_stats(parsed_test_all),
        },
    }

    manifest_path = save_json(manifest, paths["manifests_dir"] / "gsm8k_split_manifest.json")
    stats_path = save_json(statistics, paths["manifests_dir"] / "gsm8k_dataset_statistics.json")

    return {
        "train_path": train_path,
        "validation_path": val_path,
        "test_path": test_path,
        "manifest_path": manifest_path,
        "statistics_path": stats_path,
        "manifest": manifest,
        "statistics": statistics,
    }


def render_verification_report(
    result: dict[str, Any],
    *,
    pytest_summary: str | None = None,
) -> str:
    """Render P2.5 real dataset verification markdown report from actual preparation output."""
    manifest = result["manifest"]
    stats = result["statistics"]
    orig = manifest["original_split_counts"]
    final = manifest["final_split_counts"]
    integrity = manifest["split_integrity_checks"]
    meta = manifest["source_metadata"]

    lines = [
        "# P2.5 Real GSM8K Dataset Verification & Tokenizer Audit",
        "",
        f"**Prepared UTC:** {manifest['preparation_timestamp_utc']}  ",
        f"**Dataset:** `{manifest['dataset_repository']}` (`{manifest['configuration']}`)  ",
        f"**Tokenizer:** `{manifest['tokenizer_name']}`  ",
        f"**Max Prompt Length:** `{manifest['max_prompt_length']}`  ",
        "",
        "## 1. Actual Downloaded & Processed Split Counts",
        "",
        "| Split | Count |",
        "| :--- | :---: |",
        f"| Original `train` | {orig['train']} |",
        f"| RL `train` | {final['train']} |",
        f"| `validation` (seed={manifest['random_seed']}) | {final['validation']} |",
        f"| Official `test` (untouched) | {final['test']} |",
        "",
        "## 2. Sample ID & Ground-Truth Integrity",
        "",
        f"- Duplicate IDs found: `{integrity['duplicate_ids_found']}`",
        f"- Train/Val/Test overlaps: `{integrity['train_val_overlap']}` / `{integrity['train_test_overlap']}` / `{integrity['val_test_overlap']}`",
        f"- Validation sourced exclusively from `train`: `{integrity['validation_sourced_exclusively_from_train']}`",
        f"- Prompt & ground-truth checks passed: `{all(v['passed'] for v in manifest['ground_truth_and_prompt_checks'].values())}`",
        "",
        "## 3. Tokenizer-Exact Prompt Statistics",
        "",
        "| Split | Min | Mean | Median | P95 | P99 | Max | Exceeds `max_prompt_length` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for split_name in ("train", "validation", "test"):
        s = stats["splits"][split_name]
        t = s["prompt_token_stats"]
        if t is None:
            lines.append(f"| `{split_name}` | N/A | N/A | N/A | N/A | N/A | N/A | {s['exceeds_max_prompt_length_count']} |")
        else:
            lines.append(
                f"| `{split_name}` | {t['min']} | {t['mean']} | {t['median']} | "
                f"{t['p95']} | {t['p99']} | {t['max']} | {s['exceeds_max_prompt_length_count']} |"
            )

    lines.extend([
        "",
        "## 4. Prompt Overflow & Filtered Samples",
        "",
        f"- Filtered RL train sample IDs: `{manifest['filtered_over_limit_sample_ids']}`",
        f"- Validation over-limit sample IDs: `{manifest['validation_over_limit_sample_ids']}`",
        f"- Test over-limit sample IDs: `{manifest['test_over_limit_sample_ids']}`",
        "",
        "## 5. Manifest Metadata Verification",
        "",
        f"- Source revision: `{meta.get('source_revision', 'unavailable')}`",
        f"- Dataset version: `{meta.get('dataset_version', 'unavailable')}`",
        f"- Train fingerprint: `{meta.get('train_fingerprint', 'unavailable')}`",
        f"- Test fingerprint: `{meta.get('test_fingerprint', 'unavailable')}`",
        f"- License: `{meta.get('license', 'unavailable')}`",
        f"- Sample ID strategy: `{manifest['sample_id_strategy']}`",
        "",
        "## 6. Offline Unit Test Summary",
        "",
        f"- {pytest_summary or 'Run `pytest -v` to verify offline suite.'}",
        "",
    ])
    return "\n".join(lines)

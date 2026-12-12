"""Optional MATH-500 out-of-distribution dataset loader and schema validator."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from src.data.gsm8k import DataValidationError
from src.prompts.r1_zero import format_prompt_from_config


REQUIRED_MATH500_FIELDS = ("problem", "solution", "answer", "unique_id")


def validate_math500_schema(
    records: Iterable[Mapping[str, Any]],
    *,
    repo_id: str = "HuggingFaceH4/MATH-500",
    split: str = "test",
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate required fields and unique identifiers on MATH-500 records."""
    record_list = [dict(r) for r in records]
    if not record_list:
        raise DataValidationError(f"MATH-500 ({repo_id}, split={split}) returned zero records.")

    seen_ids: set[str] = set()
    for idx, row in enumerate(record_list):
        for field in REQUIRED_MATH500_FIELDS:
            if field not in row:
                raise DataValidationError(
                    f"MATH-500 record[{idx}] is missing required field '{field}'."
                )
            val = row[field]
            if not isinstance(val, str) or not val.strip():
                raise DataValidationError(
                    f"MATH-500 record[{idx}] has empty or non-string field '{field}'."
                )

        uid = row["unique_id"].strip()
        if uid in seen_ids:
            raise DataValidationError(f"Duplicate MATH-500 unique_id detected: {uid!r}")
        seen_ids.add(uid)

    return {
        "repository": repo_id,
        "split": split,
        "count": len(record_list),
        "verified_fields": list(REQUIRED_MATH500_FIELDS),
        "unique_ids_verified": True,
        "source_metadata": source_metadata or {"repository": repo_id, "split": split},
    }


def parse_math500_records(
    records: Iterable[Mapping[str, Any]],
    cfg: dict[str, Any],
    *,
    prefill_think: bool = False,
) -> list[dict[str, Any]]:
    """Parse validated MATH-500 records into prompts without leaking solution or answer."""
    record_list = [dict(r) for r in records]
    validate_math500_schema(record_list)

    parsed: list[dict[str, Any]] = []
    for idx, row in enumerate(record_list):
        prompt = format_prompt_from_config(row["problem"], cfg, prefill_think=prefill_think)
        parsed.append(
            {
                "sample_id": row["unique_id"].strip(),
                "unique_id": row["unique_id"].strip(),
                "source_index": idx,
                "problem": row["problem"],
                "raw_solution": row["solution"],
                "ground_truth": row["answer"].strip(),
                "prompt": prompt,
            }
        )
    return parsed


def load_hf_math500(
    repo_id: str = "HuggingFaceH4/MATH-500",
    split: str = "test",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lazily load HuggingFaceH4/MATH-500 without substituting any fallback dataset."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' library is required to load MATH-500."
        ) from exc

    dataset = load_dataset(repo_id, split=split)
    records = [dict(row) for row in dataset]
    meta = {
        "repository": repo_id,
        "split": split,
        "fingerprint": getattr(dataset, "_fingerprint", None) or "unavailable",
    }
    schema_report = validate_math500_schema(records, repo_id=repo_id, split=split, source_metadata=meta)
    return records, schema_report

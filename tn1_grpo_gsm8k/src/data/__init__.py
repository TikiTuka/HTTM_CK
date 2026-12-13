"""Dataset loading, formatting, and manifest generation."""

from src.data.gsm8k import (
    EXPECTED_GSM8K_COUNTS,
    DataValidationError,
    extract_gsm8k_ground_truth,
    load_hf_gsm8k,
    load_hf_tokenizer,
    make_gsm8k_sample_id,
    parse_gsm8k_record,
    prepare_gsm8k_splits,
    render_verification_report,
    split_gsm8k_train_records,
    validate_split_integrity,
    write_jsonl,
)
from src.data.math500 import (
    REQUIRED_MATH500_FIELDS,
    load_hf_math500,
    parse_math500_records,
    validate_math500_schema,
)

__all__ = [
    "DataValidationError",
    "EXPECTED_GSM8K_COUNTS",
    "REQUIRED_MATH500_FIELDS",
    "extract_gsm8k_ground_truth",
    "load_hf_gsm8k",
    "load_hf_math500",
    "load_hf_tokenizer",
    "make_gsm8k_sample_id",
    "parse_gsm8k_record",
    "parse_math500_records",
    "prepare_gsm8k_splits",
    "render_verification_report",
    "split_gsm8k_train_records",
    "validate_math500_schema",
    "validate_split_integrity",
    "write_jsonl",
]

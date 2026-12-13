"""Answer extraction and numeric normalization for training and evaluation."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re


_NUMERIC_PATTERN = re.compile(
    r"^[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)$"
)


def normalize_numeric_answer(text: str) -> str | None:
    """Normalize a numeric answer string (commas, sign, decimals, whitespace).

    Returns a canonical decimal string (e.g. '1,234.50' -> '1234.5', '-0' -> '0')
    or None if the input is not a valid finite number.
    """
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()
    if not cleaned or not _NUMERIC_PATTERN.match(cleaned):
        return None

    no_commas = cleaned.replace(",", "")
    try:
        dec = Decimal(no_commas)
    except InvalidOperation:
        return None

    if not dec.is_finite():
        return None
    if dec == 0:
        return "0"

    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def extract_strict_answer(completion: str, *, answer_tag: str = "answer") -> str | None:
    """Strictly extract the answer enclosed in `<answer>...</answer>` for training rewards.

    Returns None if:
    - opening or closing tag is missing, duplicated, or out of order
    - enclosed content is empty after stripping
    Never falls back to numbers in reasoning text.
    """
    if not isinstance(completion, str) or not completion:
        return None

    open_tag = f"<{answer_tag}>"
    close_tag = f"</{answer_tag}>"
    if completion.count(open_tag) != 1 or completion.count(close_tag) != 1:
        return None

    start = completion.find(open_tag)
    end = completion.find(close_tag)
    if end <= start:
        return None

    extracted = completion[start + len(open_tag) : end].strip()
    return extracted if extracted else None


def extract_lenient_answer(completion: str, *, answer_tag: str = "answer") -> str | None:
    """Evaluation-only lenient answer extractor.

    NEVER use this function for training rewards.
    Checks `<answer>...</answer>`, `\\boxed{...}`, `#### <ans>`, and finally the
    last numeric token in the completion.
    """
    strict = extract_strict_answer(completion, answer_tag=answer_tag)
    if strict is not None:
        return strict

    if not isinstance(completion, str) or not completion.strip():
        return None

    boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", completion)
    if boxed_matches:
        candidate = boxed_matches[-1].strip()
        if candidate:
            return candidate

    hash_matches = re.findall(r"####\s*([^\n]+)", completion)
    if hash_matches:
        candidate = hash_matches[-1].strip()
        if candidate:
            return candidate

    number_matches = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", completion)
    if number_matches:
        return number_matches[-1].strip()

    return None

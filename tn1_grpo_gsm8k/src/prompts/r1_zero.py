"""R1-Zero mathematical reasoning prompt formatting utilities."""

from __future__ import annotations

from typing import Any


SUPPORTED_PROMPT_TEMPLATES = frozenset({"r1_zero_math"})


def _validate_non_empty(value: str, name: str) -> str:
    """Validate that a string argument is non-empty after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")
    return value.strip()


def build_r1_zero_prompt(
    question: str,
    *,
    think_tag: str = "think",
    answer_tag: str = "answer",
    prefill_think: bool = False,
) -> str:
    """Build an R1-Zero math reasoning prompt without examples or ground-truth leakage.

    Supports both:
    - `prefill_think=False`: prompt ends before `<think>` so the model generates `<think>...</think><answer>...</answer>`.
    - `prefill_think=True`: prompt ends with `<think>\n` so generation starts directly with reasoning content.
    """
    clean_question = _validate_non_empty(question, "question")
    clean_think = _validate_non_empty(think_tag, "think_tag")
    clean_answer = _validate_non_empty(answer_tag, "answer_tag")

    prompt = (
        "A conversation between User and Assistant. The User asks a math problem, and the "
        "Assistant solves it. The Assistant first thinks through the reasoning process step by "
        "step and then provides the final answer. The reasoning process and final answer are "
        f"enclosed within <{clean_think}> </{clean_think}> and <{clean_answer}> </{clean_answer}> "
        f"tags, respectively, i.e., <{clean_think}> reasoning process here </{clean_think}>"
        f"<{clean_answer}> final answer here </{clean_answer}>.\n\n"
        f"User: {clean_question}\n"
        "Assistant:"
    )
    if prefill_think:
        return f"{prompt}\n<{clean_think}>\n"
    return f"{prompt}\n"


def format_prompt_from_config(
    question: str,
    cfg: dict[str, Any],
    *,
    prefill_think: bool = False,
) -> str:
    """Format a question using the prompt template and tag names from resolved YAML config."""
    template_name = cfg["dataset"]["prompt_template"]
    if template_name not in SUPPORTED_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template '{template_name}'. "
            f"Supported: {sorted(SUPPORTED_PROMPT_TEMPLATES)}"
        )

    rewards_cfg = cfg["rewards"]
    return build_r1_zero_prompt(
        question=question,
        think_tag=rewards_cfg["think_tag"],
        answer_tag=rewards_cfg["answer_tag"],
        prefill_think=prefill_think,
    )


def check_prompt_length(
    prompt: str,
    max_prompt_length: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Inspect prompt length against `max_prompt_length` without silent truncation."""
    if not isinstance(max_prompt_length, int) or isinstance(max_prompt_length, bool) or max_prompt_length <= 0:
        raise ValueError(f"'max_prompt_length' must be a positive integer, got {max_prompt_length!r}")

    token_count: int | None = None
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
        elif callable(tokenizer):
            encoded = tokenizer(prompt, add_special_tokens=False)
            if isinstance(encoded, dict) and "input_ids" in encoded:
                token_count = len(encoded["input_ids"])
            else:
                token_count = len(encoded)
        else:
            raise TypeError("tokenizer must provide an .encode() method or be callable.")

    word_count = len(prompt.split())
    exceeds = (token_count > max_prompt_length) if token_count is not None else False
    return {
        "token_count": token_count,
        "char_length": len(prompt),
        "word_count": word_count,
        "max_prompt_length": max_prompt_length,
        "exceeds_max_prompt_length": exceeds,
    }

"""Rule-based accuracy and format reward functions for DeepSeek-R1 GRPO."""

from __future__ import annotations

import re

from src.rewards.parsing import extract_strict_answer, normalize_numeric_answer


def compute_accuracy_reward(
    completion: str,
    ground_truth: str,
    *,
    answer_tag: str = "answer",
) -> float:
    """Strict training-time accuracy reward R_acc in {0.0, 1.0}.

    Extracts the model answer ONLY from `<answer>...</answer>` and compares its
    normalized numeric value against the normalized ground-truth answer.
    """
    gt_norm = normalize_numeric_answer(ground_truth)
    if gt_norm is None:
        return 0.0

    pred_raw = extract_strict_answer(completion, answer_tag=answer_tag)
    if pred_raw is None:
        return 0.0

    pred_norm = normalize_numeric_answer(pred_raw)
    if pred_norm is None:
        return 0.0

    return 1.0 if pred_norm == gt_norm else 0.0


def check_format_compliance(
    completion: str,
    *,
    think_tag: str = "think",
    answer_tag: str = "answer",
    prefill_think: bool = False,
) -> bool:
    """Check whether completion strictly matches `<think>...</think>\\s*<answer>...</answer>`.

    When `prefill_think=True`, the prompt already ends with `<think>`, so the
    completion must begin directly with reasoning content and must NOT contain a
    duplicate opening `<think>` tag.
    """
    if not isinstance(completion, str) or not completion.strip():
        return False

    open_think = f"<{think_tag}>"
    close_think = f"</{think_tag}>"
    open_answer = f"<{answer_tag}>"
    close_answer = f"</{answer_tag}>"

    if completion.count(close_think) != 1:
        return False
    if completion.count(open_answer) != 1 or completion.count(close_answer) != 1:
        return False

    if prefill_think:
        if completion.count(open_think) != 0:
            return False
        pattern = re.compile(
            rf"^(?P<think>.*?){re.escape(close_think)}\s*{re.escape(open_answer)}(?P<answer>.*?){re.escape(close_answer)}\s*$",
            re.DOTALL,
        )
    else:
        if completion.count(open_think) != 1:
            return False
        pattern = re.compile(
            rf"^\s*{re.escape(open_think)}(?P<think>.*?){re.escape(close_think)}\s*{re.escape(open_answer)}(?P<answer>.*?){re.escape(close_answer)}\s*$",
            re.DOTALL,
        )

    match = pattern.match(completion)
    if match is None:
        return False

    think_body = match.group("think").strip()
    answer_body = match.group("answer").strip()
    return bool(think_body and answer_body)


def compute_format_reward(
    completion: str,
    *,
    think_tag: str = "think",
    answer_tag: str = "answer",
    prefill_think: bool = False,
) -> float:
    """Format reward R_format in {0.0, 1.0}."""
    is_valid = check_format_compliance(
        completion,
        think_tag=think_tag,
        answer_tag=answer_tag,
        prefill_think=prefill_think,
    )
    return 1.0 if is_valid else 0.0


def compute_combined_reward(
    completion: str,
    ground_truth: str,
    *,
    accuracy_weight: float,
    format_weight: float,
    think_tag: str = "think",
    answer_tag: str = "answer",
    prefill_think: bool = False,
) -> dict[str, float]:
    """Compute R_acc, R_format, and R = accuracy_weight * R_acc + format_weight * R_format."""
    r_acc = compute_accuracy_reward(completion, ground_truth, answer_tag=answer_tag)
    r_fmt = compute_format_reward(
        completion,
        think_tag=think_tag,
        answer_tag=answer_tag,
        prefill_think=prefill_think,
    )
    combined = float(accuracy_weight) * r_acc + float(format_weight) * r_fmt
    return {
        "accuracy_reward": r_acc,
        "format_reward": r_fmt,
        "combined_reward": combined,
    }

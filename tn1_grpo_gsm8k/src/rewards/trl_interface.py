"""TRL GRPOTrainer reward-callable adapter isolated from core reward logic."""

from __future__ import annotations

from typing import Any, Sequence

from src.rewards.diagnostics import compute_reward_diagnostics
from src.rewards.rules import compute_combined_reward


def _completion_to_text(completion: Any) -> str:
    """Normalize either a raw string completion or TRL chat-message list to plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and not isinstance(completion, (bytes, bytearray)):
        parts: list[str] = []
        for item in completion:
            if isinstance(item, dict) and "content" in item:
                parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(completion)


def _prompt_to_group_id(prompt: Any, index: int) -> str:
    """Derive a stable per-prompt group key for diagnostics."""
    if isinstance(prompt, str):
        return prompt
    return repr(prompt) if prompt is not None else f"idx:{index}"


class TRLCombinedReward:
    """TRL GRPOTrainer-compatible reward callable with batch diagnostics tracking."""

    def __init__(
        self,
        *,
        accuracy_weight: float,
        format_weight: float,
        think_tag: str = "think",
        answer_tag: str = "answer",
        prefill_think: bool = False,
        group_size: int | None = None,
    ) -> None:
        self.__name__ = "trl_combined_reward"
        self.accuracy_weight = float(accuracy_weight)
        self.format_weight = float(format_weight)
        self.think_tag = think_tag
        self.answer_tag = answer_tag
        self.prefill_think = prefill_think
        self.group_size = group_size
        self.last_diagnostics: dict[str, float] = {}

    def __call__(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        ground_truth: Sequence[str] | None = None,
        sample_id: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """Compute combined GRPO rewards for a batch of completions."""
        targets = ground_truth if ground_truth is not None else kwargs.get("ground_truth_normalized")
        if targets is None:
            raise ValueError("TRL reward call requires 'ground_truth' dataset column.")
        if len(completions) != len(targets):
            raise ValueError(
                f"Mismatched batch lengths: {len(completions)} completions vs {len(targets)} targets."
            )

        acc_scores: list[float] = []
        fmt_scores: list[float] = []
        combined_scores: list[float] = []
        group_keys: list[Any] = []

        for idx, (completion, gt) in enumerate(zip(completions, targets)):
            text = _completion_to_text(completion)
            res = compute_combined_reward(
                text,
                str(gt),
                accuracy_weight=self.accuracy_weight,
                format_weight=self.format_weight,
                think_tag=self.think_tag,
                answer_tag=self.answer_tag,
                prefill_think=self.prefill_think,
            )
            acc_scores.append(res["accuracy_reward"])
            fmt_scores.append(res["format_reward"])
            combined_scores.append(res["combined_reward"])

            if sample_id is not None and idx < len(sample_id):
                group_keys.append(sample_id[idx])
            elif idx < len(prompts):
                group_keys.append(_prompt_to_group_id(prompts[idx], idx))
            else:
                group_keys.append(idx)

        self.last_diagnostics = compute_reward_diagnostics(
            acc_scores,
            fmt_scores,
            combined_scores,
            group_ids=group_keys if sample_id is not None or len(prompts) == len(completions) else None,
            group_size=self.group_size,
        )
        return combined_scores


def build_trl_reward_functions(
    cfg: dict[str, Any],
    *,
    prefill_think: bool = False,
) -> list[TRLCombinedReward]:
    """Construct TRL GRPOTrainer reward callables from a resolved configuration."""
    rewards_cfg = cfg["rewards"]
    training_cfg = cfg["training"]
    return [
        TRLCombinedReward(
            accuracy_weight=rewards_cfg["accuracy_weight"],
            format_weight=rewards_cfg["format_weight"],
            think_tag=rewards_cfg["think_tag"],
            answer_tag=rewards_cfg["answer_tag"],
            prefill_think=prefill_think,
            group_size=training_cfg["num_generations"],
        )
    ]

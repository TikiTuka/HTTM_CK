"""GRPO reward diagnostics computation without artificial reward modification."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Sequence


def _population_std(values: Sequence[float]) -> float:
    """Compute population standard deviation (ddof=0) for a non-empty sequence."""
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    return math.sqrt(variance)


def compute_reward_diagnostics(
    accuracy_rewards: Sequence[float],
    format_rewards: Sequence[float],
    combined_rewards: Sequence[float],
    *,
    group_ids: Sequence[Any] | None = None,
    group_size: int | None = None,
    zero_std_atol: float = 1e-12,
) -> dict[str, float]:
    """Compute the six mandatory GRPO reward diagnostics.

    Never alters or perturbs rewards to avoid zero-variance groups.
    """
    n = len(combined_rewards)
    if len(accuracy_rewards) != n or len(format_rewards) != n:
        raise ValueError("accuracy_rewards, format_rewards, and combined_rewards must have equal length.")

    if n == 0:
        return {
            "mean_accuracy_reward": 0.0,
            "mean_format_reward": 0.0,
            "mean_combined_reward": 0.0,
            "group_reward_std": 0.0,
            "zero_std_group_fraction": 0.0,
            "valid_format_completion_rate": 0.0,
            "num_samples": 0.0,
            "num_groups": 0.0,
        }

    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError("group_ids must have the same length as combined_rewards.")
        grouped: dict[Any, list[float]] = defaultdict(list)
        for gid, reward in zip(group_ids, combined_rewards):
            grouped[gid].append(float(reward))
        groups = list(grouped.values())
    elif group_size is not None:
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
        groups = [
            [float(r) for r in combined_rewards[i : i + group_size]]
            for i in range(0, n, group_size)
        ]
    else:
        groups = [[float(r) for r in combined_rewards]]

    group_stds = [_population_std(group) for group in groups if len(group) > 0]
    num_groups = len(group_stds)
    mean_group_std = sum(group_stds) / num_groups if num_groups > 0 else 0.0
    zero_std_count = sum(1 for std in group_stds if std <= zero_std_atol)
    zero_std_fraction = zero_std_count / num_groups if num_groups > 0 else 0.0

    return {
        "mean_accuracy_reward": sum(float(x) for x in accuracy_rewards) / n,
        "mean_format_reward": sum(float(x) for x in format_rewards) / n,
        "mean_combined_reward": sum(float(x) for x in combined_rewards) / n,
        "group_reward_std": mean_group_std,
        "zero_std_group_fraction": zero_std_fraction,
        "valid_format_completion_rate": sum(1.0 for x in format_rewards if float(x) >= 1.0) / n,
        "num_samples": float(n),
        "num_groups": float(num_groups),
    }

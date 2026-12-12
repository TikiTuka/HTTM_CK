"""Rule-based accuracy and format reward functions for DeepSeek-R1 GRPO."""

from src.rewards.diagnostics import compute_reward_diagnostics
from src.rewards.parsing import (
    extract_lenient_answer,
    extract_strict_answer,
    normalize_numeric_answer,
)
from src.rewards.rules import (
    check_format_compliance,
    compute_accuracy_reward,
    compute_combined_reward,
    compute_format_reward,
)
from src.rewards.trl_interface import TRLCombinedReward, build_trl_reward_functions

__all__ = [
    "TRLCombinedReward",
    "build_trl_reward_functions",
    "check_format_compliance",
    "compute_accuracy_reward",
    "compute_combined_reward",
    "compute_format_reward",
    "compute_reward_diagnostics",
    "extract_lenient_answer",
    "extract_strict_answer",
    "normalize_numeric_answer",
]

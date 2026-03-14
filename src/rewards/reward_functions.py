"""
Reward Functions for AECRL

This module defines various reward functions for GRPO training:
1. Correctness reward: Binary reward for correct final answers
2. Format reward: Reward for following expected reasoning format
3. Length penalty: Soft penalty for responses that are too short/long

These rewards are combined during training to shape model behavior.
"""

import re
from typing import List, Callable, Dict, Any


def correctness_reward(
    prompts: List[str],
    completions: List[str],
    ground_truths: List[str],
    **kwargs
) -> List[float]:
    """
    Binary reward: 1.0 if answer matches ground truth, 0.0 otherwise.

    This is the primary reward signal for math reasoning tasks.

    Args:
        prompts: List of input prompts (not used, but kept for consistency)
        completions: Model-generated completions
        ground_truths: Ground truth answers
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (0.0 or 1.0)
    """
    rewards = []

    for completion, gt in zip(completions, ground_truths):
        pred_answer = extract_answer(completion)
        gt_answer = normalize_answer(gt)

        if answers_match(pred_answer, gt_answer):
            rewards.append(1.0)
        else:
            rewards.append(0.0)

    return rewards


def format_reward(
    prompts: List[str],
    completions: List[str],
    **kwargs
) -> List[float]:
    """
    Reward for following the expected format:
    - Step-by-step reasoning (0.3 points)
    - Using #### answer marker (0.4 points)
    - Extractable final answer (0.3 points)

    Max score: 1.0

    Args:
        prompts: List of input prompts (not used)
        completions: Model-generated completions
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (0.0 to 1.0)
    """
    rewards = []

    for completion in completions:
        score = 0.0

        # Check for step-by-step reasoning
        if has_reasoning_steps(completion):
            score += 0.3

        # Check for #### answer marker
        if "####" in completion:
            score += 0.4

        # Check if answer is extractable
        if extract_answer(completion):
            score += 0.3

        rewards.append(score)

    return rewards


def length_penalty_reward(
    prompts: List[str],
    completions: List[str],
    target_length: int = 200,
    min_length: int = 20,
    max_length: int = 500,
    **kwargs
) -> List[float]:
    """
    Soft penalty for responses that are too short or too long.

    - Too short (< min_length words): -0.5 penalty
    - Too long (> max_length words): -0.3 penalty
    - Appropriate length: 0.0 (no penalty)

    Args:
        prompts: List of input prompts (not used)
        completions: Model-generated completions
        target_length: Target response length in words (not enforced, just reference)
        min_length: Minimum acceptable length in words
        max_length: Maximum acceptable length in words
        **kwargs: Additional arguments (ignored)

    Returns:
        List of penalty scores (-0.5 to 0.0)
    """
    rewards = []

    for completion in completions:
        length = len(completion.split())

        if length < min_length:
            # Too short - likely incomplete reasoning
            rewards.append(-0.5)
        elif length > max_length:
            # Too long - likely verbose or repetitive
            rewards.append(-0.3)
        else:
            # Appropriate length
            rewards.append(0.0)

    return rewards


def combined_reward(
    prompts: List[str],
    completions: List[str],
    ground_truths: List[str],
    weights: Dict[str, float] = None,
    **kwargs
) -> List[float]:
    """
    Combine multiple reward functions with configurable weights.

    Default weights:
    - correctness: 1.0 (most important)
    - format: 0.2 (encourages good formatting)
    - length: 0.1 (minor penalty for extreme lengths)

    Args:
        prompts: List of input prompts
        completions: Model-generated completions
        ground_truths: Ground truth answers
        weights: Dictionary of reward weights
        **kwargs: Additional arguments passed to reward functions

    Returns:
        List of combined reward scores
    """
    if weights is None:
        weights = {
            'correctness': 1.0,
            'format': 0.2,
            'length': 0.1,
        }

    # Compute individual rewards
    correctness = correctness_reward(prompts, completions, ground_truths, **kwargs)
    format_scores = format_reward(prompts, completions, **kwargs)
    length_scores = length_penalty_reward(prompts, completions, **kwargs)

    # Combine with weights
    combined = []
    for c, f, l in zip(correctness, format_scores, length_scores):
        total = (
            weights.get('correctness', 1.0) * c +
            weights.get('format', 0.2) * f +
            weights.get('length', 0.1) * l
        )
        combined.append(total)

    return combined


# ============================================================================
# Utility Functions
# ============================================================================

def extract_answer(text: str) -> str:
    """
    Extract the final answer from a response.

    Looks for answers after the #### marker (GSM8K/MATH format),
    or extracts the last number from the response as fallback.

    Args:
        text: Model-generated response

    Returns:
        Extracted answer as a string (empty if no answer found)
    """
    # Check for #### marker (standard format)
    if "####" in text:
        answer = text.split("####")[-1].strip()
        return answer

    # Fallback: try to find the last number in the response
    # Matches integers and decimals (negative numbers supported)
    numbers = re.findall(r'-?\d+(?:\.\d+)?', text)
    if numbers:
        return numbers[-1]

    # No answer found
    return ""


def normalize_answer(answer: str) -> str:
    """
    Normalize answer for comparison.

    - Removes whitespace and converts to lowercase
    - Removes common symbols ($, %, commas)
    - Converts to float representation if possible

    Args:
        answer: Raw answer string

    Returns:
        Normalized answer string
    """
    # Remove whitespace and lowercase
    answer = answer.strip().lower()

    # Remove common symbols
    answer = re.sub(r'[,\$%]', '', answer)

    # Try to parse as number for consistent numerical comparison
    try:
        # Convert to float, then back to string
        # This handles "18", "18.0", "18.00" → "18.0"
        num = float(answer)
        return str(num)
    except ValueError:
        # Not a number, return normalized string
        return answer


def answers_match(pred: str, gt: str) -> bool:
    """
    Check if predicted and ground truth answers match.

    For numerical answers, uses approximate equality (tolerance: 1e-6).
    For non-numerical answers, uses exact string matching.

    Args:
        pred: Predicted answer
        gt: Ground truth answer

    Returns:
        True if answers match, False otherwise
    """
    pred_norm = normalize_answer(pred)
    gt_norm = normalize_answer(gt)

    # Try numerical comparison first
    try:
        pred_num = float(pred_norm)
        gt_num = float(gt_norm)
        # Small epsilon to avoid edge cases due to float representation error.
        tol = 1e-6 + 1e-12
        return abs(pred_num - gt_num) <= tol
    except ValueError:
        # Fall back to string comparison
        return pred_norm == gt_norm


def has_reasoning_steps(text: str) -> bool:
    """
    Check if text contains step-by-step reasoning.

    Looks for common reasoning indicators like:
    - Transition words: "first", "then", "next", "so", "therefore"
    - Mathematical operations: "="
    - Step markers: "step"

    Args:
        text: Model-generated response

    Returns:
        True if reasoning indicators found, False otherwise
    """
    indicators = [
        "first", "then", "next", "so", "therefore",
        "step", "=", "thus", "hence", "since"
    ]

    text_lower = text.lower()
    matches = sum(1 for indicator in indicators if indicator in text_lower)

    # Require at least 2 reasoning indicators
    return matches >= 2


def parse_math_answer(text: str) -> float:
    """
    Parse mathematical answer from text, handling common formats.

    Supports:
    - Plain numbers: "42", "3.14"
    - Fractions: "1/2" → 0.5
    - Percentages: "50%" → 50.0
    - Currency: "$100" → 100.0

    Args:
        text: Answer text

    Returns:
        Parsed numerical value

    Raises:
        ValueError: If answer cannot be parsed
    """
    # Remove common symbols
    text = text.strip().lower()
    text = re.sub(r'[,\$]', '', text)

    # Handle percentages
    if '%' in text:
        text = text.replace('%', '')
        return float(text)

    # Handle fractions
    if '/' in text:
        parts = text.split('/')
        if len(parts) == 2:
            try:
                return float(parts[0]) / float(parts[1])
            except (ValueError, ZeroDivisionError):
                pass

    # Plain number
    return float(text)


# ============================================================================
# Reward Function Registry
# ============================================================================

REWARD_FUNCTIONS: Dict[str, Callable] = {
    'correctness': correctness_reward,
    'format': format_reward,
    'length': length_penalty_reward,
    'combined': combined_reward,
}


def get_reward_function(name: str) -> Callable:
    """
    Get reward function by name.

    Args:
        name: Name of the reward function

    Returns:
        Reward function

    Raises:
        ValueError: If reward function not found
    """
    if name not in REWARD_FUNCTIONS:
        available = ', '.join(REWARD_FUNCTIONS.keys())
        raise ValueError(f"Unknown reward function: {name}. Available: {available}")

    return REWARD_FUNCTIONS[name]

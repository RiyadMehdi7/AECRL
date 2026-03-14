"""
Unit tests for Reward Functions
"""

import pytest
from src.rewards.reward_functions import (
    correctness_reward,
    format_reward,
    length_penalty_reward,
    combined_reward,
    extract_answer,
    normalize_answer,
    answers_match,
    has_reasoning_steps
)


def test_extract_answer():
    """Test answer extraction from completions."""
    # Test with #### marker
    completion1 = "Let me solve: 2 + 2 = 4\n#### 4"
    assert extract_answer(completion1) == "4"

    # Test without #### marker
    completion2 = "The final answer is 42."
    assert extract_answer(completion2) == "42"

    # Test with multiple numbers
    completion3 = "First 10, then 20, finally 30."
    assert extract_answer(completion3) == "30"  # Last number

    # Test with no numbers
    completion4 = "No answer here"
    assert extract_answer(completion4) == ""


def test_normalize_answer():
    """Test answer normalization."""
    # Test number normalization
    assert normalize_answer("42") == "42.0"
    assert normalize_answer("42.0") == "42.0"
    assert normalize_answer("$1,000") == "1000.0"

    # Test string normalization
    assert normalize_answer("  HELLO  ") == "hello"
    assert normalize_answer("Test") == "test"


def test_answers_match():
    """Test answer matching logic."""
    # Test exact matches
    assert answers_match("42", "42") == True
    assert answers_match("42.0", "42") == True
    assert answers_match("42", "42.00") == True

    # Test non-matches
    assert answers_match("42", "43") == False
    assert answers_match("yes", "no") == False

    # Test with formatting differences
    assert answers_match("$100", "100") == True
    assert answers_match("1,000", "1000") == True


def test_has_reasoning_steps():
    """Test reasoning step detection."""
    # Text with reasoning indicators
    reasoning1 = "First, we calculate 2+2=4. Then, we multiply by 3."
    assert has_reasoning_steps(reasoning1) == True

    # Text with multiple indicators
    reasoning2 = "So we have x=5, therefore the answer is 10."
    assert has_reasoning_steps(reasoning2) == True

    # Text without reasoning
    no_reasoning = "The answer is 42."
    assert has_reasoning_steps(no_reasoning) == False


def test_correctness_reward():
    """Test correctness reward function."""
    prompts = ["Q1", "Q2", "Q3"]
    completions = [
        "Answer: #### 10",
        "Answer: #### 20",
        "Answer: #### 30"
    ]
    ground_truths = ["10", "20", "25"]

    rewards = correctness_reward(prompts, completions, ground_truths)

    assert len(rewards) == 3
    assert rewards[0] == 1.0  # Correct
    assert rewards[1] == 1.0  # Correct
    assert rewards[2] == 0.0  # Incorrect (30 != 25)


def test_format_reward():
    """Test format reward function."""
    prompts = ["Q1", "Q2", "Q3"]
    completions = [
        # Good format: reasoning + #### + extractable answer
        "First, let me solve this step by step. 2+2=4 #### 4",

        # Partial format: has #### but no clear reasoning
        "The answer is #### 10",

        # Bad format: no #### marker
        "The answer is 42"
    ]

    rewards = format_reward(prompts, completions)

    assert len(rewards) == 3
    assert rewards[0] == 1.0  # Perfect format
    assert 0.0 < rewards[1] < 1.0  # Partial format
    assert 0.0 < rewards[2] < 1.0  # Missing ####


def test_length_penalty_reward():
    """Test length penalty reward."""
    prompts = ["Q1", "Q2", "Q3"]
    completions = [
        # Too short (< 20 words)
        "Answer is 42",

        # Good length
        " ".join(["word"] * 100),

        # Too long (> 500 words)
        " ".join(["word"] * 600)
    ]

    rewards = length_penalty_reward(prompts, completions)

    assert len(rewards) == 3
    assert rewards[0] == -0.5  # Too short penalty
    assert rewards[1] == 0.0   # No penalty
    assert rewards[2] == -0.3  # Too long penalty


def test_combined_reward():
    """Test combined reward function."""
    prompts = ["Q1"]
    completions = ["First, 2+2=4, so the answer is #### 4"]
    ground_truths = ["4"]

    # Test with default weights
    rewards = combined_reward(prompts, completions, ground_truths)

    assert len(rewards) == 1
    assert rewards[0] > 1.0  # Correct answer (1.0) + format bonus + no length penalty

    # Test with custom weights
    custom_weights = {
        'correctness': 2.0,
        'format': 0.5,
        'length': 0.1
    }
    custom_rewards = combined_reward(
        prompts, completions, ground_truths,
        weights=custom_weights
    )

    assert len(custom_rewards) == 1
    assert custom_rewards[0] > rewards[0]  # Higher weight on correctness


def test_reward_edge_cases():
    """Test reward functions with edge cases."""
    # Empty completion
    prompts = ["Q1"]
    completions = [""]
    ground_truths = ["42"]

    rewards = correctness_reward(prompts, completions, ground_truths)
    assert rewards[0] == 0.0  # No answer extracted, incorrect

    # Very long completion with correct answer
    long_completion = "word " * 600 + "#### 42"
    completions = [long_completion]

    correct_rewards = correctness_reward(prompts, completions, ground_truths)
    length_rewards = length_penalty_reward(prompts, completions)

    assert correct_rewards[0] == 1.0  # Still correct
    assert length_rewards[0] == -0.3  # But penalized for length


def test_get_reward_function():
    """Test reward function registry."""
    from src.rewards.reward_functions import get_reward_function

    # Test getting valid reward functions
    correct_fn = get_reward_function('correctness')
    assert callable(correct_fn)

    format_fn = get_reward_function('format')
    assert callable(format_fn)

    # Test getting invalid reward function
    with pytest.raises(ValueError):
        get_reward_function('invalid_reward')


def test_numerical_tolerance():
    """Test numerical comparison tolerance."""
    # Very close numbers should match
    assert answers_match("3.14159", "3.14159") == True
    assert answers_match("3.141590", "3.141591") == True  # Within tolerance

    # Different numbers should not match
    assert answers_match("3.14", "3.15") == False

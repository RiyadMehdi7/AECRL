"""
Unit tests for Semantic Entropy Estimator
"""

import pytest
import torch
from src.entropy.semantic_entropy import SemanticEntropyEstimator


@pytest.fixture
def tiny_model():
    """
    Create a tiny local model/tokenizer for testing without network access.

    The semantic entropy estimator only needs a model with `.generate()` and
    a tokenizer that supports `__call__`, `decode`, `batch_decode`, and pad/eos
    tokens/ids.
    """

    class MockBatchEncoding(dict):
        def to(self, device):
            for key, value in list(self.items()):
                if torch.is_tensor(value):
                    self[key] = value.to(device)
            return self

    class MockTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        pad_token_id = 0
        eos_token_id = 1

        def __init__(self):
            self._last_prompt = ""

        def __call__(self, prompt, return_tensors="pt", truncation=True, max_length=2048, **kwargs):
            # Save prompt so `decode()` can reconstruct it for prompt stripping.
            self._last_prompt = prompt if isinstance(prompt, str) else (prompt[0] if prompt else "")
            # Minimal fake tokenization.
            input_ids = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            return MockBatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})

        def decode(self, token_ids, skip_special_tokens=True):
            return self._last_prompt

        def batch_decode(self, token_ids_batch, skip_special_tokens=True):
            # Produce deterministic samples with varying answers.
            # Returned strings include the prompt prefix (to exercise stripping).
            prompt = self._last_prompt
            samples = [
                f"{prompt} Let me solve... #### 4",
                f"{prompt} Let me solve... #### 4",
                f"{prompt} Let me solve... #### 5",
                f"{prompt} Let me solve... #### 4",
            ]
            # Match requested batch size
            return samples[: len(token_ids_batch)]

    class MockModel:
        device = torch.device("cpu")

        def generate(
            self,
            input_ids=None,
            attention_mask=None,
            max_new_tokens=20,
            temperature=0.7,
            do_sample=True,
            num_return_sequences=4,
            pad_token_id=0,
            eos_token_id=1,
            **kwargs,
        ):
            # Return dummy token ids; tokenizer.batch_decode provides text.
            return torch.full((num_return_sequences, 8), 7, dtype=torch.long)

    return MockModel(), MockTokenizer()


def test_entropy_estimator_initialization(tiny_model):
    """Test that entropy estimator initializes correctly."""
    model, tokenizer = tiny_model

    estimator = SemanticEntropyEstimator(
        model=model,
        tokenizer=tokenizer,
        num_samples=4,
        temperature=0.7
    )

    assert estimator.num_samples == 4
    assert estimator.temperature == 0.7
    assert estimator.model is not None
    assert estimator.tokenizer is not None


def test_compute_entropy(tiny_model):
    """Test entropy computation on a simple prompt."""
    model, tokenizer = tiny_model

    estimator = SemanticEntropyEstimator(
        model=model,
        tokenizer=tokenizer,
        num_samples=4,
        temperature=0.7,
        max_new_tokens=20
    )

    prompt = "What is 2 + 2?"
    entropy = estimator.compute_entropy(prompt)

    # Entropy should be a positive float
    assert isinstance(entropy, float)
    assert entropy >= 0.0


def test_extract_answer():
    """Test answer extraction from responses."""
    from src.entropy.semantic_entropy import SemanticEntropyEstimator

    # Mock estimator just for method access
    class MockModel:
        device = "cpu"

    class MockTokenizer:
        pad_token = None
        eos_token = "[EOS]"

    estimator = SemanticEntropyEstimator(
        model=MockModel(),
        tokenizer=MockTokenizer()
    )

    # Test with #### marker
    response1 = "Let me solve this step by step.\nFirst, 2 + 2 = 4\n#### 4"
    answer1 = estimator._extract_answer(response1)
    assert "4" in answer1

    # Test without #### marker
    response2 = "The answer is 42."
    answer2 = estimator._extract_answer(response2)
    assert "42" in answer2


def test_normalize_answer():
    """Test answer normalization."""
    from src.entropy.semantic_entropy import SemanticEntropyEstimator

    class MockModel:
        device = "cpu"

    class MockTokenizer:
        pad_token = None
        eos_token = "[EOS]"

    estimator = SemanticEntropyEstimator(
        model=MockModel(),
        tokenizer=MockTokenizer()
    )

    # Test number normalization
    assert estimator._normalize_answer("42") == "42.0"
    assert estimator._normalize_answer("42.0") == "42.0"
    assert estimator._normalize_answer("42.00") == "42.0"

    # Test string normalization
    assert estimator._normalize_answer("  Hello  ") == "hello"


def test_cluster_answers():
    """Test answer clustering by equivalence."""
    from src.entropy.semantic_entropy import SemanticEntropyEstimator

    class MockModel:
        device = "cpu"

    class MockTokenizer:
        pad_token = None
        eos_token = "[EOS]"

    estimator = SemanticEntropyEstimator(
        model=MockModel(),
        tokenizer=MockTokenizer()
    )

    # Test clustering of equivalent answers
    answers = ["42", "42.0", "18", "42.00", "18.0"]
    clusters = estimator._cluster_answers(answers)

    # Should have 2 clusters: one for 42 variants, one for 18 variants
    assert len(clusters) == 2

    # Check cluster sizes
    cluster_sizes = sorted([len(c) for c in clusters])
    assert cluster_sizes == [2, 3]  # 2 for "18" variants, 3 for "42" variants


def test_batch_compute_entropy(tiny_model):
    """Test batch entropy computation."""
    model, tokenizer = tiny_model

    estimator = SemanticEntropyEstimator(
        model=model,
        tokenizer=tokenizer,
        num_samples=2,
        temperature=0.7,
        max_new_tokens=10
    )

    prompts = [
        "What is 1 + 1?",
        "What is 2 * 3?",
    ]

    entropies = estimator.batch_compute_entropy(prompts)

    assert len(entropies) == len(prompts)
    assert all(isinstance(e, float) for e in entropies)
    assert all(e >= 0.0 for e in entropies)


def test_get_statistics():
    """Test entropy statistics computation."""
    from src.entropy.semantic_entropy import SemanticEntropyEstimator

    class MockModel:
        device = "cpu"

    class MockTokenizer:
        pad_token = None
        eos_token = "[EOS]"

    estimator = SemanticEntropyEstimator(
        model=MockModel(),
        tokenizer=MockTokenizer()
    )

    entropies = [0.5, 1.0, 1.5, 2.0, 0.3]
    stats = estimator.get_statistics(entropies)

    assert 'mean' in stats
    assert 'std' in stats
    assert 'min' in stats
    assert 'max' in stats
    assert 'median' in stats

    assert stats['min'] == 0.3
    assert stats['max'] == 2.0

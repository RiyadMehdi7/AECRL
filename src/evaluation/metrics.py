"""
Evaluation Metrics for Math Reasoning

Implements standard metrics for evaluating math reasoning models:
1. pass@k: Accuracy with k samples (greedy decoding when k=1)
2. maj@k: Majority voting over k samples
3. Entropy reduction: Track how semantic entropy decreases during training
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer


def pass_at_k(
    predictions: List[str],
    ground_truths: List[str],
    k: int = 1,
    normalize: bool = True
) -> float:
    """
    Compute pass@k accuracy.

    For k=1: Standard accuracy with greedy decoding.
    For k>1: Fraction of problems where at least one of k samples is correct.

    Args:
        predictions: List of predicted answers (can be nested for k>1)
        ground_truths: List of ground truth answers
        k: Number of samples per problem
        normalize: Whether to normalize answers for comparison

    Returns:
        pass@k accuracy (0-1)
    """
    from ..rewards.reward_functions import answers_match

    if k == 1:
        # Simple accuracy
        correct = sum(
            1 for pred, gt in zip(predictions, ground_truths)
            if answers_match(pred, gt)
        )
        return correct / len(predictions) if predictions else 0.0
    else:
        # For k>1, predictions should be nested: [[sample1, sample2, ...], ...]
        assert isinstance(predictions[0], list), \
            "For k>1, predictions must be nested lists"

        correct = 0
        for pred_samples, gt in zip(predictions, ground_truths):
            # Check if any sample matches
            if any(answers_match(p, gt) for p in pred_samples[:k]):
                correct += 1

        return correct / len(predictions) if predictions else 0.0


def majority_at_k(
    predictions: List[List[str]],
    ground_truths: List[str],
    k: int = 8
) -> Tuple[float, List[str]]:
    """
    Compute maj@k: majority voting over k samples.

    For each problem, generate k samples and select the most common answer.

    Args:
        predictions: Nested list of k predictions per problem
        ground_truths: List of ground truth answers
        k: Number of samples to vote over

    Returns:
        Tuple of (maj@k accuracy, majority vote answers)
    """
    from ..rewards.reward_functions import answers_match, normalize_answer

    majority_answers = []
    correct = 0

    for pred_samples, gt in zip(predictions, ground_truths):
        # Get k samples
        samples = pred_samples[:k]

        # Normalize all samples
        normalized_samples = [normalize_answer(s) for s in samples]

        # Find most common answer
        if normalized_samples:
            counter = Counter(normalized_samples)
            majority_answer = counter.most_common(1)[0][0]
        else:
            majority_answer = ""

        majority_answers.append(majority_answer)

        # Check if majority answer is correct
        if answers_match(majority_answer, gt):
            correct += 1

    accuracy = correct / len(predictions) if predictions else 0.0
    return accuracy, majority_answers


def compute_entropy_reduction(
    initial_entropies: List[float],
    final_entropies: List[float]
) -> Dict[str, float]:
    """
    Compute statistics about entropy reduction during training.

    Args:
        initial_entropies: Entropy scores before training
        final_entropies: Entropy scores after training

    Returns:
        Dictionary of entropy reduction metrics
    """
    initial = np.array(initial_entropies)
    final = np.array(final_entropies)

    reduction = initial - final
    percent_reduction = (reduction / (initial + 1e-10)) * 100

    return {
        'mean_initial_entropy': float(np.mean(initial)),
        'mean_final_entropy': float(np.mean(final)),
        'mean_reduction': float(np.mean(reduction)),
        'mean_percent_reduction': float(np.mean(percent_reduction)),
        'median_reduction': float(np.median(reduction)),
        'std_reduction': float(np.std(reduction)),
        'problems_improved': int(np.sum(reduction > 0)),
        'problems_degraded': int(np.sum(reduction < 0)),
    }


def evaluate_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    test_dataset: List[Dict],
    num_samples: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        test_dataset: List of problems with 'formatted_prompt' and 'answer'
        num_samples: Number of samples to generate per problem
        temperature: Sampling temperature (0 = greedy)
        max_new_tokens: Max tokens to generate
        batch_size: Batch size for generation
        device: Device to use

    Returns:
        Dictionary of evaluation metrics
    """
    from ..rewards.reward_functions import extract_answer

    model.eval()
    all_predictions = []
    all_ground_truths = []

    # Generate predictions in batches
    for i in range(0, len(test_dataset), batch_size):
        batch = test_dataset[i:i + batch_size]

        # Extract prompts and answers
        prompts = [p['formatted_prompt'] for p in batch]
        answers = [p['answer'] for p in batch]

        # Tokenize
        inputs = tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 1.0,
                do_sample=temperature > 0,
                num_return_sequences=num_samples,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode
        generated_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Remove prompts from generated text
        prompts_for_outputs = [p for p in prompts for _ in range(num_samples)]
        generated_texts = [
            (text[len(prompt):].strip() if text.startswith(prompt) else text)
            for text, prompt in zip(generated_texts, prompts_for_outputs)
        ]

        # Extract answers
        if num_samples == 1:
            predictions = [extract_answer(text) for text in generated_texts]
            all_predictions.extend(predictions)
        else:
            # Group by original problem
            for j in range(len(batch)):
                start_idx = j * num_samples
                end_idx = start_idx + num_samples
                problem_preds = [
                    extract_answer(text)
                    for text in generated_texts[start_idx:end_idx]
                ]
                all_predictions.append(problem_preds)

        all_ground_truths.extend(answers)

    # Compute metrics
    metrics = {}

    if num_samples == 1:
        # pass@1 (greedy)
        metrics['pass@1'] = pass_at_k(all_predictions, all_ground_truths, k=1)
    else:
        # pass@k and maj@k
        metrics[f'pass@{num_samples}'] = pass_at_k(
            all_predictions, all_ground_truths, k=num_samples
        )
        maj_acc, _ = majority_at_k(
            all_predictions, all_ground_truths, k=num_samples
        )
        metrics[f'maj@{num_samples}'] = maj_acc

    model.train()
    return metrics

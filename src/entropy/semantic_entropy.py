"""
Semantic Entropy Estimator for AECRL

This module implements semantic entropy computation for measuring model uncertainty
at the semantic level, rather than token-level entropy. Semantic entropy clusters
multiple model responses by their semantic equivalence and computes entropy over
the cluster distribution.

Key Innovation: Unlike token-level entropy, semantic entropy captures whether the
model is producing diverse *meanings*, not just diverse tokens.
"""

import torch
import numpy as np
from typing import List, Optional, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer
import re


class SemanticEntropyEstimator:
    """
    Computes semantic entropy for LLM responses.

    Semantic entropy measures uncertainty at the meaning level by:
    1. Generating M samples from the model
    2. Extracting final answers from each sample
    3. Clustering answers by semantic equivalence
    4. Computing entropy over the cluster distribution

    High entropy → model uncertain → task is "hard"
    Low entropy → model confident → task is "easy"
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        num_samples: int = 8,
        temperature: float = 0.7,
        max_new_tokens: int = 512,
        device: Optional[str] = None
    ):
        """
        Initialize the semantic entropy estimator.

        Args:
            model: The language model to evaluate
            tokenizer: Tokenizer for the model
            num_samples: Number of samples (M) to generate per prompt
            temperature: Sampling temperature for diversity
            max_new_tokens: Maximum tokens to generate per sample
            device: Device to run on (auto-detected if None)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def compute_entropy(self, prompt: str, verbose: bool = False) -> float:
        """
        Compute semantic entropy for a single prompt.

        Args:
            prompt: The input prompt
            verbose: Whether to print debug information

        Returns:
            Semantic entropy score (float)
        """
        # Generate multiple responses
        responses = self._generate_samples(prompt)

        if verbose:
            print(f"Generated {len(responses)} samples")

        # Extract final answers
        answers = [self._extract_answer(r) for r in responses]

        if verbose:
            print(f"Extracted answers: {answers}")

        # Filter out empty answers
        valid_answers = [a for a in answers if a]
        if len(valid_answers) == 0:
            # No valid answers, maximum entropy
            return np.log(self.num_samples)

        # Cluster by equivalence
        clusters = self._cluster_answers(valid_answers)

        if verbose:
            print(f"Formed {len(clusters)} clusters")

        # Compute entropy over cluster distribution
        probs = [len(c) / len(valid_answers) for c in clusters]
        # `probs` are strictly > 0, so log is safe and avoids tiny negative values
        # due to adding an epsilon (e.g., log(1+eps) > 0).
        entropy = -sum(p * np.log(p) for p in probs)
        return float(max(entropy, 0.0))

    def batch_compute_entropy(
        self,
        prompts: List[str],
        verbose: bool = False
    ) -> List[float]:
        """
        Compute semantic entropy for multiple prompts.

        Args:
            prompts: List of input prompts
            verbose: Whether to print progress

        Returns:
            List of entropy scores
        """
        entropies = []
        for i, prompt in enumerate(prompts):
            if verbose and (i + 1) % 10 == 0:
                print(f"Processed {i+1}/{len(prompts)} prompts")

            entropy = self.compute_entropy(prompt, verbose=False)
            entropies.append(entropy)

        return entropies

    def _generate_samples(self, prompt: str) -> List[str]:
        """
        Generate M samples from the model for a given prompt.

        Args:
            prompt: Input prompt

        Returns:
            List of generated responses
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)

        # Generate samples
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                num_return_sequences=self.num_samples,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode responses (strip the prompt)
        responses = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Remove the prompt from each response
        prompt_text = self.tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
        responses = [r[len(prompt_text):].strip() for r in responses]

        return responses

    def _extract_answer(self, response: str) -> str:
        """
        Extract the final answer from a response.

        For math problems, we look for answers after the #### marker,
        or extract the last number from the response.

        Args:
            response: Model-generated response

        Returns:
            Extracted answer as a string
        """
        # Check for #### marker (GSM8K/MATH format)
        if "####" in response:
            answer = response.split("####")[-1].strip()
            return self._normalize_answer(answer)

        # Fallback: try to find the last number in the response
        numbers = re.findall(r'-?\d+\.?\d*', response)
        if numbers:
            return self._normalize_answer(numbers[-1])

        # If no number found, return empty string
        return ""

    def _cluster_answers(self, answers: List[str]) -> List[List[str]]:
        """
        Cluster answers by semantic equivalence.

        For math problems, this is simplified to exact match after normalization.
        For more complex tasks, you could use NLI models for bidirectional entailment.

        Args:
            answers: List of extracted answers

        Returns:
            List of clusters (each cluster is a list of equivalent answers)
        """
        clusters = []

        for answer in answers:
            normalized = self._normalize_answer(answer)
            matched = False

            # Check if this answer belongs to an existing cluster
            for cluster in clusters:
                if self._normalize_answer(cluster[0]) == normalized:
                    cluster.append(answer)
                    matched = True
                    break

            # Create new cluster if no match found
            if not matched:
                clusters.append([answer])

        return clusters

    def _normalize_answer(self, answer: str) -> str:
        """
        Normalize answer for comparison.

        Args:
            answer: Raw answer string

        Returns:
            Normalized answer
        """
        # Remove whitespace and convert to lowercase
        answer = answer.strip().lower()

        # Remove common punctuation and symbols
        answer = re.sub(r'[,\$%]', '', answer)

        # Try to parse as number for numerical comparison
        try:
            # Convert to float and back to string for consistent format
            return str(float(answer))
        except ValueError:
            # Not a number, return as-is
            return answer

    def get_statistics(self, entropies: List[float]) -> dict:
        """
        Compute statistics over a set of entropy scores.

        Args:
            entropies: List of entropy scores

        Returns:
            Dictionary of statistics
        """
        entropies = np.array(entropies)

        return {
            'mean': float(np.mean(entropies)),
            'std': float(np.std(entropies)),
            'min': float(np.min(entropies)),
            'max': float(np.max(entropies)),
            'median': float(np.median(entropies)),
            'q25': float(np.percentile(entropies, 25)),
            'q75': float(np.percentile(entropies, 75)),
        }
